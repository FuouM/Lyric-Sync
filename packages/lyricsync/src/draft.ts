// packages/lyricsync/src/draft.ts
// A first draft of English or Japanese lyrics from the vocal stem, for the user to correct: TinyASR (models/lyrics-draft, models/lyrics-draft-ja)
// hears the words, pauses make the lines, and Mecari turns the Japanese ones into romaji. docs/draft.md has how well it does.
//   encoder.onnx  waveform [1, samples] at 44.1 kHz -> "encoder/words" [1, frames, 512] at 25 fps
//   context.onnx  the last tokens [2, Japanese 6], -1 before the start -> what the network expects next [512]
//   tokens.onnx   frames [n, 512] and that [512] -> the "token" of each frame [n], 0 where nothing starts; Japanese also "move" [n], how many
//                 frames to go on from there
import * as fs from 'node:fs';
import * as ort from 'onnxruntime-node';
import { executionProviders, type InferenceDevice } from 'beatsync';
import { stripPunctuation } from './lyrics/clean.ts';
import { japaneseLyricsToRomaji } from './lyrics/kana-node.ts';
import { modelFile } from './paths.ts';
import type { Language } from './types.ts';

export interface DraftWord {
  w: string;
  /** Roughly when the word starts, in seconds. */
  start: number;
  /** Often the start of a sentence: the word starts with a capital letter and is not "I", or (Japanese) follows punctuation. */
  opensPhrase: boolean;
}

export interface LyricsDraft {
  /** One sung line per line, an empty line between stanzas; Japanese in romaji. */
  text: string;
  /** As heard: Japanese in pieces of kanji and kana. */
  words: DraftWord[];
}

/** Of each language: the model folder, how many tokens its context network takes, and draftText's `pauseRatio`. */
const PACKS: Record<Language, { folder: string; context: number; pauseRatio: number }> = {
  en: { folder: 'lyrics-draft', context: 2, pauseRatio: 2.5 },
  ja: { folder: 'lyrics-draft-ja', context: 6, pauseRatio: 0 },
};

const SAMPLE_RATE = 44100;
const WORDS_FPS = 25;
/** The song is heard in pieces of at most PIECE_SEC, cut at the quietest moment of a piece's last CUT_SEARCH_SEC. */
const PIECE_SEC = 24;
const CUT_SEARCH_SEC = 10;
/** Pieces that stay this far below the song's loudest moment are silence. */
const SILENCE_DB = -40;
/** Loudness is measured every LEVEL_HOP samples (20 ms) over five of those. */
const LEVEL_HOP = 882;
const MAX_TOKENS_PER_FRAME = 5;
/** Frames looked through for the next token at a time. */
const FRAME_BLOCK = 64;
const START_TOKEN = 0;
const WORD_MARK = '\u2581';
/**
 * A new line starts where the time since the last word started is over both LINE_PAUSE_SEC and `pauseRatio` times the song's usual time
 * between words. Before a word that opens a phrase the pause counts PHRASE_WEIGHT more. How they were chosen: docs/draft.md.
 */
const LINE_PAUSE_SEC = 0.9;
const PHRASE_WEIGHT = 1.3;
const STANZA_PAUSE_SEC = 4;
const ALWAYS_CAPITAL = /^I(?:'(?:m|ll|ve|d))?$/;
/** Tokens that are not text, e.g. "<unk>". */
const SPECIAL_TOKEN = /^<.+>$/;
const ENDS_JAPANESE = /[\p{scx=Hira}\p{scx=Kana}\p{sc=Han}]$/u;
const STARTS_JAPANESE = /^[\p{scx=Hira}\p{scx=Kana}\p{sc=Han}]/u;
const LATIN = /^[\p{sc=Latn}']+$/u;

/** RMS level of the song every LEVEL_HOP samples. */
function levels(samples: Float32Array): Float32Array {
  const n = Math.ceil(samples.length / LEVEL_HOP);
  const power = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let k = i * LEVEL_HOP; k < Math.min(samples.length, (i + 1) * LEVEL_HOP); k++) sum += samples[k]! * samples[k]!;
    power[i + 1] = power[i]! + sum;
  }
  return Float32Array.from({ length: n }, (_, i) => {
    const from = Math.max(0, i - 2);
    const to = Math.min(n, i + 3);
    return Math.sqrt((power[to]! - power[from]!) / ((to - from) * LEVEL_HOP));
  });
}

/** [first, end) samples of the pieces to listen to. */
export function songPieces(samples: Float32Array): Array<[number, number]> {
  const level = levels(samples);
  const perSec = SAMPLE_RATE / LEVEL_HOP;
  let loudest = 0;
  for (const v of level) loudest = Math.max(loudest, v);
  const floor = loudest * 10 ** (SILENCE_DB / 20);
  const pieces: Array<[number, number]> = [];
  for (let at = 0; at < level.length; ) {
    let end = level.length;
    if (end - at > PIECE_SEC * perSec) {
      end = at + PIECE_SEC * perSec;
      let cut = end - CUT_SEARCH_SEC * perSec;
      for (let i = cut; i < end; i++) if (level[i]! < level[cut]!) cut = i;
      end = cut;
    }
    if (level.subarray(at, end).some((v) => v > floor)) pieces.push([at * LEVEL_HOP, Math.min(samples.length, end * LEVEL_HOP)]);
    at = end;
  }
  return pieces;
}

/** The words as lyrics text: lines at pauses, stanzas at long ones. No space between two Japanese pieces. */
export function draftText(words: readonly DraftWord[], pauseRatio: number): string {
  const gaps = words.slice(1).map((w, i) => w.start - words[i]!.start).sort((a, b) => a - b);
  const pause = Math.max(LINE_PAUSE_SEC, pauseRatio * (gaps[gaps.length >> 1] ?? 0));
  let text = '';
  words.forEach((w, i) => {
    const gap = i === 0 ? 0 : w.start - words[i - 1]!.start;
    const newLine = gap * (w.opensPhrase ? PHRASE_WEIGHT : 1) > pause;
    const between = ENDS_JAPANESE.test(text) && STARTS_JAPANESE.test(w.w) ? '' : ' ';
    text += (i === 0 ? '' : !newLine ? between : gap > STANZA_PAUSE_SEC ? '\n\n' : '\n') + w.w;
  });
  return text;
}

/** Tokens with their times -> words. A token that starts with WORD_MARK starts a word. */
export function wordsOfTokens(tokens: ReadonlyArray<{ text: string; time: number }>): DraftWord[] {
  const raw: Array<{ text: string; start: number }> = [];
  for (const { text, time } of tokens) {
    const last = raw[raw.length - 1];
    if (text.startsWith(WORD_MARK) || last === undefined) raw.push({ text: text.replaceAll(WORD_MARK, ''), start: time });
    else last.text += text;
  }
  return raw.flatMap(({ text, start }) => {
    const w = stripPunctuation(text.replaceAll('\u2019', "'"));
    return /[\p{L}\p{N}]/u.test(w) ? [{ w, start, opensPhrase: /^\p{Lu}/u.test(w) && !ALWAYS_CAPITAL.test(w) }] : [];
  });
}

/** Japanese tokens with their times -> pieces of kanji and kana. Letters that follow each other without a WORD_MARK are one word. */
export function piecesOfJapanese(tokens: ReadonlyArray<{ text: string; time: number }>): DraftWord[] {
  const pieces: DraftWord[] = [];
  let opensPhrase = false;
  for (const { text, time } of tokens) {
    if (SPECIAL_TOKEN.test(text)) continue;
    const w = text.replace(/[^\p{L}\p{M}\p{N}']/gu, '');
    const last = pieces[pieces.length - 1];
    if (/[\p{L}\p{N}]/u.test(w)) {
      if (last !== undefined && !opensPhrase && !text.startsWith(WORD_MARK) && LATIN.test(w) && LATIN.test(last.w)) last.w += w;
      else pieces.push({ w, start: time, opensPhrase });
      opensPhrase = false;
    }
    if (/[^\p{L}\p{M}\p{N}'\u2581]$/u.test(text)) opensPhrase = true;
  }
  return pieces;
}

/** Drafts the lyrics of an English or Japanese vocal stem (mono, 44.1 kHz). */
export async function draftLyrics(
  samples: Float32Array,
  options: { language?: Language; device?: InferenceDevice; onProgress?: (done: number, total: number) => void } = {}
): Promise<LyricsDraft> {
  const { language = 'en', device = 'gpu', onProgress } = options;
  const pack = PACKS[language];
  const vocabulary: unknown = JSON.parse(fs.readFileSync(modelFile(pack.folder, 'tokens.json'), 'utf8'));
  if (!Array.isArray(vocabulary) || !vocabulary.every((t) => typeof t === 'string')) throw new Error(`models/${pack.folder}/tokens.json must be a list of strings.`);
  const open = (name: string, on: InferenceDevice) => ort.InferenceSession.create(modelFile(pack.folder, name), { executionProviders: executionProviders(on), graphOptimizationLevel: 'all' });
  const encoder = await open('encoder.onnx', device);
  // One token at a time: too small for the trip to a GPU.
  const context = await open('context.onnx', 'cpu');
  const tokens = await open('tokens.onnx', 'cpu');
  try {
    const heard = await hear(samples, vocabulary, pack.context, { encoder, context, tokens }, onProgress);
    if (language === 'en') {
      const words = wordsOfTokens(heard);
      return { text: draftText(words, pack.pauseRatio), words };
    }
    const words = piecesOfJapanese(heard);
    return { text: (await japaneseLyricsToRomaji(draftText(words, pack.pauseRatio))).text, words };
  } finally {
    await Promise.all([encoder.release(), context.release(), tokens.release()]);
  }
}

/** The tokens heard in the song, with their times. */
async function hear(
  samples: Float32Array,
  vocabulary: readonly string[],
  contextSize: number,
  { encoder, context, tokens }: Record<'encoder' | 'context' | 'tokens', ort.InferenceSession>,
  onProgress?: (done: number, total: number) => void
): Promise<Array<{ text: string; time: number }>> {
  const expect = async (history: readonly number[]): Promise<ort.Tensor> =>
    (await context.run({ history: new ort.Tensor('int64', BigInt64Array.from(history, BigInt), [contextSize]) })).context!;

  const heard: Array<{ text: string; time: number }> = [];
  const pieces = songPieces(samples);
  for (const [k, [from, to]] of pieces.entries()) {
    const out = (await encoder.run({ waveform: new ort.Tensor('float32', samples.subarray(from, to), [1, to - from]) }))['encoder/words']!;
    const frames = out.data as Float32Array;
    const [, count, width] = out.dims as [number, number, number];
    let history = [...new Array<number>(contextSize - 1).fill(-1), START_TOKEN];
    let next = await expect(history);
    let inFrame = 0;
    for (let t = 0; t < count; ) {
      const n = Math.min(FRAME_BLOCK, count - t);
      const found = await tokens.run({ frames: new ort.Tensor('float32', frames.subarray(t * width, (t + n) * width), [n, width]), context: next });
      const token = found.token!.data as BigInt64Array;
      const move = found.move?.data as BigInt64Array | undefined;
      let i = 0;
      while (i < n && token[i] === 0n) i += move ? Number(move[i]!) : 1;
      if (i > 0) inFrame = 0;
      t += i;
      if (i >= n) continue;
      const id = Number(token[i]!);
      heard.push({ text: vocabulary[id]!, time: from / SAMPLE_RATE + t / WORDS_FPS });
      history = [...history.slice(1), id];
      next = await expect(history);
      const on = move ? Number(move[i]!) : 0;
      inFrame++;
      if (on > 0 || inFrame === MAX_TOKENS_PER_FRAME) {
        t += Math.max(1, on);
        inFrame = 0;
      }
    }
    onProgress?.(k + 1, pieces.length);
  }
  return heard;
}
