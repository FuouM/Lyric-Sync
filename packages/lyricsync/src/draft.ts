// packages/lyricsync/src/draft.ts
// A first draft of English lyrics from the vocal stem, for the user to correct: TinyASR's English pack (models/lyrics-draft) hears the words,
// pauses make the lines. docs/draft.md has how well it does.
//   encoder.onnx  waveform [1, samples] at 44.1 kHz -> "encoder/words" [1, frames, 512] at 25 fps
//   context.onnx  the last two tokens [2] -> what the network expects next [512]
//   tokens.onnx   frames [n, 512] and that [512] -> the token of each frame [n], 0 where nothing starts
import * as fs from 'node:fs';
import * as ort from 'onnxruntime-node';
import { executionProviders, type InferenceDevice } from 'beatsync';
import { stripPunctuation } from './lyrics/clean.ts';
import { modelFile } from './paths.ts';

export interface DraftWord {
  w: string;
  /** Roughly when the word starts, in seconds. */
  start: number;
  /** The word starts with a capital letter and is not "I": often the start of a sentence. */
  opensPhrase: boolean;
}

export interface LyricsDraft {
  /** One sung line per line, an empty line between stanzas. */
  text: string;
  words: DraftWord[];
}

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
 * A new line starts where the time since the last word started is over both LINE_PAUSE_SEC and LINE_PAUSE_RATIO times the song's usual time
 * between words. Before a capital letter the pause counts PHRASE_WEIGHT more. Chosen on 23 songs, docs/draft.md.
 */
const LINE_PAUSE_SEC = 0.9;
const LINE_PAUSE_RATIO = 2.5;
const PHRASE_WEIGHT = 1.3;
const STANZA_PAUSE_SEC = 4;
const ALWAYS_CAPITAL = /^I(?:'(?:m|ll|ve|d))?$/;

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

/** The words as lyrics text: lines at pauses, stanzas at long ones. */
export function draftText(words: readonly DraftWord[]): string {
  const gaps = words.slice(1).map((w, i) => w.start - words[i]!.start).sort((a, b) => a - b);
  const pause = Math.max(LINE_PAUSE_SEC, LINE_PAUSE_RATIO * (gaps[gaps.length >> 1] ?? 0));
  let text = '';
  words.forEach((w, i) => {
    const gap = i === 0 ? 0 : w.start - words[i - 1]!.start;
    const newLine = gap * (w.opensPhrase ? PHRASE_WEIGHT : 1) > pause;
    text += (i === 0 ? '' : !newLine ? ' ' : gap > STANZA_PAUSE_SEC ? '\n\n' : '\n') + w.w;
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

/** Drafts the lyrics of an English vocal stem (mono, 44.1 kHz). */
export async function draftLyrics(samples: Float32Array, options: { device?: InferenceDevice; onProgress?: (done: number, total: number) => void } = {}): Promise<LyricsDraft> {
  const { device = 'gpu', onProgress } = options;
  const vocabulary: unknown = JSON.parse(fs.readFileSync(modelFile('lyrics-draft', 'tokens.json'), 'utf8'));
  if (!Array.isArray(vocabulary) || !vocabulary.every((t) => typeof t === 'string')) throw new Error('models/lyrics-draft/tokens.json must be a list of strings.');
  const open = (name: string, on: InferenceDevice) => ort.InferenceSession.create(modelFile('lyrics-draft', name), { executionProviders: executionProviders(on), graphOptimizationLevel: 'all' });
  const encoder = await open('encoder.onnx', device);
  // One token at a time: too small for the trip to a GPU.
  const context = await open('context.onnx', 'cpu');
  const tokens = await open('tokens.onnx', 'cpu');
  try {
    const words = wordsOfTokens(await hear(samples, vocabulary, { encoder, context, tokens }, onProgress));
    return { text: draftText(words), words };
  } finally {
    await Promise.all([encoder.release(), context.release(), tokens.release()]);
  }
}

/** The tokens heard in the song, with their times. */
async function hear(
  samples: Float32Array,
  vocabulary: readonly string[],
  { encoder, context, tokens }: Record<'encoder' | 'context' | 'tokens', ort.InferenceSession>,
  onProgress?: (done: number, total: number) => void
): Promise<Array<{ text: string; time: number }>> {
  const expect = async (history: [number, number]): Promise<ort.Tensor> =>
    (await context.run({ history: new ort.Tensor('int64', BigInt64Array.from(history, BigInt), [2]) })).context!;

  const heard: Array<{ text: string; time: number }> = [];
  const pieces = songPieces(samples);
  for (const [k, [from, to]] of pieces.entries()) {
    const out = (await encoder.run({ waveform: new ort.Tensor('float32', samples.subarray(from, to), [1, to - from]) }))['encoder/words']!;
    const frames = out.data as Float32Array;
    const [, count, width] = out.dims as [number, number, number];
    let history: [number, number] = [-1, START_TOKEN];
    let next = await expect(history);
    let inFrame = 0;
    for (let t = 0; t < count; ) {
      const n = Math.min(FRAME_BLOCK, count - t);
      const found = (await tokens.run({ frames: new ort.Tensor('float32', frames.subarray(t * width, (t + n) * width), [n, width]), context: next })).token!.data as BigInt64Array;
      const i = found.findIndex((id) => id !== 0n);
      if (i < 0) {
        t += n;
        inFrame = 0;
        continue;
      }
      if (i > 0) inFrame = 0;
      t += i;
      const id = Number(found[i]!);
      heard.push({ text: vocabulary[id]!, time: from / SAMPLE_RATE + t / WORDS_FPS });
      history = [history[1], id];
      next = await expect(history);
      if (++inFrame === MAX_TOKENS_PER_FRAME) {
        t++;
        inFrame = 0;
      }
    }
    onProgress?.(k + 1, pieces.length);
  }
  return heard;
}
