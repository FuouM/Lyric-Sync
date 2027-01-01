// src/lyrics/kana.ts
// Japanese text (kanji, kana, digits, Latin words) -> the romaji lyrics syntax of this package, through Google's Mecari
// (https://github.com/google/mecari, Apache-2.0) built to WebAssembly.
//
//   text line --Mecari `prons` model--> hiragana per word (spoken: は -> わ, 東京 -> とーきょー, 2人 -> ふたり, love -> らぶ)
//             --kanaMorae--> morae spelled as the HubertFA Japanese dictionary's entries (shi, chi, tsu, fu, ja; っ -> closure; ー -> the vowel again)
//             --lyricWord--> one lyrics word per Mecari word: the plain romaji ("tookyoo") when syllabifyJapanese splits it into exactly
//                            these morae with the same phones, otherwise explicit syllables, with their phones when the joined romaji
//                            reads otherwise ("ka|n|i{ka|n|i}": "kani" reads かに, and "ka|n|i" alone gives ん the phone n, not N).
//
// It is a helper for writing lyrics.txt: the lyrics stay romaji, so the solver and the stored formats do not change. The reading
// is Mecari's guess and has to be checked by ear (names, readings that depend on the song, English words sung in English).
// No node imports: the browser can load this module. The node loader is kana-node.ts.

import type { HubertG2P } from './g2p.ts';
import { splitSectionHeader } from './scan.ts';

/** One mora: its romaji as a key of the Japanese dictionary (`cl` for っ, `n` for ん). */
export interface Mora {
  text: string;
  /** っ: written as the next mora's doubled first letter when it has one ("kitte"), else as "cl". */
  geminate?: boolean;
}

/** One word of Mecari's analysis. */
export interface KanaWord {
  surface: string;
  /** Hiragana pronunciation ("" for punctuation and pauses). */
  pron: string;
  /** Mecari read a Latin (or other foreign) script word as kana: worth a listen. */
  foreign: boolean;
}

/** What reads Japanese text into words with hiragana pronunciations (Mecari, or a stand-in in tests). */
export interface JapaneseReader {
  read(text: string): KanaWord[];
}

const BASE: Record<string, string> = {
  あ: 'a', い: 'i', う: 'u', え: 'e', お: 'o',
  か: 'ka', き: 'ki', く: 'ku', け: 'ke', こ: 'ko', が: 'ga', ぎ: 'gi', ぐ: 'gu', げ: 'ge', ご: 'go',
  さ: 'sa', し: 'shi', す: 'su', せ: 'se', そ: 'so', ざ: 'za', じ: 'ji', ず: 'zu', ぜ: 'ze', ぞ: 'zo',
  た: 'ta', ち: 'chi', つ: 'tsu', て: 'te', と: 'to', だ: 'da', ぢ: 'ji', づ: 'zu', で: 'de', ど: 'do',
  な: 'na', に: 'ni', ぬ: 'nu', ね: 'ne', の: 'no',
  は: 'ha', ひ: 'hi', ふ: 'fu', へ: 'he', ほ: 'ho', ば: 'ba', び: 'bi', ぶ: 'bu', べ: 'be', ぼ: 'bo', ぱ: 'pa', ぴ: 'pi', ぷ: 'pu', ぺ: 'pe', ぽ: 'po',
  ま: 'ma', み: 'mi', む: 'mu', め: 'me', も: 'mo', や: 'ya', ゆ: 'yu', よ: 'yo',
  ら: 'ra', り: 'ri', る: 'ru', れ: 're', ろ: 'ro', わ: 'wa', ゐ: 'i', ゑ: 'e', を: 'o', ん: 'n', ゔ: 'vu',
  // small kana on their own
  ぁ: 'a', ぃ: 'i', ぅ: 'u', ぇ: 'e', ぉ: 'o', ゃ: 'ya', ゅ: 'yu', ょ: 'yo', ゎ: 'wa', ゕ: 'ka', ゖ: 'ke',
};

/** Two-kana morae (a kana and a small kana). Every value is a key of japanese_dict_full.txt. */
const DIGRAPHS: Record<string, string> = {
  きゃ: 'kya', きゅ: 'kyu', きょ: 'kyo', きぇ: 'kye', ぎゃ: 'gya', ぎゅ: 'gyu', ぎょ: 'gyo', ぎぇ: 'gye',
  しゃ: 'sha', しゅ: 'shu', しょ: 'sho', しぇ: 'she', じゃ: 'ja', じゅ: 'ju', じょ: 'jo', じぇ: 'je',
  ちゃ: 'cha', ちゅ: 'chu', ちょ: 'cho', ちぇ: 'che', ぢゃ: 'ja', ぢゅ: 'ju', ぢょ: 'jo', ぢぇ: 'je',
  にゃ: 'nya', にゅ: 'nyu', にょ: 'nyo', にぇ: 'nye', ひゃ: 'hya', ひゅ: 'hyu', ひょ: 'hyo', ひぇ: 'hye',
  びゃ: 'bya', びゅ: 'byu', びょ: 'byo', びぇ: 'bye', ぴゃ: 'pya', ぴゅ: 'pyu', ぴょ: 'pyo', ぴぇ: 'pye',
  みゃ: 'mya', みゅ: 'myu', みょ: 'myo', みぇ: 'mye', りゃ: 'rya', りゅ: 'ryu', りょ: 'ryo', りぇ: 'rye',
  ふぁ: 'fa', ふぃ: 'fi', ふぇ: 'fe', ふぉ: 'fo', ふゅ: 'hyu',
  ゔぁ: 'va', ゔぃ: 'vi', ゔぇ: 've', ゔぉ: 'vo', ゔゅ: 'byu',
  うぃ: 'wi', うぇ: 'we', うぉ: 'wo', いぇ: 'ye',
  てぃ: 'ti', とぅ: 'tu', てゅ: 'tyu', でぃ: 'di', どぅ: 'du', でゅ: 'dyu',
  つぁ: 'tsa', つぃ: 'tsi', つぇ: 'tse', つぉ: 'tso', すぃ: 'si', ずぃ: 'zi',
  くぁ: 'kwa', くぃ: 'kwi', くぇ: 'kwe', くぉ: 'kwo', ぐぁ: 'gwa', ぐぃ: 'gwi', ぐぇ: 'gwe', ぐぉ: 'gwo',
};

const VOWELS = 'aeiou';

/** Katakana -> hiragana (ヷヸヹヺ and the rest outside the shared block are left alone). */
export function toHiragana(s: string): string {
  let out = '';
  for (const ch of s) {
    const c = ch.codePointAt(0)!;
    out += c >= 0x30a1 && c <= 0x30f6 ? String.fromCodePoint(c - 0x60) : ch;
  }
  return out;
}

/** Kana (hiragana or katakana) -> morae. Characters that are not kana (punctuation, spaces, symbols) are skipped. */
export function kanaMorae(kana: string): Mora[] {
  const s = [...toHiragana(kana)];
  const out: Mora[] = [];
  for (let i = 0; i < s.length; i++) {
    const ch = s[i]!;
    const pair = i + 1 < s.length ? DIGRAPHS[ch + s[i + 1]!] : undefined;
    if (pair) {
      out.push({ text: pair });
      i++;
    } else if (ch === 'っ' || ch === 'ッ') {
      out.push({ text: 'cl', geminate: true });
    } else if (ch === 'ー' || ch === '〜' || ch === '～') {
      // a long vowel is the previous mora's vowel again (sung as its own mora); after ん it is ん again
      const prev = out[out.length - 1];
      if (!prev || prev.geminate) continue;
      const last = prev.text[prev.text.length - 1]!;
      out.push({ text: VOWELS.includes(last) ? last : 'n' });
    } else if (BASE[ch] !== undefined) {
      out.push({ text: BASE[ch]! });
    }
  }
  return out;
}

/** The romaji the plain lyrics syntax reads as these morae: っ is the next mora's first letter doubled ("kitte", "macchi"). */
export function plainRomaji(morae: Mora[]): string {
  return morae
    .map((m, i) => {
      if (!m.geminate) return m.text;
      const next = morae[i + 1];
      const first = next && !next.geminate && next.text !== 'n' ? next.text[0]! : undefined;
      return first !== undefined && !VOWELS.includes(first) ? first : 'cl';
    })
    .join('');
}

/**
 * The lyrics token for one word's morae. The plain romaji when the dictionary splits it back into exactly these morae with
 * the same phones; otherwise every mora written out, with the phones as well (`ka|n|i{ka|n|i}`, `ki|n|yo|u{ki|n|yo|u}`) when
 * the joined romaji has other phones, so the parser takes the word as it is.
 * `g2p` is the Japanese dictionary (dictionaryG2P('ja')).
 */
export function lyricWord(morae: Mora[], g2p: HubertG2P): string {
  if (morae.length === 0) return '';
  const intended = morae.flatMap((m) => (m.geminate ? ['cl'] : (g2p.phonesForWord(m.text) ?? [])));
  const plain = plainRomaji(morae);
  const split = g2p.splitMoraeStrict(plain);
  if (split && split.length === morae.length && split.flatMap((m) => m.phones).join(' ') === intended.join(' ')) return plain;
  // explicit syllables are valid when they add up to the dictionary pronunciation of the joined word; otherwise give the phones too
  const syllables = morae.map((m) => m.text).join('|');
  const joined = g2p.phonesForWord(syllables.replace(/\|/g, ''));
  if (joined && joined.join(' ') === intended.join(' ')) return syllables;
  return `${syllables}{${syllables}}`;
}

const JAPANESE_SCRIPT = /[぀-ヿ㐀-䶿一-鿿豈-﫿ｦ-ﾟ々〆ヶ]/;

/** Whether `text` has kana or kanji (a line without them is taken to be romaji already). */
export function hasJapaneseScript(text: string): boolean {
  return JAPANESE_SCRIPT.test(text);
}

export interface KanaLineChange {
  /** 0-based line of the text. */
  lineNo: number;
  before: string;
  after: string;
  /** Words Mecari read from a foreign script (usually English): check how they are sung. */
  foreign: string[];
}

export interface KanaConversion {
  text: string;
  changed: KanaLineChange[];
}

/** Splits a line into runs outside and inside parentheses (ASCII or full-width); a run inside is backing vocals. */
function parenRuns(line: string): Array<{ text: string; backing: boolean }> {
  const runs: Array<{ text: string; backing: boolean }> = [];
  let depth = 0;
  let cur = '';
  for (const ch of line) {
    if (ch === '(' || ch === '（') {
      if (cur) runs.push({ text: cur, backing: depth > 0 });
      cur = '';
      depth++;
    } else if ((ch === ')' || ch === '）') && depth > 0) {
      if (cur) runs.push({ text: cur, backing: true });
      cur = '';
      depth--;
    } else cur += ch;
  }
  if (cur) runs.push({ text: cur, backing: depth > 0 });
  return runs;
}

/** One sung line in Japanese script -> romaji lyrics words, plus the words Mecari read from a foreign script. */
export function convertJapaneseLine(line: string, reader: JapaneseReader, g2p: HubertG2P): { text: string; foreign: string[] } {
  const words: string[] = [];
  const foreign: string[] = [];
  for (const run of parenRuns(line)) {
    for (const w of reader.read(run.text)) {
      const word = lyricWord(kanaMorae(w.pron), g2p);
      if (!word) continue;
      if (w.foreign) foreign.push(w.surface);
      if (!run.backing) words.push(word);
      else {
        const brace = word.indexOf('{');
        words.push(brace < 0 ? `(${word})` : `(${word.slice(0, brace)})${word.slice(brace)}`);
      }
    }
  }
  return { text: words.join(' '), foreign };
}

/**
 * Converts every sung line written in Japanese script to romaji lyrics words; section headers, comments, `@pron` lines and
 * lines that are romaji already are kept as they are.
 */
export function convertJapaneseLyrics(text: string, reader: JapaneseReader, g2p: HubertG2P): KanaConversion {
  const changed: KanaLineChange[] = [];
  const lines = text.split('\n').map((raw, lineNo) => {
    const cr = raw.endsWith('\r') ? '\r' : '';
    const body = cr ? raw.slice(0, -1) : raw;
    const t = body.trim();
    if (t.length === 0 || t.startsWith('#') || splitSectionHeader(t) !== null || /^@pron\b/i.test(t) || !hasJapaneseScript(t)) return raw;
    const { text: after, foreign } = convertJapaneseLine(t, reader, g2p);
    changed.push({ lineNo, before: t, after, foreign });
    return after + cr;
  });
  return { text: lines.join('\n'), changed };
}

// ---- Mecari WebAssembly (mecari/web_demo/mecari_wasm_wrapper.cc) ----------------------------------------------------------

interface EmbindHandle {
  delete(): void;
}
interface WasmStatus extends EmbindHandle {
  readonly ok: boolean;
  readonly message: string;
}
interface WasmStatusOr<T> extends EmbindHandle {
  readonly ok: boolean;
  readonly status: WasmStatus;
  readonly value: T;
}
interface WasmVector<T> extends EmbindHandle {
  size(): number;
  get(i: number): T;
}
interface WasmPronPart {
  readonly pronunciation: string;
  readonly isForeignScript: boolean;
}
interface WasmToken extends EmbindHandle {
  readonly surface: string;
  readonly pronParts: WasmVector<WasmPronPart>;
}
interface WasmAnalysisResult extends EmbindHandle {
  readonly tokens: WasmVector<WasmToken>;
}
interface WasmDecompressor extends EmbindHandle {
  feedChunkPtr(ptr: number, len: number): WasmStatus;
}
interface WasmEngine extends EmbindHandle {
  loadModelFromDecompressor(modelId: string, decompressor: WasmDecompressor): WasmStatus;
  analyze(modelId: string, rawInput: string): WasmStatusOr<WasmAnalysisResult>;
}

/** The module the Emscripten glue (`mecari_wasm_wrapper.cjs`, EXPORT_NAME loadMecariWasm) resolves to. */
export interface MecariWasmModule {
  HEAPU8: Uint8Array;
  AllocBuffer(size: number): number;
  FreeBuffer(ptr: number): void;
  StreamingXzDecompressor: new () => WasmDecompressor;
  MecariWebDemoEngine: { new (): WasmEngine; isSpecialPronunciation(pron: string): boolean };
}

/** `loadMecariWasm` from the glue. Pass the .wasm bytes as `wasmBinary` so it never has to locate the file. */
export type MecariWasmFactory = (options?: { wasmBinary?: Uint8Array | ArrayBuffer }) => Promise<MecariWasmModule>;

/** The Mecari model this package uses: spoken pronunciations (`は` -> わ, long vowels as ー), the reading a singer sings. */
export const MECARI_MODEL_ID = 'mecari_prons';

function check(status: WasmStatus, what: string): void {
  try {
    if (!status.ok) throw new Error(`${what}: ${status.message}`);
  } finally {
    status.delete();
  }
}

/** Mecari loaded with the `prons` model. Keep one per process: loading takes a second or two and some 100 MB of memory. */
export class MecariReader implements JapaneseReader {
  private constructor(
    private readonly wasm: MecariWasmModule,
    private readonly engine: WasmEngine,
  ) {}

  /** `modelXz` is mecari_prons.bin.xz as released by Mecari (XZ-compressed FlatBuffer). */
  static async create(factory: MecariWasmFactory, wasmBinary: Uint8Array, modelXz: Uint8Array): Promise<MecariReader> {
    const wasm = await factory({ wasmBinary });
    const engine = new wasm.MecariWebDemoEngine();
    const dec = new wasm.StreamingXzDecompressor();
    try {
      const CHUNK = 1 << 20;
      for (let at = 0; at < modelXz.length; at += CHUNK) {
        const chunk = modelXz.subarray(at, Math.min(modelXz.length, at + CHUNK));
        const ptr = wasm.AllocBuffer(chunk.length);
        if (!ptr) throw new Error('Out of WebAssembly memory while loading the Mecari model.');
        try {
          wasm.HEAPU8.set(chunk, ptr);
          check(dec.feedChunkPtr(ptr, chunk.length), 'Decompressing the Mecari model');
        } finally {
          wasm.FreeBuffer(ptr);
        }
      }
      check(engine.loadModelFromDecompressor(MECARI_MODEL_ID, dec), 'Loading the Mecari model');
    } catch (e) {
      engine.delete();
      throw e;
    } finally {
      dec.delete();
    }
    return new MecariReader(wasm, engine);
  }

  read(text: string): KanaWord[] {
    const res = this.engine.analyze(MECARI_MODEL_ID, text);
    try {
      if (!res.ok) {
        const status = res.status;
        try {
          throw new Error(`Mecari could not read "${text}": ${status.message}`);
        } finally {
          status.delete();
        }
      }
      const result = res.value;
      const out: KanaWord[] = [];
      try {
        const tokens = result.tokens;
        try {
          for (let i = 0; i < tokens.size(); i++) {
            const token = tokens.get(i);
            try {
              const parts = token.pronParts;
              try {
                let pron = '';
                let foreign = false;
                for (let j = 0; j < parts.size(); j++) {
                  const part = parts.get(j);
                  if (this.wasm.MecariWebDemoEngine.isSpecialPronunciation(part.pronunciation)) continue;
                  pron += part.pronunciation;
                  foreign ||= part.isForeignScript;
                }
                out.push({ surface: token.surface, pron, foreign });
              } finally {
                parts.delete();
              }
            } finally {
              token.delete();
            }
          }
        } finally {
          tokens.delete();
        }
      } finally {
        result.delete();
      }
      return out;
    } finally {
      res.delete();
    }
  }

  dispose(): void {
    this.engine.delete();
  }
}
