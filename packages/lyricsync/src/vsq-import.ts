// src/vsq-import.ts
// The VSQ import: the notes of one VOCALOID track, aligned with the morae of the lyrics, become a calibration file.
// The alignment is the cheapest path through notes x syllables. A note times a syllable, holds the syllable before it (か あ = "ka"),
// or is not in the lyrics (an ad-lib). A syllable without a note of its own (a closure, a long vowel) shares the note before it.
// Everything the lyrics and the notes disagree on is returned as an issue, and the syllables it touches stay unpinned.
import * as fs from 'node:fs';
import * as path from 'node:path';
import type { CalibrationDoc, CalLine, CalWord } from './calibration-doc.ts';
import { midiTickToSeconds } from './formats/midi.ts';
import { parseVsq, type Vsq } from './formats/vsq.ts';
import { dictionaryG2P } from './lyrics/dictionary.ts';
import { kanaMorae } from './lyrics/kana.ts';
import { parseLyricsText, type ParsedLyrics } from './lyrics/parse.ts';
import { readCalibratedLyrics, songFolderPaths } from './song-folder.ts';

export interface VsqIssue {
  /** "mismatch": the note sings another mora. "unsung": no note for the syllable. "extra": the note is not in the lyrics. */
  kind: 'mismatch' | 'unsung' | 'extra';
  /** 0-based lyric line; for "extra" the line before the note, null before the first line. */
  line: number | null;
  /** The syllable, or null for "extra". */
  syllable: string | null;
  /** The lyric of the note, or null for "unsung". */
  note: string | null;
  /** Seconds. */
  time: number;
}

export interface VsqImportOptions {
  /** 1-based vocal track. Default 1. */
  track?: number;
  /** Seconds added to every time (the start of the VSQ in the song). Default 0. */
  offset?: number;
}

export interface VsqImport {
  doc: CalibrationDoc;
  issues: VsqIssue[];
  /** The name of the imported track. */
  track: string;
}

/** One mora of a note. A note with several morae is split evenly. */
interface Sung {
  lyric: string;
  /** Romaji of the mora; "-" holds the syllable before it. */
  mora: string;
  phones: string;
  start: number;
  end: number;
  /** The note has other morae too: its inner boundaries are not measured. */
  split: boolean;
  /** Seconds of rest before it. */
  rest: number;
}

interface Syllable {
  line: number;
  text: string;
  /** Letters only, lowercase. */
  mora: string;
  phones: string;
  /** First syllable of its line. */
  first: boolean;
  /** The vowels a held note can have: "ou" for the long o of "yo|u", "n" for ん, "" for a closure. */
  held: string;
  /** The vowel that this syllable lengthens ("o" for the u of "yo|u"), or "". */
  lengthens: string;
}

const HOLD = '-';
/** A rest longer than this ends a held syllable (seconds). */
const MAX_HOLD_REST = 0.2;
/** A rest longer than this is more likely between two lines than inside one (seconds). */
const LINE_REST = 1;

/**
 * Whole numbers, so that equal paths compare equal. `extra` is the first note of an ad-lib, `extraNext` each one after it: as cheap
 * as a hold, so a long ad-lib never pulls a syllable away from its own note.
 */
const COST = { hold: 1, extraNext: 1, particle: 1, closure: 2, long: 3, restInLine: 8, nasal: 10, extra: 15, unsung: 20, mismatch: 30 };

const round6 = (x: number): number => Math.round(x * 1e6) / 1e6;
const phonesOf = (mora: string): string => dictionaryG2P('ja').phonesForWord(mora)?.join(' ') ?? mora;
const isClosure = (mora: string): boolean => mora === 'cl' || (mora.length === 1 && !'aiueon'.includes(mora));

/** The morae of a note lyric: kana, a hold sign, or romaji. */
function noteMorae(lyric: string): string[] {
  if (/^[-ー〜～]+$/.test(lyric)) return [HOLD];
  const kana = kanaMorae(lyric).map((m) => m.text);
  return kana.length > 0 ? kana : [lyric.toLowerCase()];
}

function sungMorae(vsq: Vsq, notes: Vsq['tracks'][number]['notes'], offset: number): Sung[] {
  const at = (tick: number): number => midiTickToSeconds(vsq.midi, tick) + offset;
  let before = Number.NEGATIVE_INFINITY;
  return notes.flatMap((n, k) => {
    const next = notes[k + 1];
    const start = at(n.tick);
    // One voice: a note stops where the next one starts.
    const end = at(next ? Math.min(n.tick + n.len, next.tick) : n.tick + n.len);
    const morae = noteMorae(n.lyric);
    const step = (end - start) / morae.length;
    const rest = start - before;
    before = end;
    return morae.map((mora, i): Sung => ({
      lyric: n.lyric,
      mora,
      phones: phonesOf(mora),
      start: start + i * step,
      end: i === morae.length - 1 ? end : start + (i + 1) * step,
      split: morae.length > 1,
      rest: i === 0 ? rest : 0,
    }));
  });
}

function lyricSyllables(lyrics: ParsedLyrics): Syllable[] {
  const out: Syllable[] = [];
  lyrics.definition.lines.forEach((l, line) => {
    let vowel = '';
    let first = true;
    for (const text of l.words.flatMap((w) => w.syllables)) {
      const mora = text.toLowerCase().replace(/[^a-z]/g, '');
      const lengthens = (mora === vowel && mora !== 'n') || (mora === 'u' && vowel === 'o') || (mora === 'i' && vowel === 'e') ? vowel : '';
      const own = /[aiueon]$/.test(mora) ? mora.at(-1)! : '';
      out.push({ line, text, mora, phones: phonesOf(mora), first, held: lengthens && lengthens !== own ? own + lengthens : own, lengthens });
      vowel = lengthens || own;
      first = false;
    }
  });
  return out;
}

function matchCost(n: Sung, s: Syllable): number {
  if (n.phones === s.phones || (isClosure(n.mora) && isClosure(s.mora))) return 0;
  if (s.lengthens !== '' && n.mora === s.lengthens) return 0;
  // The particles は and へ are written as they are spelled in some files.
  if ((n.lyric === 'は' && s.mora === 'wa') || (n.lyric === 'へ' && s.mora === 'e')) return COST.particle;
  return COST.mismatch;
}

function canHold(n: Sung, s: Syllable): boolean {
  return n.rest <= MAX_HOLD_REST && (n.mora === HOLD || (n.mora.length === 1 && s.held.includes(n.mora)));
}

/** The cost of a syllable that shares the note before it. A line always starts with a note of its own. */
function shareCost(s: Syllable): number {
  if (s.first) return Number.POSITIVE_INFINITY;
  if (isClosure(s.mora)) return COST.closure;
  if (s.lengthens !== '') return COST.long;
  return s.mora === 'n' ? COST.nasal : COST.unsung;
}

const enum Op {
  Match = 1,
  Hold,
  Extra,
  Share,
}

/**
 * The cheapest alignment, as steps in song order. The state is (notes used, syllables used, closed). An extra note closes the
 * syllable before it: the rest of an ad-lib does not hold it. Of equal paths, a syllable starts on the first note that can sing it.
 */
function align(notes: readonly Sung[], syl: readonly Syllable[]): Op[] {
  const width = syl.length + 1;
  const cost = new Float64Array((notes.length + 1) * width * 2).fill(Number.POSITIVE_INFINITY);
  const op = new Uint8Array(cost.length);
  const from = new Int32Array(cost.length);
  cost[0] = 0;
  const relax = (at: number, to: number, c: number, how: Op): void => {
    if (c < cost[to]! || (how === Op.Hold && c === cost[to])) {
      cost[to] = c;
      op[to] = how;
      from[to] = at;
    }
  };
  const share = syl.map(shareCost);
  for (let i = 0; i <= notes.length; i++) {
    const n = notes[i];
    for (let j = 0; j <= syl.length; j++) {
      const s = syl[j];
      for (let closed = 0; closed < 2; closed++) {
        const at = (i * width + j) * 2 + closed;
        const c = cost[at]!;
        if (c === Number.POSITIVE_INFINITY) continue;
        if (s) relax(at, at + 2, c + share[j]!, Op.Share);
        if (!n) continue;
        const next = ((i + 1) * width + j) * 2;
        if (s) relax(at, next + 2, c + matchCost(n, s) + (!s.first && n.rest > LINE_REST ? COST.restInLine : 0), Op.Match);
        if (closed === 0 && j > 0 && canHold(n, syl[j - 1]!)) relax(at, next, c + COST.hold, Op.Hold);
        relax(at, next + 1, c + (closed === 1 ? COST.extraNext : COST.extra), Op.Extra);
      }
    }
  }
  let at = cost.length - (cost.at(-2)! <= cost.at(-1)! ? 2 : 1);
  if (cost[at] === Number.POSITIVE_INFINITY) throw new Error(`VSQ import: the track has too few notes (${notes.length}) for the lyrics (${syl.length} syllables).`);
  const steps: Op[] = [];
  while (at > 0) {
    steps.push(op[at] as Op);
    at = from[at]!;
  }
  return steps.reverse();
}

/** Aligns the notes of a VSQ track with the lyrics and returns the calibration file (without sections) and the disagreements. */
export function importVsq(vsq: Vsq, lyrics: ParsedLyrics, options: VsqImportOptions = {}): VsqImport {
  const number = options.track ?? 1;
  const track = vsq.tracks[number - 1];
  if (!track) throw new Error(`VSQ import: no track ${number}. The file has: ${vsq.tracks.map((t, k) => `${k + 1} "${t.name}"`).join(', ')}.`);
  const notes = sungMorae(vsq, track.notes, options.offset ?? 0);
  if (notes.length > 0 && notes[0]!.start < 0) throw new Error(`VSQ import: the first note would start at ${round6(notes[0]!.start)} s, below 0. Use a larger offset.`);
  const syl = lyricSyllables(lyrics);

  // Each group is one matched note with its holds, and the syllables that share it.
  interface Group {
    start: number;
    end: number;
    from: number;
    count: number;
    measured: boolean;
  }
  const groups: Group[] = [];
  const issues: VsqIssue[] = [];
  let i = 0;
  let j = 0;
  for (const how of align(notes, syl)) {
    const group = groups.at(-1);
    if (how === Op.Share) {
      const s = syl[j++]!;
      group!.count++;
      if (shareCost(s) >= COST.nasal) issues.push({ kind: 'unsung', line: s.line, syllable: s.text, note: null, time: round6(group!.start) });
      continue;
    }
    const n = notes[i++]!;
    if (how === Op.Match) {
      const s = syl[j]!;
      const wrong = matchCost(n, s) === COST.mismatch;
      if (wrong) issues.push({ kind: 'mismatch', line: s.line, syllable: s.text, note: n.lyric, time: round6(n.start) });
      groups.push({ start: n.start, end: n.end, from: j++, count: 1, measured: !wrong && !n.split });
    } else if (how === Op.Hold) {
      group!.end = n.end;
    } else {
      issues.push({ kind: 'extra', line: j > 0 ? syl[j - 1]!.line : null, syllable: null, note: n.lyric, time: round6(n.start) });
    }
  }

  const times: Array<{ span: [number, number]; pinned: boolean }> = [];
  for (const g of groups) {
    const step = (g.end - g.start) / g.count;
    for (let k = 0; k < g.count; k++) {
      const end = k === g.count - 1 ? g.end : g.start + (k + 1) * step;
      times.push({ span: [round6(g.start + k * step), round6(end)], pinned: g.measured && g.count === 1 });
    }
  }

  let flat = 0;
  const lines = lyrics.definition.lines.map((l, li): CalLine => {
    const words = l.words.map((w, wi): CalWord => {
      const own = times.slice(flat, flat + w.syllables.length);
      flat += w.syllables.length;
      const join = lyrics.sylJoin[li]?.[wi];
      return {
        w: w.w,
        start: own[0]!.span[0],
        end: own.at(-1)!.span[1],
        syl: own.map((t) => t.span),
        sylText: w.syllables,
        sylCalibrated: own.map((t) => t.pinned),
        ...(join ? { sylJoin: join } : {}),
      };
    });
    return { i: li, text: l.text, start: words[0]!.start, end: words.at(-1)!.end, words };
  });
  return { doc: { format: 'words', fps: 60, method: 'vsq', sections: [], lines }, issues, track: track.name };
}

/** One issue as one line of text. */
export function formatVsqIssue(i: VsqIssue): string {
  const where = `${i.time.toFixed(3)} s, line ${i.line ?? '-'}`;
  if (i.kind === 'extra') return `${where}: note "${i.note}" is not in the lyrics.`;
  if (i.kind === 'unsung') return `${where}: syllable "${i.syllable}" has no note.`;
  return `${where}: note "${i.note}" for syllable "${i.syllable}".`;
}

/**
 * The lead singer's calibration file from `file` and user_input/lyrics.txt (Japanese romaji) of the song folder `dir`. Nothing is
 * written. The sections of the calibration file that the song has now are kept.
 */
export function songVsqImport(dir: string, file: string, options: VsqImportOptions = {}): VsqImport {
  const lyricsFile = path.join(dir, 'user_input', 'lyrics.txt');
  if (!fs.existsSync(lyricsFile)) throw new Error(`Lyrics not found: ${lyricsFile}`);
  const lyrics = parseLyricsText(fs.readFileSync(lyricsFile, 'utf8'), 'ja');
  const result = importVsq(parseVsq(new Uint8Array(fs.readFileSync(file))), lyrics, options);
  if (fs.existsSync(songFolderPaths(dir).calibratedFile)) result.doc.sections = readCalibratedLyrics(dir).sections;
  return result;
}
