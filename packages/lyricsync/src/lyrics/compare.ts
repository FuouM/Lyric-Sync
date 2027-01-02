// src/lyrics/compare.ts
// Lyrics the user has against the words heard in the vocal ("Compare with vocal"): a rough start for each line, singing that the lyrics lack with
// text to insert, and lines that are perhaps not sung. The matching itself is match-heard.ts; this gives it the sounds of both sides.
import { isRecord } from '../guards.ts';
import type { Language, LyricsDefinition, StartWindow } from '../types.ts';
import { dictionaryG2P, pronounceAs } from './dictionary.ts';
import { matchPasted, MIN_HEARD_SHARE, type Matching } from './match-heard.ts';
import { pronunciationKey, type Pronunciations } from './parse.ts';
import { approximateEnglishPhonemes } from './phoneme-suggest.ts';
import { scanLyricLines, type LyricToken } from './scan.ts';
import { resolveSyllables } from './syllabify.ts';

/** One heard English word or Japanese mora. */
export interface HeardUnit {
  /** What the dictionary knows it by. */
  sound: string;
  /** Roughly when it starts, in seconds. */
  start: number;
  /** How the word is written in lyrics, on its first unit. */
  word?: string;
  /** It starts a line (there is a pause before it). */
  line?: boolean;
}

export interface HeardSong {
  language: Language;
  units: HeardUnit[];
  /** "1" for every 0.1 s in which there is voice, "0" for the others. */
  voiced: string;
}

export interface MissingSinging {
  start: number;
  end: number;
  /** Lyric lines [from, to) that it sings again, or null. */
  repeats: { from: number; to: number } | null;
  /** The singing as lyrics lines. */
  text: string;
  /** Some of `text` is in the heard words, not the user's. */
  asHeard: boolean;
  /** Put this at this offset of the lyrics text to add the lines there. */
  insert: { at: number; text: string };
}

export interface Comparison {
  /** Lyric lines, and how many of them got a rough start. */
  lines: number;
  placed: number;
  /** Most of the lyrics was not heard: nothing is said about lines that are not sung. */
  unclear: boolean;
  missing: MissingSinging[];
  /** Lyric lines [from, to) that are perhaps not sung. */
  unsung: Array<{ from: number; to: number }>;
}

/** Words or morae with no sound the dictionary knows have no phones: they match nothing. */
function soundsOfToken(token: LyricToken, language: Language, pronunciations: Pronunciations): string[][] {
  const g2p = dictionaryG2P(language);
  const word = token.word.replace(language === 'ja' ? /[|+()]/g : /\|/g, '');
  if (language === 'ja') {
    const written = token.word.replace(/[()]/g, '').split(/[|+]/);
    let morae = written;
    try {
      morae = resolveSyllables({ w: word }, written.length > 1 ? written : null, 'ja');
    } catch {
      // Not romaji the parser reads (the lyrics check says so): each written part is a mora.
    }
    return morae.map((m) => g2p.phonesForWord(m) ?? []);
  }
  if (token.phones !== null) {
    try {
      return [token.phones.split('|').flatMap((p) => pronounceAs(p, language))];
    } catch {
      // A mistake in the phones: the word as it is spelled.
    }
  }
  return [pronunciations[pronunciationKey(word)] ?? g2p.phonesForWord(word) ?? approximateEnglishPhonemes(word) ?? []];
}

interface MatchedText {
  lines: Array<{ lineNo: number; from: number; to: number; tokens: LyricToken[] }>;
  /** Of each unit of the lyrics, in order: its line and its word in it. */
  places: Array<{ line: number; token: number }>;
  matching: Matching;
}

function match(text: string, pronunciations: Pronunciations, heard: HeardSong): MatchedText {
  const g2p = dictionaryG2P(heard.language);
  const lines = scanLyricLines(text);
  const places: MatchedText['places'] = [];
  const pasted = lines.map((l) =>
    l.tokens.flatMap((t, token) => {
      const sounds = soundsOfToken(t, heard.language, pronunciations);
      for (let k = 0; k < sounds.length; k++) places.push({ line: l.index, token });
      return sounds;
    })
  );
  const units = heard.units.map((u) => ({
    start: u.start,
    sounds: g2p.phonesForWord(u.sound) ?? (heard.language === 'en' ? (approximateEnglishPhonemes(u.sound) ?? []) : [u.sound]),
  }));
  const voice = new Float64Array(heard.voiced.length + 1);
  for (let i = 0; i < heard.voiced.length; i++) voice[i + 1] = voice[i]! + (heard.voiced[i] === '1' ? 0.1 : 0);
  const voicedUntil = (t: number) => voice[Math.max(0, Math.min(heard.voiced.length, Math.round(t * 10)))]!;
  return { lines, places, matching: matchPasted(units, pasted, (from, to) => voicedUntil(to) - voicedUntil(from)) };
}

/** What a missing passage sings, as lyrics lines: the user's own words where it repeats them, the heard words elsewhere. */
function passageText(run: Matching['missing'][number], { lines, places }: MatchedText, heard: readonly HeardUnit[]): string {
  const out: string[] = [];
  const write = (word: string, newLine: boolean) => {
    if (newLine || out.length === 0) out.push(word);
    else out[out.length - 1] += ` ${word}`;
  };
  for (const part of run.text) {
    if (part.source === 'heard') {
      for (const u of heard.slice(part.from, part.to)) if (u.word !== undefined) write(u.word, u.line === true);
      continue;
    }
    let last: { line: number; token: number } | null = null;
    for (const p of places.slice(part.from, part.to)) {
      if (last?.line === p.line && last.token === p.token) continue;
      write(lines[p.line]!.tokens[p.token]!.text, last !== null ? last.line !== p.line : p.token === 0);
      last = p;
    }
  }
  return out.join('\n');
}

/** A line of which less than this share was heard (a few words that other singing has too) does not say what is sung before or after it. */
const UNSURE_SHARE = 0.5;

/**
 * The lyric line that a missing passage goes before. Between the lines around it that were heard there may be lines that hardly were: then the
 * passage goes to a stanza break among them, if there is one, and not into a stanza.
 */
function placeOfPassage(beforeLine: number, { lines, matching }: MatchedText): number {
  const opensStanza = (k: number) => k === 0 || k === lines.length || lines[k]!.lineNo > lines[k - 1]!.lineNo + 1;
  for (let k = beforeLine; ; k--) {
    if (opensStanza(k)) return k;
    if (matching.lines[k - 1]!.heard >= UNSURE_SHARE) return beforeLine;
  }
}

/** Compares a lyrics text with the words heard in its vocal. Works on text that still has problems the lyrics check reports. */
export function compareWithHeard(text: string, pronunciations: Pronunciations, heard: HeardSong): Comparison {
  const m = match(text, pronunciations, heard);
  const { lines, matching } = m;
  const missing = matching.missing.flatMap((run): MissingSinging[] => {
    const sung = passageText(run, m, heard.units);
    if (sung === '') return [];
    const place = placeOfPassage(run.beforeLine, m);
    const before = lines[place - 1];
    const next = lines[place];
    // After the line before it, so that a header in between stays with the lines below; above the song's first line otherwise.
    const insert = before ? { at: before.to, text: `\n\n${sung}${next?.lineNo === before.lineNo + 1 ? '\n' : ''}` } : { at: next?.from ?? 0, text: `${sung}\n\n` };
    return [{ start: run.start, end: run.end, repeats: run.repeats && { from: run.repeats.from, to: run.repeats.to }, text: sung, asHeard: run.text.some((p) => p.source === 'heard'), insert }];
  });
  return {
    lines: lines.length,
    placed: matching.lines.filter((l) => l.window !== null).length,
    unclear: matching.heardShare < MIN_HEARD_SHARE,
    missing,
    unsung: matching.unsung.map(({ from, to }) => ({ from, to })),
  };
}

/**
 * Gives every line of `definition` (parsed from `text`) that was heard at one clear place a rough start (LyricLine.startsIn). A start the lyrics
 * give themselves (a time on a section header) stays, and one that contradicts it is left out. Returns how many lines have got one.
 */
export function addHeardStarts(definition: LyricsDefinition, text: string, pronunciations: Pronunciations, heard: HeardSong): number {
  if (heard.language !== definition.language) return 0;
  const windows = match(text, pronunciations, heard).matching.lines.map((l) => l.window);
  const given = definition.lines.map((l) => l.startsIn);
  const clashes = ([from, to]: [number, number], line: number) =>
    given.some((g: StartWindow | undefined, k) => g !== undefined && ((k < line && g[0] !== null && to < g[0]) || (k > line && g[1] !== null && from > g[1])));
  let placed = 0;
  definition.lines.forEach((l, k) => {
    const w = windows[k];
    if (!w || l.startsIn || clashes(w, k)) return;
    l.startsIn = [Number(w[0].toFixed(2)), Number(w[1].toFixed(2))];
    placed++;
  });
  return placed;
}

/** Checks a HeardSong that came from a file or the browser. */
export function parseHeardSong(raw: unknown): HeardSong {
  const isUnit = (u: unknown): u is HeardUnit =>
    isRecord(u) && typeof u.sound === 'string' && typeof u.start === 'number' && Number.isFinite(u.start) && (u.word === undefined || typeof u.word === 'string') && (u.line === undefined || typeof u.line === 'boolean');
  if (!isRecord(raw) || (raw.language !== 'en' && raw.language !== 'ja') || typeof raw.voiced !== 'string' || !/^[01]*$/.test(raw.voiced) || !Array.isArray(raw.units) || !raw.units.every(isUnit)) {
    throw new Error('The heard words need a language, units with a sound and a start, and the voiced tenths of a second.');
  }
  return { language: raw.language, units: raw.units, voiced: raw.voiced };
}
