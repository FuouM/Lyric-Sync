// src/lyrics/parse.ts
// Lyrics input -> LyricsDefinition.
//
// Plain text (.txt):
//   [Verse 1]                 section header (optional; applies to the lines below)
//   [Verse 1] @ 0:32          the same, with roughly when it starts (m:ss or seconds); a hint for the aligners, on any of the headers
//   # comment                 ignored, as are blank lines
//   one lyric line per line   words separated by spaces; "re|con|cil|i|a|tion" gives explicit syllables;
//                             Japanese: "ko+n|ni|chi|wa", "+" is a "|" whose syllables are shown as one unit (display only);
//                             "(i)" marks a backing-vocal word (kept in the text, ignored by the dictionary)
// JSON (.json):
//   { "language": "en", "lines": [ "plain text line", { "section": "chorus", "text": "optional", "words": [ "free", { "w": "any", "syllables": ["an","y"], "phones": ["eh","n","iy"] } ] } ] }
//   Use JSON for explicit pronunciations (`phones`) of words the dictionary lacks; the text parser takes them as a separate
//   `pronunciations` map (pronunciationKey(word) -> phones).
// Every sung line of the song must be present, in order: the forced aligner consumes the lyrics as one continuous text.

import * as fs from 'node:fs';
import * as path from 'node:path';
import { isRecord, isStringArray } from '../guards.ts';
import type { Language, LyricLine, LyricsDefinition, LyricWord, StartWindow } from '../types.ts';
import { dictionaryG2P, pronounceAs } from './dictionary.ts';
import { resolveSyllables } from './syllabify.ts';
import { stripPunctuation } from './clean.ts';
import { formatSectionTime, scanLyricsText, splitBracedToken, type ScannedLine } from './scan.ts';

/** Hand-added pronunciations, keyed by pronunciationKey(word). */
export type Pronunciations = Record<string, string[]>;

/** The key a word's pronunciation is stored under: lowercase, surrounding punctuation trimmed (as the dictionary lookup does). */
export function pronunciationKey(word: string): string {
  return stripPunctuation(word.toLowerCase());
}

export interface LyricsIssue {
  /** 0-based lyric line index (headers, comments and blank lines are not counted). */
  line: number;
  word: string;
  message: string;
  /** True when the word has no pronunciation (neither dictionary nor `pronunciations`); add one to fix it. */
  unknown: boolean;
}

export interface AutoSplitNote {
  line: number;
  word: string;
  syllables: string[];
}

/** Per line, per word: which gaps between syllables the lyrics text joins with `+` (display only), or null for a word without a join. */
export type SylJoins = Array<Array<boolean[] | null>>;

export interface ParsedLyrics {
  definition: LyricsDefinition;
  /** Multi-syllable words whose syllables were derived (not written explicitly); review these. */
  autoSplit: AutoSplitNote[];
  /** The `+` joins of the text. They are not part of the definition: the solver never sees them. */
  sylJoin: SylJoins;
}

interface RawWord {
  w: string;
  explicit: string[] | null;
  phones?: string[];
  /** Gaps between the explicit syllables shown as one unit (`+`), when any. Display only. */
  join?: boolean[];
}

interface RawLine {
  section?: string;
  startsIn?: StartWindow;
  text?: string;
  words: RawWord[];
}

function tokenToRawWord(token: string, where: string, language?: Language): RawWord {
  let wordToken = token;
  let phones: string[] | undefined;

  // Direct phoneme syntax: word{p h o n e s} or syl|la|ble{ph1 | ph2}
  const braced = splitBracedToken(token);
  if (braced.phones !== null) {
    wordToken = braced.word;
    const pronInput = braced.phones.trim();
    if (pronInput.length > 0 && language) {
      if (pronInput.includes('|')) {
        const phoneChunks = pronInput.split('|').map((c) => c.trim());
        const sylParts = wordToken.split(language === 'ja' ? /[|+]/ : '|');
        if (sylParts.length !== phoneChunks.length) {
          throw new Error(
            `${where} ("${token}"): syllable count (${sylParts.length}) in "${wordToken}" does not match phoneme chunks (${phoneChunks.length}) in "{${pronInput}}".`
          );
        }
        try {
          phones = phoneChunks.flatMap((chunk, idx) => {
            if (chunk.length === 0) throw new Error(`empty phoneme chunk at index ${idx + 1}`);
            return pronounceAs(chunk, language);
          });
        } catch (e: unknown) {
          throw new Error(`${where} ("${token}"): ${e instanceof Error ? e.message : String(e)}`);
        }
      } else {
        try {
          phones = pronounceAs(pronInput, language);
        } catch (e: unknown) {
          throw new Error(`${where} ("${token}"): ${e instanceof Error ? e.message : String(e)}`);
        }
      }
    }
  }

  if (!/[A-Za-z]/.test(wordToken)) throw new Error(`${where}: token "${wordToken}" has no letters.`);
  // Japanese: "+" is a "|" whose two syllables are shown as one ("ko+n"); the solver gets the same syllables either way.
  const separator = language === 'ja' ? /[|+]/ : /\|/;
  if (!separator.test(wordToken)) return { w: wordToken, explicit: null, phones };
  const parts = wordToken.split(separator);
  if (parts.some((p) => p.length === 0)) throw new Error(`${where}: token "${wordToken}" has an empty syllable.`);
  const join = [...wordToken.matchAll(/[|+]/g)].map((m) => language === 'ja' && m[0] === '+');
  return { w: parts.join(''), explicit: parts, phones, ...(join.some(Boolean) ? { join } : {}) };
}

/** A `[Section]` header and how many lyric lines follow it before the next header (0 for an instrumental section). */
export interface SectionOutline {
  name: string;
  lines: number;
  /** The rough start time written on the header, when there is one. */
  at?: number;
}

/** How far off a section's marked time may be, in seconds. */
export const SECTION_TIME_TOLERANCE = 5;

/**
 * What the times on the section headers say about when lines start, by line index. The first line of a marked section starts near its
 * mark; a marked section without lines (an intro, a solo) lies between the line before it and the line after it.
 */
function startWindows(scanned: ScannedLine[]): Map<number, StartWindow> {
  const windows = new Map<number, StartWindow>();
  const limit = (line: number, from: number | null, to: number | null) => {
    const w = windows.get(line) ?? [null, null];
    if (from !== null) w[0] = Math.max(w[0] ?? 0, from);
    if (to !== null) w[1] = Math.min(w[1] ?? Infinity, to);
    windows.set(line, w);
  };
  const total = scanned.reduce((n, l) => n + (l.kind === 'lyric' ? 1 : 0), 0);
  let next = 0;
  let before: { name: string; at: number } | null = null;
  for (const [i, l] of scanned.entries()) {
    if (l.kind === 'lyric') next = l.index + 1;
    if (l.kind !== 'section' || l.at === undefined) continue;
    if (l.at === null) throw new Error(`line ${l.lineNo + 1} ([${l.name}]): write the time after "@" as minutes and seconds, such as 1:05.`);
    if (before !== null && l.at <= before.at) {
      throw new Error(`line ${l.lineNo + 1}: [${l.name}] is marked at ${formatSectionTime(l.at)}, but [${before.name}] before it at ${formatSectionTime(before.at)}. Sections go in the order they are sung.`);
    }
    before = { name: l.name, at: l.at };
    const following = scanned.slice(i + 1).find((x) => x.kind === 'lyric' || x.kind === 'section');
    const from = Math.max(0, l.at - SECTION_TIME_TOLERANCE);
    const to = l.at + SECTION_TIME_TOLERANCE;
    if (following?.kind === 'lyric') limit(next, from, to);
    else {
      if (next < total) limit(next, from, null);
      if (next > 0) limit(next - 1, null, to);
    }
  }
  return windows;
}

function parseTextLines(text: string, language?: Language): { lines: RawLine[]; pronunciations: Pronunciations } {
  const lines: RawLine[] = [];
  const pronunciations: Pronunciations = {};

  const scanned = scanLyricsText(text);
  const windows = startWindows(scanned);
  for (const l of scanned) {
    if (l.kind === 'pron' && language) {
      try {
        pronunciations[pronunciationKey(l.word)] = pronounceAs(l.value, language);
      } catch (e: unknown) {
        throw new Error(`line ${l.lineNo + 1} (@pron ${l.word}): ${e instanceof Error ? e.message : String(e)}`);
      }
    }
    if (l.kind !== 'lyric') continue;
    const words = l.tokens.map((tok) => tokenToRawWord(tok.text, `line ${l.lineNo + 1}`, language));
    lines.push({ section: l.section, startsIn: windows.get(l.index), words });
  }
  return { lines, pronunciations };
}

/** Every `[Section]` header of a lyrics text in order, empty (instrumental) ones included. */
export function lyricsSectionOutline(text: string): SectionOutline[] {
  const outline: SectionOutline[] = [];
  for (const l of scanLyricsText(text)) {
    if (l.kind === 'section') outline.push({ name: l.name, lines: 0, ...(typeof l.at === 'number' ? { at: l.at } : {}) });
    else if (l.kind === 'lyric' && outline.length > 0) outline.at(-1)!.lines++;
  }
  return outline;
}

function readStartWindow(raw: unknown, where: string): StartWindow | undefined {
  if (raw === undefined) return undefined;
  const bound = (v: unknown): v is number | null => v === null || (typeof v === 'number' && Number.isFinite(v));
  if (!Array.isArray(raw) || raw.length !== 2 || !bound(raw[0]) || !bound(raw[1])) throw new Error(`${where}: startsIn must be [earliest, latest] in seconds, null where unknown.`);
  return [raw[0], raw[1]];
}

function parseJsonLines(raw: unknown): { language: Language | null; lines: RawLine[] } {
  if (!isRecord(raw) || !Array.isArray(raw.lines)) throw new Error('Lyrics JSON must be an object with a "lines" array.');
  let language: Language | null = null;
  if (raw.language !== undefined) {
    if (raw.language !== 'en' && raw.language !== 'ja') throw new Error(`Lyrics JSON language must be "en" or "ja", got ${JSON.stringify(raw.language)}.`);
    language = raw.language;
  }
  const lines = raw.lines.map((entry: unknown, i: number): RawLine => {
    const where = `lines[${i}]`;
    if (typeof entry === 'string') {
      const words = entry.trim().split(/\s+/).filter((t) => t.length > 0).map((tok) => tokenToRawWord(tok, where));
      return { words };
    }
    if (!isRecord(entry) || !Array.isArray(entry.words)) throw new Error(`${where} must be a string or an object with a "words" array.`);
    const words = entry.words.map((w: unknown, wi: number): RawWord => {
      const wh = `${where}.words[${wi}]`;
      if (typeof w === 'string') return tokenToRawWord(w, wh);
      if (!isRecord(w) || typeof w.w !== 'string') throw new Error(`${wh} must be a string or an object with a string "w".`);
      const explicit = w.syllables === undefined ? null : isStringArray(w.syllables) ? w.syllables : null;
      if (w.syllables !== undefined && explicit === null) throw new Error(`${wh}.syllables must be an array of strings.`);
      if (w.phones !== undefined && !isStringArray(w.phones)) throw new Error(`${wh}.phones must be an array of strings.`);
      if (w.sylJoin !== undefined && (explicit === null || !Array.isArray(w.sylJoin) || w.sylJoin.length !== explicit.length - 1 || !w.sylJoin.every((j: unknown) => typeof j === 'boolean'))) {
        throw new Error(`${wh}.sylJoin must be one boolean per gap between the syllables (and needs "syllables").`);
      }
      return { w: w.w, explicit, phones: w.phones, ...(w.sylJoin ? { join: w.sylJoin as boolean[] } : {}) };
    });
    return {
      section: typeof entry.section === 'string' ? entry.section : undefined,
      startsIn: readStartWindow(entry.startsIn, where),
      text: typeof entry.text === 'string' ? entry.text : undefined,
      words,
    };
  });
  return { language, lines };
}

function build(rawLines: RawLine[], language: Language): ParsedLyrics {
  if (rawLines.length === 0) throw new Error('The lyrics contain no lines.');
  const autoSplit: AutoSplitNote[] = [];
  const sylJoin: SylJoins = [];
  const lines: LyricLine[] = rawLines.map((rl, index) => {
    if (rl.words.length === 0) throw new Error(`Lyric line ${index} has no words.`);
    sylJoin.push(rl.words.map((rw) => rw.join ?? null));
    const words: LyricWord[] = rl.words.map((rw) => {
      const syllables = resolveSyllables({ w: rw.w, phones: rw.phones }, rw.explicit, language);
      if (rw.explicit === null && syllables.length > 1) autoSplit.push({ line: index, word: rw.w, syllables });
      const word: LyricWord = { w: rw.w, syllables };
      if (rw.phones) word.phones = rw.phones;
      return word;
    });
    const line: LyricLine = { index, text: rl.text ?? words.map((w) => w.w).join(' '), words };
    if (rl.section) line.section = rl.section;
    if (rl.startsIn) line.startsIn = rl.startsIn;
    return line;
  });
  return { definition: { language, lines }, autoSplit, sylJoin };
}

function withPronunciations(lines: RawLine[], pronunciations: Pronunciations): RawLine[] {
  for (const l of lines) {
    for (const w of l.words) {
      const phones = pronunciations[pronunciationKey(w.w)];
      if (phones && !w.phones) w.phones = phones;
    }
  }
  return lines;
}

export function parseLyricsText(text: string, language: Language, pronunciations: Pronunciations = {}): ParsedLyrics {
  const parsed = parseTextLines(text, language);
  const combined = { ...parsed.pronunciations, ...pronunciations };
  return build(withPronunciations(parsed.lines, combined), language);
}

/** Every word problem of a lyrics text at once (parseLyricsText stops at the first). Line-level syntax errors still throw. */
export function lintLyricsText(text: string, language: Language, pronunciations: Pronunciations = {}): LyricsIssue[] {
  const issues: LyricsIssue[] = [];
  const parsed = parseTextLines(text, language);
  const combined = { ...parsed.pronunciations, ...pronunciations };
  withPronunciations(parsed.lines, combined).forEach((rl, line) => {
    for (const rw of rl.words) {
      try {
        resolveSyllables({ w: rw.w, phones: rw.phones }, rw.explicit, language);
      } catch (e: unknown) {
        const unknown = !rw.phones && dictionaryG2P(language).phonesForWord(rw.w) === null;
        issues.push({ line, word: rw.w, message: e instanceof Error ? e.message : String(e), unknown });
      }
    }
  });
  return issues;
}

export function parseLyricsJson(raw: unknown, language: Language): ParsedLyrics {
  const parsed = parseJsonLines(raw);
  if (parsed.language !== null && parsed.language !== language) {
    throw new Error(`Lyrics JSON declares language "${parsed.language}" but the workspace language is "${language}".`);
  }
  return build(parsed.lines, language);
}

/** Reads a .txt or .json lyrics file. */
export function readLyricsFile(file: string, language: Language): ParsedLyrics {
  if (!fs.existsSync(file)) throw new Error(`Lyrics file not found: ${file}`);
  const content = fs.readFileSync(file, 'utf8');
  const ext = path.extname(file).toLowerCase();
  if (ext === '.json') return parseLyricsJson(JSON.parse(content) as unknown, language);
  if (ext === '.txt') return parseLyricsText(content, language);
  throw new Error(`Unsupported lyrics file type "${ext}" (expected .txt or .json): ${file}`);
}

/** Validates a definition read back from disk (lyrics.def.json, possibly hand-edited) and returns it typed. Pronunciations were resolved when it was first parsed. */
export function parseStoredDefinition(raw: unknown): LyricsDefinition {
  if (!isRecord(raw) || (raw.language !== 'en' && raw.language !== 'ja') || !Array.isArray(raw.lines) || raw.lines.length === 0) {
    throw new Error('Malformed lyrics definition: expected {"language":"en"|"ja","lines":[...]} with at least one line.');
  }
  const language = raw.language;
  const lines = raw.lines.map((l: unknown, i: number): LyricLine => {
    if (!isRecord(l) || typeof l.text !== 'string' || !Array.isArray(l.words) || l.words.length === 0) throw new Error(`Lyrics definition line ${i} is malformed (needs text and words).`);
    if (l.index !== i) throw new Error(`Lyrics definition line ${i} has index ${String(l.index)}.`);
    const words = l.words.map((w: unknown, wi: number): LyricWord => {
      if (!isRecord(w) || typeof w.w !== 'string' || !isStringArray(w.syllables) || w.syllables.length === 0) {
        throw new Error(`Lyrics definition line ${i} word ${wi} is malformed (needs w and a non-empty syllables array).`);
      }
      if (w.phones !== undefined && !isStringArray(w.phones)) throw new Error(`Lyrics definition line ${i} word ${wi}: phones must be an array of strings.`);
      const word: LyricWord = { w: w.w, syllables: w.syllables };
      if (w.phones) word.phones = w.phones;
      return word;
    });
    const line: LyricLine = { index: i, text: l.text, words };
    if (typeof l.section === 'string') line.section = l.section;
    const startsIn = readStartWindow(l.startsIn, `Lyrics definition line ${i}`);
    if (startsIn) line.startsIn = startsIn;
    return line;
  });
  return { language, lines };
}
