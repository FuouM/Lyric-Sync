// src/sheet/sheet.ts
// The song sheet: what plays in each bar, from the transcription, the beat grid, the timed lyrics and the loudness of the mix.
// text.ts prints it. No Node or Bun imports.
import type { FeaturesDocument } from 'beatsync';
import { beatAt, beatTime } from '../beat-grid.ts';
import type { CalibrationDoc } from '../calibration-doc.ts';
import { DEFAULT_PARTS, type DrumHit, type DrumKind, type PartName, type TranscribedNote, type Transcription, type VocalNote } from '../transcribe/types.ts';
import { barIndex, snap, songBars, usualMeter, type Bar } from './bars.ts';
import { findChords, pitchClassTime, rankKeys, type Key } from './harmony.ts';

/** `confidence` of a vocal note below which its pitch is unsure (docs/transcribe.md). */
const SURE_PITCH = 0.7;
/** Lead of a chord over the best other one below which it is unsure (docs/sheet.md). */
const SURE_CHORD = 0.15;
/** General MIDI programs from here on are percussion and sound effects: their pitches say nothing about a chord. */
const FIRST_NOISE_PROGRAM = 112;
/** Lead of a key over the key of the song that makes a section one of its own. */
const OTHER_KEY = 0.2;

export interface SheetNote {
  /** Beat in the bar, from 1. */
  at: number;
  /** Beats. */
  length: number;
  /** MIDI key. */
  pitch: number;
}
export interface SheetVocalNote extends SheetNote {
  sure: boolean;
}
/** The notes that start together on the piano, or on an instrument of the "other" stem: the highest, and how many are under it. */
export interface SheetPianoNote extends SheetNote {
  under: number;
}
/** What an instrument of the "other" stem plays in a bar. */
export interface SheetOtherTrack {
  /** dettato's guess. */
  instrument: string;
  notes: SheetPianoNote[];
}
export interface SheetSyllable {
  at: number;
  text: string;
  /** How it joins the syllable before it: the same word, a new word or a new lyric line. */
  join: 'word' | 'space' | 'line';
  /** False when the transcription has no note for it. */
  pitched: boolean;
}
export interface SheetHit {
  at: number;
  drum: DrumKind;
}
export interface SheetChord {
  at: number;
  /** Pitch classes, 0 = C. `bass` is null when the root is the lowest. */
  root: number;
  quality: string;
  bass: number | null;
  sure: boolean;
}

export interface SheetBar extends Bar {
  /** Places per beat that `at` is rounded to: 4, or 3 in a bar of triplets. */
  steps: 3 | 4;
  /** 0 to 9, 9 = the loudest bar. Null without features.json. */
  loud: number | null;
  /** Null when the song has no such part (chords: no piano and no other). */
  chords: SheetChord[] | null;
  vocal: SheetVocalNote[] | null;
  lyric: SheetSyllable[] | null;
  piano: SheetPianoNote[] | null;
  bass: SheetNote[] | null;
  drums: SheetHit[] | null;
  /** The instruments of the "other" stem that start a note in the bar. */
  other: SheetOtherTrack[] | null;
}

export interface SheetSection {
  name: string;
  /** Numbers of its first and last bar. */
  from: number;
  to: number;
  /** Set when it differs from the tempo of the song. */
  bpm: number | null;
  /** Set when its notes fit another key clearly better than the key of the song. */
  key: Key | null;
}

export interface SongSheet {
  v: 1;
  title: string;
  duration: number;
  bpm: number;
  /** Beats per bar of most bars. */
  meter: number;
  /** The best three keys, the best first. Empty when no pitched part was transcribed. */
  keys: Key[];
  parts: Partial<Record<PartName, { notes: number; unsure?: number; instruments?: Array<{ name: string; notes: number }> }>>;
  /** True when each syllable of `lyric` that is `pitched` belongs to a vocal note, in order. */
  lyricPaired: boolean;
  /** What the sheet could not show, or shows from files that do not agree. */
  warnings: string[];
  sections: SheetSection[];
  bars: SheetBar[];
}

export interface SheetInput {
  title: string;
  timing: { beats: number[]; downbeats: number[]; bpm: number; duration: number };
  transcription: Transcription | null;
  /** The lead's timed syllables. */
  lyrics: CalibrationDoc | null;
  features: FeaturesDocument | null;
}

/** Notes that start within this many seconds of each other are one stroke of the piano. */
const TOGETHER = 0.04;

interface Syllable {
  start: number;
  text: string;
  line: number;
  word: number;
  pitched: boolean;
}

const keyOf = (n: { line?: number; word?: number; syllable?: number }): string => `${n.line}:${n.word}:${n.syllable}`;

/** The sung syllables. Those of the lyrics file, unless the vocal notes were read from other lyrics or times: then those of the notes. */
function syllables(lyrics: CalibrationDoc | null, vocal: readonly VocalNote[] | null, warnings: string[]): Syllable[] | null {
  const noted = (vocal ?? []).flatMap((n) => (n.text === undefined ? [] : [{ start: n.start, text: n.text, line: n.line!, word: n.word!, key: keyOf(n) }]));
  if (lyrics) {
    const all = lyrics.lines.flatMap((l) => l.words.flatMap((w, word) => w.syl.map(([start], syllable) => ({ start, text: w.sylText[syllable]!, line: l.i, word, key: keyOf({ line: l.i, word, syllable }) }))));
    const byKey = new Map(all.map((s) => [s.key, s]));
    const agree = noted.every((n) => byKey.get(n.key)?.text === n.text && Math.abs(byKey.get(n.key)!.start - n.start) < 0.02);
    if (agree) {
      if (vocal && noted.length === 0 && all.length > 0) warnings.push('The vocal was read without lyrics: its notes do not belong to the syllables. Run "lyricsync transcribe --only vocal" again to pair them.');
      const has = new Set(noted.map((n) => n.key));
      return all.map((s) => ({ ...s, pitched: noted.length === 0 || has.has(s.key) })).sort((a, b) => a.start - b.start);
    }
    warnings.push('The lyrics changed after the vocal was transcribed. The sheet shows the older ones: run "lyricsync transcribe --only vocal" again.');
  }
  return noted.length > 0 ? noted.map((s) => ({ ...s, pitched: true })).sort((a, b) => a.start - b.start) : null;
}

/** The highest note of each stroke, with the number of notes under it. */
function strokes<T extends TranscribedNote>(notes: readonly T[]): Array<T & { under: number }> {
  const out: Array<T & { under: number }> = [];
  let first = -Infinity;
  for (const n of [...notes].sort((a, b) => a.start - b.start)) {
    const last = out.at(-1);
    if (last && n.start - first < TOGETHER) {
      if (n.pitch > last.pitch) Object.assign(last, { pitch: n.pitch, end: n.end, velocity: n.velocity });
      last.under++;
    } else {
      out.push({ ...n, under: 0 });
      first = n.start;
    }
  }
  return out;
}

/** 0 to 9: the mean level of each bar next to that of the loudest one. */
function loudness(bars: readonly Bar[], features: FeaturesDocument | null): Array<number | null> {
  if (!features) return bars.map(() => null);
  const { fps, envelopes } = features;
  const means = bars.map((b) => {
    const part = envelopes.rms.slice(Math.max(0, Math.round(b.start * fps)), Math.max(0, Math.round(b.end * fps)));
    return part.length === 0 ? 0 : part.reduce((x, y) => x + y, 0) / part.length;
  });
  const top = Math.max(...means) || 1;
  return means.map((m) => Math.round((9 * m) / top));
}

const isRelative = (a: Key, b: Key): boolean => a.mode !== b.mode && (a.mode === 'minor' ? (a.tonic + 3) % 12 === b.tonic : (b.tonic + 3) % 12 === a.tonic);

export function buildSheet(input: SheetInput): SongSheet {
  const { title, timing, transcription, lyrics, features } = input;
  const { vocal, piano, bass, drums, other } = transcription?.parts ?? {};
  const warnings: string[] = [];
  const sung = syllables(lyrics, vocal?.notes ?? null, warnings);
  const top = piano ? strokes(piano.notes) : null;
  const band = other ? other.tracks.flatMap((_, i) => strokes(other.notes.filter((n) => n.track === i))) : null;
  const tonal = other?.notes.filter((n) => other.tracks[n.track]!.program < FIRST_NOISE_PROGRAM) ?? [];
  const beatOf = (t: number): number => beatAt(timing.beats, t);

  const starts = [...(vocal?.notes ?? []), ...(top ?? []), ...(bass?.notes ?? []), ...(band ?? []), ...(sung ?? [])].map((n) => n.start).concat((drums?.hits ?? []).map((h) => h.time));
  const bars = songBars(timing, starts.reduce((a, b) => Math.min(a, b), Infinity), timing.duration);
  const inBar = <T>(items: readonly T[], start: (item: T) => number): T[][] => {
    const out: T[][] = bars.map(() => []);
    for (const item of [...items].sort((a, b) => start(a) - start(b))) out[barIndex(bars, snap(beatOf(start(item)), 4))]!.push(item);
    return out;
  };

  const placed = {
    vocal: inBar(vocal?.notes ?? [], (n) => n.start),
    piano: inBar(top ?? [], (n) => n.start),
    bass: inBar(bass?.notes ?? [], (n) => n.start),
    drums: inBar(drums?.hits ?? [], (h: DrumHit) => h.time),
    other: inBar(band ?? [], (n) => n.start),
    sung: inBar(sung ?? [], (s) => s.start),
  };

  // Chords: one row per beat of the bars.
  const chords: SheetChord[][] = bars.map(() => []);
  if (piano || other) {
    const beats = bars.flatMap((b, i) => Array.from({ length: b.beats }, (_, k) => ({ bar: i, k, time: beatTime(timing.beats, b.firstBeat + k) })));
    const spans = findChords({ edges: [...beats.map((b) => b.time), bars.at(-1)!.end], inBar: beats.map((b) => b.k) }, piano?.notes ?? [], piano?.pedals ?? [], bass?.notes ?? [], undefined, tonal);
    for (const s of spans) {
      const { from, to, root, quality, margin } = s;
      for (let k = from; k < to; k++) {
        if (k === from || beats[k]!.k === 0) chords[beats[k]!.bar]!.push({ at: beats[k]!.k + 1, root, quality, bass: s.bass, sure: margin >= SURE_CHORD });
      }
    }
  }

  const loud = loudness(bars, features);
  const sheetBars = bars.map((b, i): SheetBar => {
    const times = [...placed.vocal[i]!, ...placed.piano[i]!, ...placed.bass[i]!, ...placed.other[i]!].map((n) => n.start).concat(placed.drums[i]!.map((h) => h.time));
    const offs = times.map((t) => beatOf(t));
    const miss = (steps: number): number => offs.reduce((s, o) => s + Math.abs(o - snap(o, steps)), 0);
    const thirds = offs.filter((o) => Math.abs(o - snap(o, 3)) < 0.05 && Math.abs(o - snap(o, 4)) > 0.05).length;
    const steps = thirds >= 2 && miss(3) < miss(4) ? 3 : 4;
    const at = (t: number): number => Math.min(snap(beatOf(t) - b.firstBeat, steps), b.beats - 1 / steps) + 1;
    // Two notes of one voice, or two syllables, that would share a place keep their own times.
    const place = (n: { start: number }, all: ReadonlyArray<{ start: number }>): number =>
      all.filter((o) => at(o.start) === at(n.start)).length > 1 ? Math.round((beatOf(n.start) - b.firstBeat + 1) * 100) / 100 : at(n.start);
    const span = (n: TranscribedNote, all: readonly TranscribedNote[]): SheetNote => {
      const from = place(n, all);
      return { at: from, length: Math.max(1 / steps, snap(beatOf(n.end) - b.firstBeat, steps) + 1 - from), pitch: n.pitch };
    };
    return {
      ...b,
      steps,
      loud: loud[i]!,
      chords: piano || other ? chords[i]! : null,
      vocal: vocal ? placed.vocal[i]!.map((n, _, all) => ({ ...span(n, all), sure: n.confidence >= SURE_PITCH })) : null,
      lyric: sung ? placed.sung[i]!.map((s, _, all) => ({ at: place(s, all), text: s.text, join: joinOf(sung, s), pitched: s.pitched })) : null,
      piano: top ? placed.piano[i]!.map((n, _, all) => ({ ...span(n, all), under: n.under })) : null,
      bass: bass ? placed.bass[i]!.map((n, _, all) => span(n, all)) : null,
      drums: drums ? placed.drums[i]!.map((h) => ({ at: at(h.time), drum: h.drum })) : null,
      other: other
        ? other.tracks.flatMap((t, track) => {
            const own = placed.other[i]!.filter((n) => n.track === track);
            return own.length > 0 ? [{ instrument: t.name, notes: own.map((n, _, all) => ({ ...span(n, all), under: n.under })) }] : [];
          })
        : null,
    };
  });

  const pitched = [...(piano?.notes ?? []), ...(bass?.notes ?? []), ...tonal, ...(vocal?.notes ?? []).filter((n) => n.confidence >= SURE_PITCH)];
  const keys = pitched.length > 0 ? rankKeys(pitchClassTime(pitched)) : [];
  if (!transcription) warnings.push('No generated/transcription.json, so there are no notes: run "lyricsync transcribe" first.');
  else {
    const missing = DEFAULT_PARTS.filter((p) => !transcription.parts[p]);
    if (missing.length > 0) warnings.push(`Not transcribed: ${missing.join(', ')}.${missing.includes('piano') && !other ? ' Chords need the piano.' : ''}`);
  }

  return {
    v: 1,
    title,
    duration: timing.duration,
    bpm: timing.bpm,
    meter: usualMeter(bars),
    keys: keys.slice(0, 3),
    parts: Object.fromEntries(
      Object.entries(transcription?.parts ?? {}).map(([name, p]) => [name, 'hits' in p ? { notes: p.hits.length } : { notes: p.notes.length, ...(name === 'vocal' ? { unsure: vocal!.notes.filter((n) => n.confidence < SURE_PITCH).length } : {}), ...('tracks' in p ? { instruments: p.tracks.map((t, i) => ({ name: t.name, notes: p.notes.filter((n) => n.track === i).length })) } : {}) }]),
    ),
    lyricPaired: vocal?.notes.some((n) => n.text !== undefined) ?? false,
    warnings,
    sections: sections(bars, lyrics, timing.bpm, pitched, keys),
    bars: sheetBars,
  };
}

function joinOf(all: readonly Syllable[], s: Syllable): SheetSyllable['join'] {
  const before = all[all.indexOf(s) - 1];
  return before === undefined ? 'space' : before.line !== s.line ? 'line' : before.word !== s.word ? 'space' : 'word';
}

/** The sections of the lyrics file on the nearest bars; one without a name when there are none. */
function sections(bars: readonly Bar[], lyrics: CalibrationDoc | null, bpm: number, notes: readonly TranscribedNote[], keys: readonly Key[]): SheetSection[] {
  const nearest = (t: number): number => bars.reduce((best, b, i) => (Math.abs(b.start - t) < Math.abs(bars[best]!.start - t) ? i : best), 0);
  const heads: Array<{ name: string; at: number }> = [];
  for (const s of [...(lyrics?.sections ?? [])].sort((a, b) => a.start - b.start)) {
    const at = nearest(s.start);
    // Two sections that start at the same bar share a head.
    if (heads.at(-1)?.at === at) heads.at(-1)!.name += ` / ${s.name}`;
    else heads.push({ name: s.name, at });
  }
  if (heads.length === 0 || heads[0]!.at > 0) heads.unshift({ name: '', at: 0 });
  return heads.map(({ name, at }, i) => {
    const own = bars.slice(at, heads[i + 1]?.at ?? bars.length);
    const [start, end] = [own[0]!.start, own.at(-1)!.end];
    const tempo = (60 * own.reduce((n, b) => n + b.beats, 0)) / (end - start);
    const ranked = own.length >= 4 && keys.length > 0 ? rankKeys(pitchClassTime(notes.filter((n) => n.start >= start && n.start < end))) : [];
    const [best, usual] = [ranked[0], ranked.find((k) => k.tonic === keys[0]!.tonic && k.mode === keys[0]!.mode)];
    const moved = best !== undefined && best.score - usual!.score > OTHER_KEY && !isRelative(best, usual!);
    return { name, from: own[0]!.bar, to: own.at(-1)!.bar, bpm: Math.abs(tempo / bpm - 1) > 0.03 ? Math.round(tempo * 10) / 10 : null, key: moved ? best : null };
  });
}
