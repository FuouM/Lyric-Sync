// src/transcribe/types.ts
// The transcription document (generated/transcription.json) and its check. No Node or Bun imports.
import { isNumber, isRecord } from '../guards.ts';

/** A pitched note. Times are seconds of the song, `pitch` is a MIDI key, `velocity` is 0..1. */
export interface TranscribedNote {
  start: number;
  end: number;
  pitch: number;
  velocity: number;
}

/** A sung syllable with its pitch. */
export interface VocalNote extends TranscribedNote {
  /** Index in the lyrics: line (`i` of the line), word in the line, syllable in the word. Absent when the vocal was read without lyrics. */
  line?: number;
  word?: number;
  syllable?: number;
  text?: string;
  /** 0..1: the share of the syllable whose measured pitch is within a semitone of `pitch`. */
  confidence: number;
}

/** A held pedal of the piano. */
export interface PedalSpan {
  pedal: 'sustain' | 'soft';
  start: number;
  end: number;
}

/** What reads the drums: the network ADTOF (non-commercial weights), or the rules on band levels (no model). See drums.ts. */
export type DrumMethod = 'adtof' | 'bands';
export const DRUM_METHODS: readonly DrumMethod[] = ['adtof', 'bands'];

/** `ghost` is a soft snare stroke. `ghost` and `crash` come from the rules only, `tom` and `cymbal` (a crash or a ride) from ADTOF only. */
export type DrumKind = 'kick' | 'snare' | 'ghost' | 'tom' | 'hat' | 'crash' | 'cymbal';
export const DRUM_KINDS: readonly DrumKind[] = ['kick', 'snare', 'ghost', 'tom', 'hat', 'crash', 'cymbal'];

export interface DrumHit {
  time: number;
  drum: DrumKind;
  velocity: number;
}

/** A chord heard in the audio (chords.ts). */
export interface HeardChord {
  start: number;
  end: number;
  /** Pitch class of the root, 0 = C. */
  root: number;
  /** '' = major, 'm', '7', 'maj7', ... */
  quality: string;
  /** Pitch class of the bass note when it is not the root. */
  bass: number | null;
  /** 0..1: how likely the model finds this root with this triad, on average over the chord. */
  confidence: number;
}

export type PartName = 'vocal' | 'piano' | 'bass' | 'drums' | 'chords';
export const PART_NAMES: readonly PartName[] = ['vocal', 'piano', 'bass', 'drums', 'chords'];
/** The parts that `transcribe` reads when none is named. The chords come from the whole mix, and only when asked for. */
export const DEFAULT_PARTS: readonly PartName[] = ['vocal', 'piano', 'bass', 'drums'];

interface PartInfo {
  /** File names (no folders) the part was read from. */
  source: string[];
  /** What read it. */
  method: string;
}

export interface VocalPart extends PartInfo {
  notes: VocalNote[];
}
export interface PianoPart extends PartInfo {
  notes: TranscribedNote[];
  pedals: PedalSpan[];
}
export interface BassPart extends PartInfo {
  notes: TranscribedNote[];
}
export interface DrumsPart extends PartInfo {
  hits: DrumHit[];
}
export interface ChordsPart extends PartInfo {
  chords: HeardChord[];
}

/** generated/transcription.json. A part that was not transcribed is absent. */
export interface Transcription {
  v: 1;
  parts: { vocal?: VocalPart; piano?: PianoPart; bass?: BassPart; drums?: DrumsPart; chords?: ChordsPart };
}

/** Checks transcription.json content and returns it typed. */
export function parseTranscription(raw: unknown): Transcription {
  const where = 'transcription.json';
  if (!isRecord(raw) || raw.v !== 1 || !isRecord(raw.parts)) throw new Error(`${where} must be { v: 1, parts }.`);
  const unit = (v: unknown): boolean => isNumber(v) && v >= 0 && v <= 1;
  const span = (n: unknown): n is Record<string, unknown> => isRecord(n) && isNumber(n.start) && isNumber(n.end) && n.end >= n.start;
  const note = (n: unknown): boolean => span(n) && Number.isInteger(n.pitch) && (n.pitch as number) >= 0 && (n.pitch as number) <= 127 && unit(n.velocity);
  const hit = (h: unknown): boolean => isRecord(h) && isNumber(h.time) && (DRUM_KINDS as readonly unknown[]).includes(h.drum) && unit(h.velocity);
  const pitchClass = (v: unknown): boolean => Number.isInteger(v) && (v as number) >= 0 && (v as number) < 12;
  const chord = (c: unknown): boolean => span(c) && pitchClass(c.root) && typeof c.quality === 'string' && (c.bass === null || pitchClass(c.bass)) && unit(c.confidence);
  for (const [name, part] of Object.entries(raw.parts)) {
    if (!(PART_NAMES as readonly string[]).includes(name)) throw new Error(`${where}: unknown part "${name}".`);
    if (!isRecord(part) || !Array.isArray(part.source) || typeof part.method !== 'string') throw new Error(`${where}: parts.${name} needs source and method.`);
    const [list, item, what] = name === 'drums' ? [part.hits, hit, 'hit'] : name === 'chords' ? [part.chords, chord, 'chord'] : [part.notes, note, 'note'];
    if (!Array.isArray(list) || !list.every(item)) throw new Error(`${where}: parts.${name} has an invalid ${what} list.`);
    if (name === 'vocal' && !list.every((n: Record<string, unknown>) => unit(n.confidence))) throw new Error(`${where}: every vocal note needs a confidence in 0..1.`);
    if (name === 'piano' && !(Array.isArray(part.pedals) && part.pedals.every((p: unknown) => span(p) && (p.pedal === 'sustain' || p.pedal === 'soft')))) throw new Error(`${where}: parts.piano has an invalid pedal list.`);
  }
  // Every field was checked above.
  return raw as unknown as Transcription;
}

/** Times to 0.1 ms and velocities to 3 decimals, for the file. */
export const roundTime = (t: number): number => Math.round(t * 1e4) / 1e4;
export const round3 = (v: number): number => Math.round(v * 1e3) / 1e3;
