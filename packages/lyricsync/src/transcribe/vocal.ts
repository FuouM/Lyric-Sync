// src/transcribe/vocal.ts
// The pitch of each sung syllable, from the RMVPE pitch track that `prepare` also uses. The rhythm is the lyrics' own: a syllable is one
// note, from its start to its end. Without lyrics the notes are RMVPE's.
import type { InferenceDevice } from 'beatsync';
import type { CalibrationDoc } from '../calibration-doc.ts';
import { runRmvpe } from '../evidence/pitch.ts';
import { levelBetween, velocities } from './audio.ts';
import type { VocalNote } from './types.ts';

const VOCAL_SAMPLE_RATE = 44100;
/** Frames per second of the RMVPE pitch track. */
const F0_FPS = 100;

/** A stretch of one key, as RMVPE's note segmentation gives it. */
export interface PitchedSpan {
  start: number;
  end: number;
  pitch: number;
}

export interface TimedSyllable {
  line: number;
  word: number;
  syllable: number;
  text: string;
  start: number;
  end: number;
}

/** Every syllable of a calibration (or solved lyrics) document, in order. */
export function syllablesOf(doc: CalibrationDoc): TimedSyllable[] {
  return doc.lines.flatMap((l) => l.words.flatMap((w, word) => w.syl.map(([start, end], syllable) => ({ line: l.i, word, syllable, text: w.sylText[syllable]!, start, end }))));
}

/** The pitch track as MIDI keys (fractional) in a time span; frames without a pitch are left out. */
function pitches(f0Hz: ArrayLike<number>, start: number, end: number): number[] {
  const out: number[] = [];
  for (let i = Math.max(0, Math.ceil(start * F0_FPS)); i < Math.min(f0Hz.length, Math.max(end * F0_FPS, start * F0_FPS + 1)); i++) {
    if (f0Hz[i]! > 0) out.push(69 + 12 * Math.log2(f0Hz[i]! / 440));
  }
  return out;
}

const near = (keys: readonly number[], pitch: number): number => keys.filter((k) => Math.abs(k - pitch) <= 1).length;

/**
 * One note per syllable that has a pitch: the key of the RMVPE note that covers most of the syllable, or without one the median of the
 * pitch track. A syllable without any pitch (whispered, or timed over silence) gives no note.
 */
export function syllableNotes(syllables: readonly TimedSyllable[], notes: readonly PitchedSpan[], f0Hz: ArrayLike<number>): Array<Omit<VocalNote, 'velocity'>> {
  return syllables.flatMap((s) => {
    const cover = new Map<number, number>();
    for (const n of notes) {
      const overlap = Math.min(s.end, n.end) - Math.max(s.start, n.start);
      if (overlap > 0) cover.set(n.pitch, (cover.get(n.pitch) ?? 0) + overlap);
    }
    const keys = pitches(f0Hz, s.start, s.end);
    const best = [...cover].sort((a, b) => b[1] - a[1])[0];
    const pitch = best ? best[0] : keys.length > 0 ? Math.round(keys.sort((a, b) => a - b)[keys.length >> 1]!) : null;
    if (pitch === null) return [];
    const frames = Math.max(1, Math.round((s.end - s.start) * F0_FPS));
    return [{ ...s, pitch, confidence: Math.min(1, near(keys, pitch) / frames) }];
  });
}

/** The notes of a vocal stem (mono, 44.1 kHz): one per syllable of `lyrics`, or RMVPE's own notes without lyrics. */
export async function transcribeVocal(samples: Float32Array, lyrics: CalibrationDoc | null, device: InferenceDevice = 'gpu'): Promise<VocalNote[]> {
  const { f0Hz, rmvpeNotes: raw } = await runRmvpe(samples, VOCAL_SAMPLE_RATE, device);
  const rmvpeNotes = raw.flatMap(({ start, end, pitch }) => (pitch === undefined ? [] : [{ start, end, pitch }]));
  const notes: Array<Omit<VocalNote, 'velocity'>> = lyrics
    ? syllableNotes(syllablesOf(lyrics), rmvpeNotes, f0Hz)
    : rmvpeNotes.map((n) => ({ start: n.start, end: n.end, pitch: n.pitch, confidence: Math.min(1, near(pitches(f0Hz, n.start, n.end), n.pitch) / Math.max(1, Math.round((n.end - n.start) * F0_FPS))) }));
  const loud = velocities(notes.map((n) => levelBetween(samples, VOCAL_SAMPLE_RATE, n.start, n.end)));
  return notes.map((n, i) => ({ ...n, velocity: loud[i]! }));
}
