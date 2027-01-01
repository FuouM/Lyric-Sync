// src/transcribe/chords.ts
// The chords of a song from its audio with lv-chordia (https://github.com/openmirlab/lv-chordia, MIT): five networks say how likely each
// triad, bass and extension is in every 23 ms, and the chords are the chain that fits best, with a cost for every change. A port of its
// chord search; cqt.ts has its spectrogram, and scripts/transcribe/export_lv_chordia.py exports the networks.
import * as ort from 'onnxruntime-node';
import { modelFile } from '../paths.ts';
import { chordSpectrogram, CQT_BANDS, CQT_HOP, CQT_SAMPLE_RATE } from './cqt.ts';
import type { HeardChord } from './types.ts';

export const CHORDS_SAMPLE_RATE = CQT_SAMPLE_RATE;
/** Log-probability that a change of chord costs. */
const CHANGE_COST = 30;

/** The outputs of the network, each [frame][class]. The rows of `triad`: no chord, then 12 roots of each triad. Of `bass`: none, then 12 notes. */
const HEADS = { triad: 73, bass: 13, seventh: 4, ninth: 4, eleventh: 3, thirteenth: 3 } as const;
export type ChordHead = keyof typeof HEADS;
export type ChordProbabilities = Record<ChordHead, Float32Array>;

/** The triads in the order of the network. */
const TRIADS = ['maj', 'min', 'sus4', 'sus2', 'dim', 'aug'] as const;
/**
 * The chords it looks for: name, triad, classes of the 7th (1 = maj7, 2 = 7, 3 = dim7), 9th, 11th and 13th, and semitones from the root to
 * the bass. The package's own list ("submission"), in its order.
 */
const TYPES: ReadonlyArray<readonly [quality: string, triad: (typeof TRIADS)[number], seventh: number, ninth: number, eleventh: number, thirteenth: number, bass: number]> = [
  ['m', 'min', 0, 0, 0, 0, 10],
  ['m', 'min', 0, 0, 0, 0, 2],
  ['', 'maj', 0, 0, 0, 0, 10],
  ['', 'maj', 0, 0, 0, 0, 2],
  ['7sus4', 'sus4', 2, 0, 0, 0, 0],
  ['sus2', 'sus2', 0, 0, 0, 0, 0],
  ['sus4', 'sus4', 0, 0, 0, 0, 0],
  ['13', 'maj', 2, 1, 1, 1, 0],
  ['11', 'maj', 2, 1, 1, 0, 0],
  ['m9', 'min', 2, 1, 0, 0, 0],
  ['9', 'maj', 2, 1, 0, 0, 0],
  ['maj9', 'maj', 1, 1, 0, 0, 0],
  ['dim7', 'dim', 3, 0, 0, 0, 0],
  ['m7b5', 'dim', 2, 0, 0, 0, 0],
  ['m7', 'min', 2, 0, 0, 0, 0],
  ['7', 'maj', 2, 0, 0, 0, 0],
  ['maj7', 'maj', 1, 0, 0, 0, 0],
  ['m', 'min', 0, 0, 0, 0, 7],
  ['m', 'min', 0, 0, 0, 0, 3],
  ['', 'maj', 0, 0, 0, 0, 7],
  ['', 'maj', 0, 0, 0, 0, 4],
  ['dim', 'dim', 0, 0, 0, 0, 0],
  ['aug', 'aug', 0, 0, 0, 0, 0],
  ['m', 'min', 0, 0, 0, 0, 0],
  ['', 'maj', 0, 0, 0, 0, 0],
];
/** Semitones above the root of each quality. */
const TONES: ReadonlyMap<string, readonly number[]> = new Map(
  TYPES.map(([quality, triad, seventh, ninth, eleventh, thirteenth]) => {
    const three = { maj: [0, 4, 7], min: [0, 3, 7], sus4: [0, 5, 7], sus2: [0, 2, 7], dim: [0, 3, 6], aug: [0, 4, 8] }[triad];
    return [quality, [...three, ...(seventh ? [12 - seventh] : []), ...(ninth ? [14] : []), ...(eleventh ? [17] : []), ...(thirteenth ? [21] : [])]];
  }),
);

/** The keys of a chord on a keyboard, to hear it: its tones from C3 up, and its bass from C2 up. */
export function chordKeys(c: Pick<HeardChord, 'root' | 'quality' | 'bass'>): number[] {
  return [36 + (c.bass ?? c.root), ...(TONES.get(c.quality) ?? [0]).map((t) => 48 + c.root + t)];
}

/** A chord to look for. `classes` are its columns in the outputs, in the order of HEADS; "no chord" has only the first two. */
interface State {
  chord: Pick<HeardChord, 'root' | 'quality' | 'bass'> | null;
  classes: readonly number[];
}
const STATES: readonly State[] = [
  { chord: null, classes: [0, 0] },
  ...TYPES.flatMap(([quality, triad, seventh, ninth, eleventh, thirteenth, bass]) =>
    Array.from({ length: 12 }, (_, root): State => {
      const low = (root + bass) % 12;
      return { chord: { root, quality, bass: bass === 0 ? null : low }, classes: [1 + 12 * TRIADS.indexOf(triad) + root, 1 + low, seventh, ninth, eleventh, thirteenth] };
    }),
  ),
];

/** The chords that fit the probabilities best. Stretches without a chord are left out. */
export function decodeChords(p: ChordProbabilities): HeardChord[] {
  const heads = Object.entries(HEADS).map(([name, width]) => ({ width, log: p[name as ChordHead].map(Math.log) }));
  const frames = p.triad.length / HEADS.triad;
  if (frames === 0) return [];
  const score = (t: number, s: State): number => s.classes.reduce((sum, c, h) => sum + heads[h]!.log[t * heads[h]!.width + c]!, 0);

  // The song starts without a chord.
  let best = STATES.map((s, i) => (i === 0 ? score(0, s) : -Infinity));
  let top = 0;
  /** The state before each one: itself, or the best of the frame before (`tops`) where `changed` is set. */
  const changed = new Uint8Array(frames * STATES.length);
  const tops = new Uint16Array(frames);
  for (let t = 1; t < frames; t++) {
    const change = best[top]! - CHANGE_COST;
    tops[t] = top;
    best = best.map((v, i) => {
      if (v <= change) changed[t * STATES.length + i] = 1;
      return Math.max(v, change) + score(t, STATES[i]!);
    });
    top = best.indexOf(Math.max(...best));
  }
  const path = new Uint16Array(frames);
  for (let t = frames - 1, at = top; t >= 0; t--) {
    path[t] = at;
    if (changed[t * STATES.length + at]) at = tops[t]!;
  }

  const seconds = (frame: number): number => (frame * CQT_HOP) / CHORDS_SAMPLE_RATE;
  const out: HeardChord[] = [];
  for (let from = 0; from < frames; ) {
    let to = from + 1;
    while (to < frames && path[to] === path[from]) to++;
    const { chord, classes } = STATES[path[from]!]!;
    if (chord) {
      let sure = 0;
      for (let t = from; t < to; t++) sure += p.triad[t * HEADS.triad + classes[0]!]!;
      out.push({ start: seconds(from), end: seconds(to), ...chord, confidence: Math.min(1, sure / (to - from)) });
    }
    from = to;
  }
  return out;
}

/** The chords of a mono song at 22050 Hz. It runs on the CPU, where the networks take a few seconds for a song. */
export async function hearChords(x: Float32Array): Promise<HeardChord[]> {
  const session = await ort.InferenceSession.create(modelFile('lv-chordia', 'chords.onnx'), { executionProviders: ['cpu'], graphOptimizationLevel: 'all' });
  try {
    const spectrogram = chordSpectrogram(x);
    const out = await session.run({ spectrogram: new ort.Tensor('float32', spectrogram, [1, spectrogram.length / CQT_BANDS, CQT_BANDS]) });
    return decodeChords(Object.fromEntries(Object.keys(HEADS).map((name) => [name, out[name]!.data as Float32Array])) as ChordProbabilities);
  } finally {
    await session.release();
  }
}
