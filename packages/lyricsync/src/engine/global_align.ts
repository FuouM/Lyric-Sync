// src/engine/global_align.ts
// Whole-song alignment of the lyrics to the boundary model and the phone posteriors: a third opinion next to the two forced aligners.
//
// The forced aligners decide where every line is, and everything after them only searches about a second around that. When both lose their place
// (a held note, an ad-lib that is not in the lyrics, a repeated phrase) the line is lost. This aligner uses other evidence for the same question:
//   - the boundary model's score of every frame for every boundary (it knows the phone context, the forced aligners' edge detector does not),
//   - the base model's posteriors of each syllable's first phone, vowel and last phone.
//
// It is one left-to-right Viterbi pass over the song at 50 fps (the solver that follows refines the times). A syllable is a chain of states onset? -> vowel -> coda?, and before every word there
// is an optional gap state. Entering a vowel at frame t earns boundaryWeight * (the boundary model's score of that boundary at t). A gap absorbs
// silence, and also singing the lyrics do not contain, at the price of a floor probability per frame.

import type { BoundaryModelEvidence, NucleusResolver, Posteriorgram } from '../types.ts';
import type { ConsensusLine } from './consensus.ts';

export const GLOBAL_ALIGN = {
  /** Weight of the boundary model's score (embedding . query / sqrt(dim) + logit) at the start of each vowel, and at the end of each line. */
  boundaryWeight: 1,
  /** Weight of the log posterior of a state's phone, per frame. */
  phoneWeight: 0.5,
  /** Phone posteriors are never below this: sung vowels are often heard as their neighbours. */
  phoneFloor: 0.02,
  /** A gap frame is worth at least this probability, so singing that is not in the lyrics can be skipped. */
  gapFloor: 0.05,
  /** Cost of a gap inside a line (breath, rest); gaps between lines are free. */
  gapPenalty: 2,
  /** and per second of such a gap: a line is sung in one go, so a word far from the rest of its line is misplaced. */
  gapPerSec: 2,
  /** A forced aligner's time for a boundary: score lost at alignerCapSec or further from it (per aligner), growing linearly up to there. */
  alignerWeight: 3,
  alignerCapSec: 0.5,
  /** Shortest vowel, in 20 ms steps. */
  minVowelSteps: 2,
} as const;

export type GlobalAlignDesign = Record<keyof typeof GLOBAL_ALIGN, number>;

/** Seconds per step of the alignment: two 10 ms evidence frames. */
const FRAMES_PER_STEP = 2;
/** Score lost per step that a pinned boundary is away from its pin: large, but finite, so pins that contradict each other still leave a path. */
const PIN_MISS = 1000;
const GAP = -2;
const UNKNOWN = -1;

/** The left-to-right state graph. State s may stay in itself (unless `noStay`) or be entered from any of `preds[s]`. */
interface StateGraph {
  /** Phone id, GAP, or UNKNOWN (a phone the vocabulary lacks). */
  phone: number[];
  noStay: boolean[];
  /** A gap between two words of one line. */
  inLine: boolean[];
  /** Cost of entering the state. */
  cost: number[];
  /** [line, boundary] whose score the state earns when it is entered. */
  boundary: Array<[number, number] | null>;
  preds: number[][];
  /** First and last state of every syllable, per line; the syllable starts where its first state is entered. */
  syllables: Array<Array<{ first: number; vowel: number }>>;
  /** Syllable index (flat over the song) per state; -1 for gaps. */
  owner: number[];
  /** States the path may start / end in. */
  starts: number[];
  ends: number[];
}

function buildGraph(lines: ConsensusLine[], nucleusFor: NucleusResolver, D: GlobalAlignDesign): StateGraph {
  const g: StateGraph = { phone: [], noStay: [], inLine: [], cost: [], boundary: [], preds: [], syllables: [], owner: [], starts: [], ends: [] };
  const add = (phone: number, preds: number[], owner: number, extra: { noStay?: boolean; inLine?: boolean; cost?: number; boundary?: [number, number] } = {}): number => {
    g.phone.push(phone);
    g.noStay.push(extra.noStay ?? false);
    g.inLine.push(extra.inLine ?? false);
    g.cost.push(extra.cost ?? 0);
    g.boundary.push(extra.boundary ?? null);
    g.preds.push(preds);
    g.owner.push(owner);
    return g.phone.length - 1;
  };
  let exits: number[] = [];
  let flat = 0;
  lines.forEach((line, li) => {
    const syllables: StateGraph['syllables'][number] = [];
    let j = 0;
    line.words.forEach((w, wi) => {
      const n = w.syl && w.syl.length > 0 ? w.syl.length : 1;
      const gap = add(GAP, exits, -1, wi === 0 ? {} : { cost: D.gapPenalty, inLine: true });
      if (g.starts.length === 0) g.starts.push(gap);
      let from = [gap, ...exits];
      for (let si = 0; si < n; si++, j++, flat++) {
        const ph = nucleusFor(w.w ?? '', si, w.sylText?.[si] ?? w.w ?? '', n);
        let first = -1;
        if (ph.first >= 0 && ph.first !== ph.nucleus) {
          first = add(ph.first, from, flat);
          from = [first, ...from];
        }
        let vowel = -1;
        for (let k = 0; k < Math.max(1, D.minVowelSteps); k++) {
          const v = add(ph.nucleus >= 0 ? ph.nucleus : UNKNOWN, k === 0 ? from : [g.phone.length - 1], flat, { noStay: k + 1 < D.minVowelSteps, ...(k === 0 ? { boundary: [li, j] as [number, number] } : {}) });
          if (k === 0) vowel = v;
        }
        syllables.push({ first: first >= 0 ? first : vowel, vowel });
        exits = [g.phone.length - 1];
        if (ph.last >= 0 && ph.last !== ph.nucleus) exits = [add(ph.last, exits, flat), ...exits];
        from = exits;
      }
    });
    g.syllables.push(syllables);
  });
  const tail = add(GAP, exits, -1);
  g.ends = [tail, ...exits];
  return g;
}

/** Boundary times of every line, [t_0 .. t_m], from one pass over the whole song; null when the evidence cannot support it. Syllables start at their
 *  vowel, as the boundary model's training labels do. */
export function globalBoundaryTimes(
  lines: ConsensusLine[],
  boundary: BoundaryModelEvidence,
  posteriors: Posteriorgram,
  nucleusFor: NucleusResolver,
  opinions: Array<Array<number[] | null>> = [],
  pins: Array<Array<number | undefined>> = [],
  design: Partial<GlobalAlignDesign> = {}
): number[][] | null {
  const D: GlobalAlignDesign = { ...GLOBAL_ALIGN, ...design };
  const { dim, frames, queries } = boundary;
  const stepSec = FRAMES_PER_STEP / boundary.fps;
  const stride = dim + 1;
  const total = Math.min(Math.floor(frames.length / stride), posteriors.frames);
  const T = Math.floor(total / FRAMES_PER_STEP);
  if (T === 0 || lines.length === 0) return null;
  if (lines.some((l, li) => queries[li]?.length !== l.words.reduce((n, w) => n + (w.syl && w.syl.length > 0 ? w.syl.length : 1), 0) + 1)) return null;
  const g = buildGraph(lines, nucleusFor, D);
  const S = g.phone.length;
  if (S >= T * 2) return null;

  // Log emission per distinct phone and step, shared by every state of that phone.
  const { vocabSize, data, silenceId } = posteriors;
  const emission = new Map<number, Float32Array>();
  const emissionOf = (phone: number): Float32Array => {
    let row = emission.get(phone);
    if (row) return row;
    row = new Float32Array(T);
    const id = phone === GAP ? silenceId : phone;
    const floor = phone === GAP ? D.gapFloor : D.phoneFloor;
    for (let t = 0; t < T; t++) {
      let e = 0;
      for (let k = 0; k < FRAMES_PER_STEP; k++) {
        const at = (t * FRAMES_PER_STEP + k) * vocabSize;
        // An unknown phone is any singing, but never a better place to wait than a gap: otherwise that one syllable swallows whole verses.
        const p = phone === UNKNOWN ? D.gapFloor * (1 - data[at + silenceId]! / 255) : data[at + id]! / 255;
        e += Math.log(Math.max(p, floor));
      }
      row[t] = D.phoneWeight * e;
    }
    emission.set(phone, row);
    return row;
  };
  const lineGap = emissionOf(GAP).map((e) => e - D.gapPerSec * stepSec);
  const emissions = g.phone.map((p, s) => (p === GAP && g.inLine[s] ? lineGap : emissionOf(p)));

  // Boundary scores, computed lazily per state: the best of the step's frames.
  const scale = 1 / Math.sqrt(dim);
  const entry = g.boundary.map((b) => {
    if (b === null) return null;
    const q = queries[b[0]]![b[1]]!;
    const row = new Float32Array(T);
    for (let t = 0; t < T; t++) {
      let best = -Infinity;
      for (let f = t * FRAMES_PER_STEP; f < (t + 1) * FRAMES_PER_STEP; f++) {
        let s = frames[f * stride + dim]!;
        for (let k = 0; k < dim; k++) s += frames[f * stride + k]! * q[k]! * scale;
        if (s > best) best = s;
      }
      row[t] = D.boundaryWeight * best;
    }
    const pin = pins[b[0]]?.[b[1]];
    if (pin !== undefined) {
      const at = Math.max(1, Math.min(T - 1, Math.round(pin / stepSec)));
      for (let t = 0; t < T; t++) if (t !== at) row[t] = -PIN_MISS * Math.abs(t - at);
      row[at] = 0;
      return row;
    }
    for (const opinion of opinions) {
      const at = opinion[b[0]]?.[b[1]];
      if (at === undefined) continue;
      for (let t = 0; t < T; t++) row[t]! -= D.alignerWeight * Math.min(1, Math.abs(t * stepSec - at) / D.alignerCapSec);
    }
    return row;
  });

  let prev = new Float64Array(S).fill(-Infinity);
  let cur = new Float64Array(S);
  // 0 = stayed, k + 1 = came from preds[s][k].
  const back = new Uint8Array(S * T);
  for (const s of g.starts) prev[s] = emissions[s]![0]!;
  for (let t = 1; t < T; t++) {
    const row = t * S;
    for (let s = 0; s < S; s++) {
      let best = g.noStay[s] ? -Infinity : prev[s]!;
      let from = 0;
      const preds = g.preds[s]!;
      const enter = (entry[s] === null ? 0 : entry[s]![t]!) - g.cost[s]!;
      for (let k = 0; k < preds.length; k++) {
        const v = prev[preds[k]!]! + enter;
        if (v > best) {
          best = v;
          from = k + 1;
        }
      }
      cur[s] = best + emissions[s]![t]!;
      back[row + s] = from;
    }
    [prev, cur] = [cur, prev];
  }
  let s = g.ends[0]!;
  for (const e of g.ends) if (prev[e]! > prev[s]!) s = e;
  if (prev[s] === -Infinity) return null;

  const entered = new Float64Array(S).fill(-1);
  const left = new Float64Array(S).fill(-1);
  left[s] = T;
  for (let t = T - 1; t > 0; t--) {
    const from = back[t * S + s]!;
    if (from === 0) continue;
    entered[s] = t;
    s = g.preds[s]![from - 1]!;
    left[s] = t;
  }
  return g.syllables.map((syls) => {
    const times = syls.map((y) => entered[y.vowel]! * stepSec);
    // The line ends where the last state of its last syllable is left.
    const owner = g.owner[syls[syls.length - 1]!.vowel]!;
    let end = 0;
    for (let k = syls[syls.length - 1]!.vowel; k < S && g.owner[k] === owner; k++) end = Math.max(end, left[k]!);
    times.push(end * stepSec);
    return times;
  });
}
