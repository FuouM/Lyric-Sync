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
// The forced aligners' own times still count, as opinions that can be outvoted. Constants: set on the tuning half of the benchmark in docs/guided.md.

import { startMissSec } from '../start-window.ts';
import type { BoundaryModelEvidence, NucleusResolver, Posteriorgram, StartWindow } from '../types.ts';
import type { ConsensusLine } from './consensus.ts';

export const GLOBAL_ALIGN = {
  /** Weight of the boundary model's score (embedding . query / sqrt(dim) + logit) at the start of each vowel. */
  boundaryWeight: 1.5,
  /** Weight of the log posterior of a state's phone, per frame. */
  phoneWeight: 0.25,
  /** Phone posteriors are never below this: sung vowels, held ones above all, are often heard as their neighbours. On singing the top phone
   *  often has no more than about this much, so what lies below it says little. */
  phoneFloor: 0.05,
  /** A gap frame is worth at least this probability, so singing that is not in the lyrics can be skipped. */
  gapFloor: 0.01,
  /** Cost of a gap inside a line (breath, rest); gaps between lines are free. */
  gapPenalty: 2,
  /** and per second of such a gap: a line is sung in one go, so a word far from the rest of its line is misplaced. */
  gapPerSec: 3,
  /** A forced aligner's time for a boundary: score lost at alignerCapSec or further from it (per aligner), growing linearly up to there. */
  alignerWeight: 3,
  alignerCapSec: 0.5,
  /** Shortest vowel, in 20 ms steps. */
  minVowelSteps: 3,
  /** Score lost per second that a line starts outside its rough window (a section time the user marked). */
  windowPerSec: 5,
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
  /** The first vowel state of every syllable, per line: the syllable starts where it is entered. */
  vowels: number[][];
  /** Syllable index (flat over the song) per state; -1 for gaps. */
  owner: number[];
  /** States the path may start / end in. */
  starts: number[];
  ends: number[];
}

function buildGraph(lines: ConsensusLine[], nucleusFor: NucleusResolver, D: GlobalAlignDesign): StateGraph {
  const g: StateGraph = { phone: [], noStay: [], inLine: [], cost: [], boundary: [], preds: [], vowels: [], owner: [], starts: [], ends: [] };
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
    const vowels: number[] = [];
    let j = 0;
    line.words.forEach((w, wi) => {
      const n = w.syl && w.syl.length > 0 ? w.syl.length : 1;
      const gap = add(GAP, exits, -1, wi === 0 ? {} : { cost: D.gapPenalty, inLine: true });
      if (g.starts.length === 0) g.starts.push(gap);
      let from = [gap, ...exits];
      for (let si = 0; si < n; si++, j++, flat++) {
        const ph = nucleusFor(w.w ?? '', si, w.sylText?.[si] ?? w.w ?? '', n);
        if (ph.first >= 0 && ph.first !== ph.nucleus) from = [add(ph.first, from, flat), ...from];
        let vowel = -1;
        for (let k = 0; k < Math.max(1, D.minVowelSteps); k++) {
          const v = add(ph.nucleus >= 0 ? ph.nucleus : UNKNOWN, k === 0 ? from : [g.phone.length - 1], flat, { noStay: k + 1 < D.minVowelSteps, ...(k === 0 ? { boundary: [li, j] as [number, number] } : {}) });
          if (k === 0) vowel = v;
        }
        vowels.push(vowel);
        exits = [g.phone.length - 1];
        if (ph.last >= 0 && ph.last !== ph.nucleus) exits = [add(ph.last, exits, flat), ...exits];
        from = exits;
      }
    });
    g.vowels.push(vowels);
  });
  const tail = add(GAP, exits, -1);
  g.ends = [tail, ...exits];
  return g;
}

/** The boundary model's score of one boundary at every step (the best of the step's frames). Cached per song: it does not depend on the pins, and
 *  the editor solves the same song again after every pin. */
const scoreCache = new WeakMap<BoundaryModelEvidence, Map<string, Float32Array>>();
function boundaryScores(boundary: BoundaryModelEvidence, line: number, j: number, steps: number): Float32Array {
  let cache = scoreCache.get(boundary);
  if (cache === undefined) scoreCache.set(boundary, (cache = new Map()));
  const key = `${line}:${j}`;
  const known = cache.get(key);
  if (known !== undefined && known.length === steps) return known;
  const { dim, frames, queries } = boundary;
  const stride = dim + 1;
  const scale = 1 / Math.sqrt(dim);
  const q = Float64Array.from(queries[line]![j]!, (x) => x * scale);
  const row = new Float32Array(steps);
  for (let t = 0; t < steps; t++) {
    let best = -Infinity;
    for (let f = t * FRAMES_PER_STEP; f < (t + 1) * FRAMES_PER_STEP; f++) {
      const at = f * stride;
      // Four running sums instead of one: this product is most of the solve time, and independent sums run in parallel.
      let s = frames[at + dim]!;
      let s1 = 0;
      let s2 = 0;
      let s3 = 0;
      let k = 0;
      for (; k + 3 < dim; k += 4) {
        s += frames[at + k]! * q[k]!;
        s1 += frames[at + k + 1]! * q[k + 1]!;
        s2 += frames[at + k + 2]! * q[k + 2]!;
        s3 += frames[at + k + 3]! * q[k + 3]!;
      }
      for (; k < dim; k++) s += frames[at + k]! * q[k]!;
      s += s1 + s2 + s3;
      if (s > best) best = s;
    }
    row[t] = best;
  }
  cache.set(key, row);
  return row;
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
  design: Partial<GlobalAlignDesign> = {},
  windows: Array<StartWindow | undefined> = []
): number[][] | null {
  const D: GlobalAlignDesign = { ...GLOBAL_ALIGN, ...design };
  const { queries } = boundary;
  const stepSec = FRAMES_PER_STEP / boundary.fps;
  const total = Math.min(Math.floor(boundary.frames.length / (boundary.dim + 1)), posteriors.frames);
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

  const entry = g.boundary.map((b) => {
    if (b === null) return null;
    const row = boundaryScores(boundary, b[0], b[1], T).map((x) => x * D.boundaryWeight);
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
    const window = b[1] === 0 ? windows[b[0]] : undefined;
    if (window) for (let t = 0; t < T; t++) row[t]! -= D.windowPerSec * startMissSec(window, t * stepSec);
    return row;
  });

  // The graph and the scores as flat arrays, laid out in the order the loop below reads them.
  const predStart = new Int32Array(S + 1);
  for (let s = 0; s < S; s++) predStart[s + 1] = predStart[s]! + g.preds[s]!.length;
  const predFlat = Int32Array.from(g.preds.flat());
  const noStay = Uint8Array.from(g.noStay, Number);
  const cost = Float64Array.from(g.cost);
  const rows = [...new Set(emissions)];
  const rowIndex = new Map(rows.map((r, i) => [r, i]));
  const emissionIndex = Int32Array.from(emissions, (r) => rowIndex.get(r)!);
  const emissionAt = new Float64Array(rows.length);

  let prev = new Float64Array(S).fill(-Infinity);
  let cur = new Float64Array(S);
  // 0 = stayed, k + 1 = came from the state's k-th predecessor.
  const back = new Uint8Array(S * T);
  for (const s of g.starts) prev[s] = emissions[s]![0]!;
  for (let t = 1; t < T; t++) {
    const row = t * S;
    for (let i = 0; i < rows.length; i++) emissionAt[i] = rows[i]![t]!;
    for (let s = 0; s < S; s++) {
      let best = noStay[s] === 1 ? -Infinity : prev[s]!;
      let from = 0;
      const start = predStart[s]!;
      const end = predStart[s + 1]!;
      let entering = -Infinity;
      let which = 0;
      for (let k = start; k < end; k++) {
        const v = prev[predFlat[k]!]!;
        if (v > entering) {
          entering = v;
          which = k - start + 1;
        }
      }
      if (which > 0) {
        const score = entry[s];
        const v = entering + (score === null ? 0 : score![t]!) - cost[s]!;
        if (v > best) {
          best = v;
          from = which;
        }
      }
      cur[s] = best + emissionAt[emissionIndex[s]!]!;
      back[row + s] = from;
    }
    [prev, cur] = [cur, prev];
  }
  let s = g.ends[0]!;
  for (const e of g.ends) if (prev[e]! > prev[s]!) s = e;
  if (prev[s] === -Infinity) return null;

  const entered = new Float64Array(S);
  const left = new Float64Array(S);
  left[s] = T;
  for (let t = T - 1; t > 0; t--) {
    const from = back[t * S + s]!;
    if (from === 0) continue;
    entered[s] = t;
    s = g.preds[s]![from - 1]!;
    left[s] = t;
  }
  return g.vowels.map((vowels) => {
    const times = vowels.map((v) => entered[v]! * stepSec);
    // The line ends where the last state of its last syllable is left.
    const last = vowels[vowels.length - 1]!;
    let end = 0;
    for (let k = last; k < S && g.owner[k] === g.owner[last]; k++) end = Math.max(end, left[k]!);
    times.push(end * stepSec);
    return times;
  });
}
