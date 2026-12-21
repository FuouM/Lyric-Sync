// src/engine/neural_align.ts
// Coarse-to-fine neural frame-level monotonic DP aligner powered by the trained
// syllable-boundary model (100 fps frame embeddings + per-boundary queries),
// HuBERT nucleus posteriors, and RMVPE voicing.
//
// Used to:
//  1) Rescue collapsed or badly drifted lines in free mode (searching freely within
//     neighboring line bounds).
//  2) Improve anchored lines when the HuBERT prior collapsed or disagreed strongly
//     with the neural boundary model.

import type { BoundaryModelEvidence, NucleusResolver, Posteriorgram } from '../types.ts';
import type { ConsensusLine } from './consensus.ts';
import { lowerBound } from './boundary_dp.ts';
import type { LinePins } from './pins.ts';

export interface NeuralAlignOptions {
  /** Lock boundary 0 to tStart (default true). */
  pinStart?: boolean;
  /** Lock boundary m to tEnd (default true). */
  pinEnd?: boolean;
  /** Optional interior pins indexed 0..m. */
  pins?: Array<number | undefined>;
  /** Weight of the boundary model's log-softmax score per boundary (default 1.0). */
  boundaryWeight?: number;
  /** Weight of mean nucleus posterior per syllable (default 4.0). */
  nucleusWeight?: number;
  /** Weight of mild log-duration regularity per syllable (default 1.2). */
  durationWeight?: number;
  /** Weight of unvoiced fraction penalty per syllable (default 1.0). */
  unvoicedWeight?: number;
  /** Hard minimum syllable duration in seconds (default 0.04). */
  minSylSec?: number;
}

export interface NeuralAlignEvidence {
  posteriors?: Posteriorgram;
  nucleusFor?: NucleusResolver;
  f0Hz?: number[];
  rmvpeNotes?: Array<{ start: number; end: number }>;
  harmoNotes?: Array<{ start: number; end: number }>;
}

/** Extracts boundary times [t_0, ..., t_m] of a line. */
function getBoundaryTimes(line: ConsensusLine): number[] {
  const t: number[] = [];
  for (const w of line.words) {
    for (const s of w.syl ?? [[w.start, w.end]]) t.push(s[0]);
  }
  const last = line.words[line.words.length - 1];
  if (last) {
    t.push(last.syl && last.syl.length > 0 ? last.syl[last.syl.length - 1]![1] : last.end);
  }
  return t;
}

/** Writes boundary times [t_0, ..., t_m] into a cloned line. */
function writeBoundaryTimes(line: ConsensusLine, times: number[]): ConsensusLine {
  const out = structuredClone(line);
  let idx = 0;
  for (const w of out.words) {
    const syl = w.syl && w.syl.length > 0 ? w.syl : [[w.start, w.end] as [number, number]];
    for (let si = 0; si < syl.length; si++, idx++) {
      syl[si] = [times[idx]!, times[idx + 1]!];
    }
    w.syl = syl;
    w.start = syl[0]![0];
    w.end = syl[syl.length - 1]![1];
  }
  if (times.length >= 2) {
    out.start = times[0]!;
    out.end = times[times.length - 1]!;
  }
  return out;
}

/** Scores a line alignment with the boundary model, nucleus posteriors, voicing, and duration sanity. */
export function scoreLineAlignment(
  line: ConsensusLine,
  lineIdx: number,
  boundary: BoundaryModelEvidence | undefined,
  ev: NeuralAlignEvidence,
  noteStarts: number[],
  halfWinSec = 0.05
): number {
  const times = getBoundaryTimes(line);
  const m = times.length - 1;
  if (m <= 0) return -1e9;

  let guideScore = 0;
  if (boundary && boundary.frames.length > 0 && boundary.dim > 0) {
    const qLine = boundary.queries[lineIdx];
    const { fps, dim, frames } = boundary;
    const stride = dim + 1;
    const total = Math.floor(frames.length / stride);
    if (qLine && qLine.length === times.length && total > 0) {
      const scale = 1 / Math.sqrt(dim);
      let sum = 0;
      let count = 0;
      for (let j = 0; j < times.length; j++) {
        const q = qLine[j]!;
        const f0 = Math.max(0, Math.floor((times[j]! - halfWinSec) * fps));
        const f1 = Math.min(total - 1, Math.ceil((times[j]! + halfWinSec) * fps));
        let best = -Infinity;
        for (let f = f0; f <= f1; f++) {
          let s = frames[f * stride + dim]!;
          for (let k = 0; k < dim; k++) s += frames[f * stride + k]! * q[k]! * scale;
          if (s > best) best = s;
        }
        if (Number.isFinite(best)) {
          sum += best;
          count++;
        }
      }
      if (count > 0) guideScore = sum / count;
    }
  }

  const durs: number[] = [];
  for (const w of line.words) {
    for (const s of w.syl ?? [[w.start, w.end]]) durs.push(s[1] - s[0]);
  }
  durs.sort((a, b) => a - b);
  const medDur = Math.max(0.08, durs[durs.length >> 1] ?? 0.2);
  const giantThresh = Math.max(2.0, 4 * medDur);

  let insideNotes = 0;
  let squashed = 0;
  let dupBounds = 0;
  let giantNonFinal = 0;
  let unvoicedSyls = 0;
  let nucleusSum = 0;
  let j = 0;
  const { posteriors, nucleusFor, f0Hz } = ev;

  for (const w of line.words) {
    const syls = w.syl ?? [[w.start, w.end]];
    for (let si = 0; si < syls.length; si++, j++) {
      const [a, b] = syls[si]!;
      const dur = b - a;
      if (dur < 0.04) squashed++;
      if (j > 0 && Math.abs(times[j]! - times[j - 1]!) < 0.03) dupBounds++;
      if (j < m - 1) {
        const lo = a + 0.03;
        const hi = b - 0.03;
        if (hi > lo) insideNotes += lowerBound(noteStarts, hi) - lowerBound(noteStarts, lo);
        if (dur > giantThresh) giantNonFinal++;
      }
      if (f0Hz && f0Hz.length > 0 && dur >= 0.05) {
        const fa = Math.max(0, Math.round(a * 100));
        const fb = Math.min(f0Hz.length, Math.round(b * 100));
        if (fb > fa) {
          let voiced = 0;
          for (let f = fa; f < fb; f++) if (f0Hz[f]! > 40) voiced++;
          if (voiced === 0) unvoicedSyls++;
        }
      }
      if (posteriors && nucleusFor && w.w) {
        const { nucleus } = nucleusFor(w.w, si, w.sylText?.[si] ?? w.w, syls.length);
        if (nucleus >= 0 && nucleus < posteriors.vocabSize) {
          const fa = Math.max(0, Math.round(a * 100));
          const fb = Math.min(posteriors.frames, Math.round(b * 100));
          if (fb > fa) {
            let p = 0;
            for (let f = fa; f < fb; f++) p += posteriors.data[f * posteriors.vocabSize + nucleus]! / 255;
            nucleusSum += p / (fb - fa);
          }
        }
      }
    }
  }

  return (
    guideScore -
    0.5 * (insideNotes / m) -
    1.5 * (squashed / m) -
    2.0 * (dupBounds / m) -
    2.5 * (giantNonFinal / m) -
    1.0 * (unvoicedSyls / m) +
    2.0 * (nucleusSum / m)
  );
}

/**
 * Coarse-to-fine monotonic Viterbi DP aligning a line's m+1 boundaries inside [tStart, tEnd].
 * Returns a new ConsensusLine with updated word/syllable times, or null if the span is too short
 * or the boundary model lacks queries for this line.
 */
export function neuralAlignSpan(
  boundary: BoundaryModelEvidence,
  ev: NeuralAlignEvidence,
  line: ConsensusLine,
  lineIdx: number,
  tStart: number,
  tEnd: number,
  options: NeuralAlignOptions = {}
): ConsensusLine | null {
  const qLine = boundary.queries[lineIdx];
  if (!qLine || boundary.frames.length === 0 || boundary.dim <= 0) return null;
  const m = qLine.length - 1;
  if (m <= 0) return null;

  const pinStart = options.pinStart ?? true;
  const pinEnd = options.pinEnd ?? true;
  const pins = options.pins;
  const bW = options.boundaryWeight ?? 1.0;
  const nW = options.nucleusWeight ?? 4.0;
  const dW = options.durationWeight ?? 1.2;
  const uW = options.unvoicedWeight ?? 1.0;
  const minSylSec = options.minSylSec ?? 0.04;

  const { fps, dim, frames } = boundary;
  const stride = dim + 1;
  const totalFrames = Math.floor(frames.length / stride);
  if (totalFrames <= m) return null;

  const fStart = Math.max(0, Math.min(totalFrames - 1, Math.round(tStart * fps)));
  const fEnd = Math.max(fStart + 1, Math.min(totalFrames - 1, Math.round(tEnd * fps)));
  const rawF = fEnd - fStart + 1;
  if (rawF <= m * 2) return null;

  // Coarse step: 20 ms for long spans (> 4 s) or many syllables, 10 ms otherwise.
  const step = rawF > 400 || (rawF > 250 && m > 12) ? 2 : 1;
  const F = Math.floor((fEnd - fStart) / step) + 1;
  if (F <= m + 1) return null;

  const scale = 1 / Math.sqrt(dim);
  const minStep = Math.max(1, Math.round((minSylSec * fps) / step));
  if ((m * minStep) >= F) return null;

  // Map pins to coarse grid indices.
  const pinIdx = new Array<number | undefined>(m + 1);
  if (pinStart) pinIdx[0] = 0;
  if (pinEnd) pinIdx[m] = F - 1;
  if (pins) {
    for (let j = 0; j <= m; j++) {
      const p = pins[j];
      if (p !== undefined) {
        const ci = Math.max(0, Math.min(F - 1, Math.round((p * fps - fStart) / step)));
        pinIdx[j] = ci;
      }
    }
  }

  // Compute per-boundary log-softmax scores on the coarse grid.
  const bScores: Float32Array[] = new Array(m + 1);
  for (let j = 0; j <= m; j++) {
    const q = qLine[j]!;
    const row = new Float32Array(F);
    if (pinIdx[j] !== undefined) {
      bScores[j] = row;
      continue;
    }
    let mx = -Infinity;
    for (let i = 0; i < F; i++) {
      const f = fStart + i * step;
      let s = frames[f * stride + dim]!;
      for (let k = 0; k < dim; k++) s += frames[f * stride + k]! * q[k]! * scale;
      row[i] = s;
      if (s > mx) mx = s;
    }
    let z = 0;
    for (let i = 0; i < F; i++) z += Math.exp(row[i]! - mx);
    const lse = mx + Math.log(z);
    for (let i = 0; i < F; i++) row[i] = (row[i]! - lse) * bW;
    bScores[j] = row;
  }

  // Build prefix sums for each syllable's nucleus posterior and voicing on the coarse grid.
  const post = ev.posteriors;
  const nucFor = ev.nucleusFor;
  const nucPrefs: Array<Float32Array | null> = [];
  for (const w of line.words) {
    const syls = w.syl && w.syl.length > 0 ? w.syl : [[w.start, w.end] as [number, number]];
    for (let si = 0; si < syls.length; si++) {
      if (post && nucFor && w.w) {
        const { nucleus } = nucFor(w.w, si, w.sylText?.[si] ?? w.w, syls.length);
        if (nucleus >= 0 && nucleus < post.vocabSize) {
          const pref = new Float32Array(F + 1);
          for (let i = 0; i < F; i++) {
            const gf = Math.min(post.frames - 1, fStart + i * step);
            pref[i + 1] = pref[i]! + post.data[gf * post.vocabSize + nucleus]! / 255;
          }
          nucPrefs.push(pref);
          continue;
        }
      }
      nucPrefs.push(null);
    }
  }
  if (nucPrefs.length !== m) return null;

  let unvPref: Float32Array | null = null;
  if (ev.f0Hz && ev.f0Hz.length > 0 && uW > 0) {
    unvPref = new Float32Array(F + 1);
    for (let i = 0; i < F; i++) {
      const gf = Math.min(ev.f0Hz.length - 1, fStart + i * step);
      unvPref[i + 1] = unvPref[i]! + (ev.f0Hz[gf]! > 40 ? 0 : 1);
    }
  }

  // O(1) prefix sum of pitch-note starts on the coarse grid (penalizes unexplained note attacks inside non-final syllables).
  const noteStarts = [...(ev.rmvpeNotes ?? []), ...(ev.harmoNotes ?? [])].map((n) => n.start).sort((a, b) => a - b);
  let notePref: Int32Array | null = null;
  if (noteStarts.length > 0) {
    notePref = new Int32Array(F + 1);
    let ni = lowerBound(noteStarts, fStart / fps);
    for (let i = 0; i < F; i++) {
      const tHi = (fStart + (i + 1) * step) / fps;
      let count = 0;
      while (ni < noteStarts.length && noteStarts[ni]! < tHi) {
        count++;
        ni++;
      }
      notePref[i + 1] = notePref[i]! + count;
    }
  }
  const marginSteps = Math.max(1, Math.round((0.03 * fps) / step));

  // Expected syllable duration in coarse frames (capped softly for long spans with rests).
  const spanF = pinStart && pinEnd ? F - 1 : Math.min(F - 1, Math.round((m * 0.35 * fps) / step));
  const meanF = Math.max(minStep + 1, spanF / m);
  const maxSylF = pinStart && pinEnd ? F : Math.min(F, Math.max(Math.round((2.5 * fps) / step), Math.round(meanF * 6)));

  // DP: dp[j][i] = best score placing boundary j at coarse index i.
  const dp: Float32Array[] = Array.from({ length: m + 1 }, () => new Float32Array(F).fill(-1e18));
  const bp: Int32Array[] = Array.from({ length: m + 1 }, () => new Int32Array(F).fill(-1));

  if (pinIdx[0] !== undefined) {
    dp[0]![pinIdx[0]!] = 0;
  } else {
    const b0 = bScores[0]!;
    const iMax0 = F - 1 - m * minStep;
    for (let i = 0; i <= iMax0; i++) dp[0]![i] = b0[i]!;
  }

  for (let j = 1; j <= m; j++) {
    const pref = nucPrefs[j - 1] ?? null;
    const bRow = bScores[j]!;
    const dpPrev = dp[j - 1]!;
    const dpCur = dp[j]!;
    const bpCur = bp[j]!;
    const isLast = j === m;
    const fixedI = pinIdx[j];
    const iMin = fixedI !== undefined ? fixedI : j * minStep;
    const iMax = fixedI !== undefined ? fixedI : F - 1 - (m - j) * minStep;

    for (let i = iMin; i <= iMax; i++) {
      const bVal = bRow[i]!;
      const pFixed = pinIdx[j - 1];
      const pMin = pFixed !== undefined ? pFixed : Math.max((j - 1) * minStep, i - maxSylF);
      const pMax = pFixed !== undefined ? pFixed : i - minStep;
      let best = -1e18;
      let bestP = -1;
      for (let p = pMin; p <= pMax; p++) {
        const prev = dpPrev[p]!;
        if (prev < -1e17) continue;
        const dur = i - p;
        if (dur <= 0) continue;
        let segScore = 0;
        if (pref !== null) segScore += nW * ((pref[i]! - pref[p]!) / dur);
        if (unvPref !== null) segScore -= uW * ((unvPref[i]! - unvPref[p]!) / dur);
        if (notePref !== null && !isLast && dur > 2 * marginSteps) {
          const inside = notePref[i - marginSteps]! - notePref[p + marginSteps]!;
          if (inside > 0) segScore -= 0.5 * Math.min(3, inside);
        }
        // Milder duration penalty on final syllable (held line ends & melismas).
        const logRatio = Math.log(dur / meanF);
        const durPen = isLast && dur > meanF ? 0.35 * dW * Math.abs(logRatio) : dW * Math.abs(logRatio);
        const val = prev + bVal + segScore - durPen;
        if (val > best) {
          best = val;
          bestP = p;
        }
      }
      dpCur[i] = best;
      bpCur[i] = bestP;
    }
  }

  let endIdx = pinIdx[m] ?? -1;
  if (endIdx < 0) {
    let best = -1e18;
    const lastRow = dp[m]!;
    for (let i = m * minStep; i < F; i++) {
      if (lastRow[i]! > best) {
        best = lastRow[i]!;
        endIdx = i;
      }
    }
  }
  if (endIdx < 0 || dp[m]![endIdx]! < -1e17) return null;

  const times = new Array<number>(m + 1);
  let cur = endIdx;
  for (let j = m; j >= 0; j--) {
    if (j === 0 && pinStart) times[j] = tStart;
    else if (j === m && pinEnd) times[j] = tEnd;
    else if (pins?.[j] !== undefined) times[j] = pins[j]!;
    else {
      let fineF = fStart + cur * step;
      // Local 10 ms refinement around coarse peak when step > 1.
      if (step > 1) {
        const q = qLine[j]!;
        const rLo = Math.max(fStart, fineF - step);
        const rHi = Math.min(fEnd, fineF + step);
        let bestS = -Infinity;
        let bestF = fineF;
        for (let f = rLo; f <= rHi; f++) {
          let s = frames[f * stride + dim]!;
          for (let k = 0; k < dim; k++) s += frames[f * stride + k]! * q[k]! * scale;
          if (s > bestS) {
            bestS = s;
            bestF = f;
          }
        }
        fineF = bestF;
      }
      times[j] = fineF / fps;
    }
    cur = bp[j]![cur]!;
  }

  // Ensure strict monotonicity after local fine refinement.
  for (let j = 1; j <= m; j++) {
    if (times[j]! <= times[j - 1]!) {
      if (pins?.[j] === undefined && !(j === m && pinEnd)) {
        times[j] = times[j - 1]! + 0.01;
      } else {
        return null;
      }
    }
  }

  return writeBoundaryTimes(line, times);
}

/**
 * Checks whether a line looks collapsed or severely misaligned (giant non-final syllable,
 * multiple squashed syllables, or duplicate boundary times).
 */
export function isLineCollapsed(line: ConsensusLine): boolean {
  const times = getBoundaryTimes(line);
  const m = times.length - 1;
  if (m < 2) return false;
  const durs: number[] = [];
  let squashed = 0;
  let dup = 0;
  for (let j = 0; j < m; j++) {
    const d = times[j + 1]! - times[j]!;
    durs.push(d);
    if (d < 0.04) squashed++;
    if (j > 0 && Math.abs(times[j]! - times[j - 1]!) < 0.03) dup++;
  }
  if (squashed >= Math.max(2, Math.ceil(m * 0.25))) return true;
  if (dup >= 1 && m >= 3) return true;
  durs.sort((a, b) => a - b);
  const med = Math.max(0.08, durs[durs.length >> 1] ?? 0.2);
  for (let j = 0; j < m - 1; j++) {
    if (times[j + 1]! - times[j]! > Math.max(1.8, 4.5 * med)) return true;
  }
  return false;
}

/**
 * Rescues collapsed or badly drifted lines using neuralAlignSpan.
 * - For anchored lines: aligns strictly inside [pins[0], pins[m]] and adopts if score improves clearly.
 * - For free lines: searches freely within neighboring bounds (only when line looks collapsed).
 */
export function rescueLinesWithNeuralAlign(
  lines: ConsensusLine[],
  linePins: LinePins[],
  boundary: BoundaryModelEvidence | undefined,
  ev: NeuralAlignEvidence,
  options: { freeScoreMargin?: number; anchoredScoreMargin?: number } = {}
): { lines: ConsensusLine[]; rescued: number } {
  if (!boundary || boundary.frames.length === 0 || boundary.dim <= 0) {
    return { lines, rescued: 0 };
  }
  const freeMargin = options.freeScoreMargin ?? 1.5;
  const anchoredMargin = options.anchoredScoreMargin ?? 1.0;
  const noteStarts = [...(ev.rmvpeNotes ?? []), ...(ev.harmoNotes ?? [])].map((n) => n.start).sort((a, b) => a - b);
  const totalSec = Math.floor(boundary.frames.length / (boundary.dim + 1)) / boundary.fps;
  const pinByLine = new Map<number, LinePins>(linePins.map((p) => [p.lineIndex, p]));
  const out = structuredClone(lines);
  let rescued = 0;

  for (const lp of linePins) {
    const li = lp.lineIndex;
    const line = out[li]!;
    const m = lp.syllableCount;
    if (m < 2) continue;
    const hasAnyInteriorPin = lp.pins.some((p, j) => p !== undefined && j > 0 && j < m);
    if (hasAnyInteriorPin) continue;

    if (lp.isAnchored) {
      const t0 = lp.pins[0]!;
      const t1 = lp.pins[m]!;
      const collapsed = isLineCollapsed(line);
      const sOld = scoreLineAlignment(line, li, boundary, ev, noteStarts);
      // Fast-path: clean anchored lines whose prior already agrees strongly with the boundary model don't need DP re-alignment.
      if (!collapsed && sOld >= 9.0) continue;
      const cand = neuralAlignSpan(boundary, ev, line, li, t0, t1, {
        pinStart: true,
        pinEnd: true,
        pins: lp.pins,
      });
      if (!cand) continue;
      const sNew = scoreLineAlignment(cand, li, boundary, ev, noteStarts);
      const needed = collapsed ? 0.5 : anchoredMargin;
      if (sNew > sOld + needed) {
        out[li] = cand;
        rescued++;
      }
    } else {
      const collapsed = isLineCollapsed(line);
      const sOld = collapsed ? -Infinity : scoreLineAlignment(line, li, boundary, ev, noteStarts);
      if (!collapsed && sOld >= 2.5) continue;
      const prevEnd = li > 0 ? out[li - 1]!.end : 0;
      const nextStart = li + 1 < out.length ? out[li + 1]!.start : totalSec;
      const prevLp = pinByLine.get(li - 1);
      const nextLp = pinByLine.get(li + 1);
      const prevPinEnd = prevLp ? prevLp.pins[prevLp.syllableCount] : undefined;
      const nextPinStart = nextLp ? nextLp.pins[0] : undefined;
      // Don't re-anchor a line that prepareSolve already clamped tightly against a neighbouring pin.
      if (nextPinStart !== undefined && nextPinStart - line.end < 0.05) continue;
      if (prevPinEnd !== undefined && line.start - prevPinEnd < 0.05) continue;
      let lo = Math.max(0, Math.min(line.start - 0.5, Math.max(prevEnd - 0.1, line.start - 4.0)));
      let hi = Math.min(totalSec, Math.max(line.end + 0.5, Math.min(nextStart + 0.1, line.end + 4.0)));
      if (prevPinEnd !== undefined) lo = Math.max(lo, prevPinEnd);
      if (nextPinStart !== undefined) hi = Math.min(hi, nextPinStart);
      if (hi <= lo + 0.2) continue;
      const cand = neuralAlignSpan(boundary, ev, line, li, lo, hi, {
        pinStart: false,
        pinEnd: false,
      });
      if (!cand) continue;
      const baseScore = Number.isFinite(sOld) ? sOld : scoreLineAlignment(line, li, boundary, ev, noteStarts);
      const sNew = scoreLineAlignment(cand, li, boundary, ev, noteStarts);
      if (sNew > baseScore + freeMargin) {
        out[li] = cand;
        rescued++;
      }
    }
  }

  return { lines: out, rescued };
}
