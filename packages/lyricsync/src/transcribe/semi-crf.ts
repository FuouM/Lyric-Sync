// src/transcribe/semi-crf.ts
// Decoding of the interval scores that both note models (Transkun, tsumugi) give for one audio window: a neural semi-CRF (Yan et al.,
// "Skipping the Frame-Level"), where score[track][begin][end] is how much a note from frame `begin` to frame `end` is worth and a frame
// without a note is worth 0. The best set of notes of a track is found by dynamic programming from the last frame to the first.

/** A note of one track in frames, both ends included. */
export type Interval = [begin: number, end: number];

/**
 * The best intervals of every track. `score` holds tracks * frames * frames values, [track][begin][end]; only end >= begin is read.
 * Intervals of a track do not overlap but may share an end frame. `starts[track]` is the frame where the track is read from: the end of
 * the last finished note of the window before it. `length` (default `frames`) leaves out the padded frames at the end of the window.
 */
export function decodeIntervals(score: Float32Array, tracks: number, frames: number, starts: ArrayLike<number>, length = frames): Interval[][] {
  if (score.length !== tracks * frames * frames) throw new Error(`Interval scores have ${score.length} values, expected ${tracks} x ${frames} x ${frames}.`);
  const best = new Float64Array(length);
  const next = new Int32Array(length);
  const out: Interval[][] = [];
  for (let p = 0; p < tracks; p++) {
    const base = p * frames * frames;
    const single = (b: number): number => Math.max(0, score[base + b * frames + b]!);
    best[length - 1] = single(length - 1);
    for (let b = length - 2; b >= 0; b--) {
      const row = base + b * frames;
      let value = best[b + 1]!; // no note starts here
      let to = -1;
      for (let e = b + 1; e < length; e++) {
        const v = best[e]! + score[row + e]!;
        if (v > value) {
          value = v;
          to = e;
        }
      }
      next[b] = to;
      best[b] = value + single(b);
    }
    const intervals: Interval[] = [];
    let at = Math.min(starts[p] ?? 0, length - 1);
    for (;;) {
      if (score[base + at * frames + at]! > 0) intervals.push([at, at]);
      if (at >= length - 1) break;
      const to = next[at]!;
      if (to >= 0) intervals.push([at, to]);
      at = to >= 0 ? to : at + 1;
    }
    out.push(intervals);
  }
  return out;
}

/** Mean of the continuous Bernoulli distribution with this logit: the models' estimate of where inside a frame a note begins or ends. */
export function continuousBernoulliMean(logit: number): number {
  if (Math.abs(logit) < 1e-3) return 0.5 + logit / 12;
  return 1 / (1 - Math.exp(-logit)) - 1 / logit;
}

/** The features of the begin and end frames of `intervals` as two [note][dim] blocks. `features` is [track][frame][dim]. */
export function endFeatures(features: Float32Array, frames: number, dim: number, intervals: readonly Interval[][]): { begin: Float32Array; end: Float32Array; count: number } {
  const count = intervals.reduce((n, list) => n + list.length, 0);
  const begin = new Float32Array(count * dim);
  const end = new Float32Array(count * dim);
  let row = 0;
  intervals.forEach((list, p) => {
    for (const [b, e] of list) {
      const at = (f: number): Float32Array => features.subarray((p * frames + f) * dim, (p * frames + f + 1) * dim);
      begin.set(at(b), row * dim);
      end.set(at(e), row * dim);
      row++;
    }
  });
  return { begin, end, count };
}
