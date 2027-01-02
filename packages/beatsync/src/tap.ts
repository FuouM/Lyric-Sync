// packages/beatsync/src/tap.ts
// The beats of a song from taps on it. Taps are numbered (a skipped beat leaves a gap, a double tap is dropped), put on the hits of the
// song (hits.ts) after the tapper's own steady delay is taken off, and give one tempo and the place of every tapped beat.
// Shared by Lyric-Sync's new-song wizard and Probable Audio Editor, so it imports nothing and leaves bars to them. Times are in any
// unit: `second` says how many make a second (1 for seconds, the sample rate for frames).

/** The start of a note or a drum hit, and its strength (1 = the strongest hit within 2 s). */
export interface Hit {
  at: number;
  strength: number;
}

/** A beat, counted from the first tap, and its time. */
export interface BeatPoint {
  beat: number;
  at: number;
}

export interface PlacedTap extends BeatPoint {
  tapped: number;
  /** It is on a hit of the song. */
  snapped: boolean;
}

export interface TapFit {
  /** `beat` is a fraction when one tapped more often than the beat. */
  taps: PlacedTap[];
  /** Time per beat of the one tempo through all taps, and its standard error as a fraction of it. */
  period: number;
  error: number;
  /** A beat and its time in the middle of the taps, where that one tempo is surest. */
  center: BeatPoint;
  /** RMS distance of the beats from the one tempo. */
  spread: number;
  /** Shortest and longest time per beat over 9 taps. */
  shortest: number;
  longest: number;
  /** How far the taps were behind the song (negative: ahead), or null when they could not be matched to hits. */
  late: number | null;
}

export interface TapFitOptions {
  /** Put the taps on these. Without them the taps are believed. */
  hits?: readonly Hit[];
  /** Beats per tap: 2 after tapping every second beat, 0.5 after tapping twice a beat. */
  scale?: number;
  /** Time units in a second. */
  second?: number;
  /** Move every beat by this much. */
  nudge?: number;
}

export const MIN_TAPS = 4;

const upperMedian = (x: readonly number[]) => [...x].sort((a, b) => a - b)[Math.floor(x.length / 2)]!;
const median = (x: readonly number[]) => {
  const s = [...x].sort((a, b) => a - b);
  return (s[(s.length - 1) >> 1]! + s[s.length >> 1]!) / 2;
};
const intervals = (taps: readonly number[]) => taps.slice(1).map((t, i) => t - taps[i]!);

/**
 * The taps with one at `at`. Tapping again over a stretch replaces the taps there: those between `previous` (the tap before this
 * one in the same run) and `at` go, the rest stay.
 */
export function addTap(taps: readonly number[], at: number, previous: number | null = null): number[] {
  const pace = taps.length > 1 ? upperMedian(intervals(taps)) : 0;
  const from = previous !== null && previous < at ? previous : at - pace / 2;
  return [...taps.filter((t) => t <= from || t > at + pace / 2), at].sort((a, b) => a - b);
}

/** The least-squares line through beats: time = at + period * beat. */
export function beatLine(points: readonly BeatPoint[]) {
  const n = points.length;
  const beat = points.reduce((a, p) => a + p.beat, 0) / n;
  const time = points.reduce((a, p) => a + p.at, 0) / n;
  let bt = 0;
  let bb = 0;
  for (const p of points) {
    bt += (p.beat - beat) * (p.at - time);
    bb += (p.beat - beat) ** 2;
  }
  const period = bb ? bt / bb : 0;
  return { period, at: time - period * beat, bb, center: { beat, at: time } };
}

/** The `count` points around a beat; points are in order. */
function around<T extends BeatPoint>(points: readonly T[], beat: number, count = 5): T[] {
  let from = 0;
  while (from + count < points.length && Math.abs(points[from + count]!.beat - beat) < Math.abs(points[from]!.beat - beat)) from++;
  return points.slice(from, from + count);
}

/** Where the beats around a beat put it. Medians, so one wild tap has no say. */
export function pulseAt(points: readonly BeatPoint[], beat: number): number {
  const near = around(points, beat);
  const period = median(near.flatMap((a, i) => near.slice(i + 1).map((b) => (b.at - a.at) / (b.beat - a.beat))));
  return median(near.map((p) => p.at + period * (beat - p.beat)));
}

/** Numbers the taps. Of two taps on one beat the one nearer to the pulse stays, so a stray tap does not push the later beats along. */
export function numberTaps(taps: readonly number[]): BeatPoint[] {
  const usual = upperMedian(intervals(taps));
  const beats: BeatPoint[] = [];
  for (const at of taps) {
    const last = beats.at(-1);
    if (!last) {
      beats.push({ beat: 0, at });
      continue;
    }
    // The last tap may be the stray one, so the beats before it lead.
    const before = beats.slice(-6, -1);
    const lead = before.length > 0 ? before : [last];
    const pulse = before.length < 4 ? { period: usual, at: upperMedian(lead.map((b) => b.at - usual * b.beat)) } : beatLine(before);
    const beat = Math.round((at - pulse.at) / pulse.period);
    const off = (t: number) => Math.abs(t - (pulse.at + pulse.period * last.beat));
    if (beat > last.beat) beats.push({ beat, at });
    else if (off(at) < off(last.at)) last.at = at;
  }
  return beats;
}

/** The hit a beat most likely belongs to within `reach` (strong and near), and how likely. */
function nearestHit(hits: readonly Hit[], at: number, reach: number): { hit: Hit | null; score: number } {
  let lo = 0;
  let hi = hits.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (hits[mid]!.at < at - reach) lo = mid + 1;
    else hi = mid;
  }
  let hit: Hit | null = null;
  let score = 0;
  for (; lo < hits.length && hits[lo]!.at <= at + reach; lo++) {
    const h = hits[lo]!;
    const v = Math.sqrt(h.strength) * Math.exp(-0.5 * ((h.at - at) / (reach * 0.45)) ** 2);
    if (v > score) {
      score = v;
      hit = h;
    }
  }
  return { hit, score };
}

/**
 * Puts the beats on the hits of the song, or null when too few match. People tap early or late by a steady amount, so that comes off
 * first. A beat without a hit, or with one that breaks the pulse, follows its neighbours.
 */
function snap(beats: readonly BeatPoint[], hits: readonly Hit[], second: number) {
  const pace = beatLine(beats).period;
  const smooth = beats.map((b) => pulseAt(beats, b.beat));
  const reach = Math.min(0.055 * second, pace * 0.16);
  const limit = Math.min(0.16 * second, pace * 0.3);
  let late = 0;
  let best = 0;
  for (let shift = -limit; shift <= limit; shift += 0.004 * second) {
    let sum = 0;
    for (const at of smooth) sum += nearestHit(hits, at - shift, reach).score;
    sum *= 1 - 0.25 * (shift / limit) ** 2; // without clear evidence, believe the taps
    if (sum > best) {
      best = sum;
      late = shift;
    }
  }
  const matched = smooth.flatMap((at) => {
    const { hit } = nearestHit(hits, at - late, reach);
    return hit ? [hit.at - at] : [];
  });
  if (matched.length < Math.max(MIN_TAPS, beats.length * 0.4)) return null;
  late = -upperMedian(matched);
  const points = beats.map((b, i) => {
    const { hit } = nearestHit(hits, smooth[i]! - late, reach);
    return { beat: b.beat, at: hit?.at ?? smooth[i]! - late, snapped: hit !== null };
  });
  // A hit that its neighbours contradict belongs to another note.
  const placed = points.map((p) => {
    const others = around(points, p.beat, 7).filter((o) => o !== p);
    if (others.length < 3) return p;
    const { period } = beatLine(others);
    const expected = upperMedian(others.map((o) => o.at - period * (o.beat - p.beat)));
    return Math.abs(p.at - expected) <= Math.min(0.03 * second, pace * 0.09) ? p : { ...p, at: expected, snapped: false };
  });
  return { late, placed };
}

/** The beats and the tempo of the taps, or null with fewer than MIN_TAPS beats. */
export function fitTaps(taps: readonly number[], options: TapFitOptions = {}): TapFit | null {
  const { hits = [], scale = 1, second = 1, nudge = 0 } = options;
  const tapped = taps.length < MIN_TAPS ? [] : numberTaps(taps);
  if (tapped.length < MIN_TAPS) return null;
  const snapped = hits.length > 0 ? snap(tapped, hits, second) : null;
  const beats: PlacedTap[] = tapped.map((b, i) => ({
    beat: b.beat * scale,
    tapped: b.at,
    at: (snapped?.placed[i]!.at ?? b.at) + nudge,
    snapped: snapped?.placed[i]!.snapped ?? false,
  }));

  // One bad tap must not tilt the whole line.
  const rough = beatLine(beats);
  const off = (b: BeatPoint) => Math.abs(b.at - (rough.at + rough.period * b.beat));
  const usual = 5 * upperMedian(beats.map(off)) + 0.001 * second;
  const fair = beats.filter((b) => off(b) <= usual);
  const whole = beatLine(fair);
  const square = fair.reduce((a, b) => a + (b.at - (whole.at + whole.period * b.beat)) ** 2, 0);
  const windows = beats.length < 9 ? [beats] : beats.slice(8).map((_, i) => beats.slice(i, i + 9));
  const local = windows.map((w) => beatLine(w).period);
  return {
    taps: beats,
    period: whole.period,
    error: Math.sqrt(square / Math.max(1, fair.length - 2) / whole.bb) / whole.period,
    center: whole.center,
    spread: Math.sqrt(square / fair.length),
    shortest: Math.min(...local),
    longest: Math.max(...local),
    late: snapped?.late ?? null,
  };
}

/** The tempo as a whole number when the taps cannot tell them apart (`error`: its standard error): most songs with one tempo have one. */
export function steadyBpm(bpm: number, error: number): number {
  const whole = error < 0.3 && Math.abs(bpm - Math.round(bpm)) < Math.max(0.02, 2 * error);
  return whole ? Math.round(bpm) : Math.round(bpm * 1000) / 1000;
}
