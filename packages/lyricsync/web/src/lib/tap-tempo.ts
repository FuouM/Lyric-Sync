// packages/lyricsync/web/src/lib/tap-tempo.ts
// Tap tempo for the new-song wizard. Taps are numbered (a skipped beat leaves a gap, a double tap is dropped), put on the hits of the
// song (hits.ts) after the tapper's own steady delay is taken off, and give either one tempo for the whole song or the time of every
// bar for a song that drifts. Times are seconds. The method is the BPM tapper of Probable Audio Editor (packages/core/tap.ts).
import type { Hit } from "./hits.ts";
import { beatsUntil, type BeatPin, type TempoChange } from "./tempo-grid.ts";

export const MIN_TAPS = 4;
/** Beats without a tap that the taps around them still tell the time of. Over a longer gap no bar is made up. */
export const MAX_TAP_GAP = 8;
/** The beats in a gap can be counted when the tempo leaves the count off by less than this. */
const COUNT_ERROR = 0.35;

export interface PlacedTap {
  /** Which beat, counted from the first tap. A fraction when one tapped more often than the beat. */
  beat: number;
  tapped: number;
  /** Where the beat is in the song. */
  at: number;
  /** It is on a hit of the song. */
  snapped: boolean;
}

export interface TapGrid {
  taps: PlacedTap[];
  /** One tempo through all taps. */
  bpm: number;
  /** The same as a whole number when the taps cannot tell them apart: most songs with one tempo have one. */
  steadyBpm: number;
  /** Standard error of `bpm`. */
  error: number;
  /** RMS distance (seconds) of the beats from the one tempo. */
  spread: number;
  /** Time of beat 0 on the one tempo. */
  origin: number;
  /** Slowest and fastest tempo over 9 taps. */
  low: number;
  high: number;
  /** Seconds the taps were behind the song (negative: ahead), or null when they could not be matched to hits. */
  late: number | null;
}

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
export function addTap(taps: readonly number[], at: number, previous: number | null): number[] {
  const pace = taps.length > 1 ? upperMedian(intervals(taps)) : 0;
  const from = previous !== null && previous < at ? previous : at - pace / 2;
  return [...taps.filter((t) => t <= from || t > at + pace / 2), at].sort((a, b) => a - b);
}

interface Point {
  beat: number;
  at: number;
}

/** The least-squares line through beats: time = at + slope * beat. */
function line(points: readonly Point[]) {
  const n = points.length;
  const mb = points.reduce((a, p) => a + p.beat, 0) / n;
  const mt = points.reduce((a, p) => a + p.at, 0) / n;
  let bt = 0;
  let bb = 0;
  for (const p of points) {
    bt += (p.beat - mb) * (p.at - mt);
    bb += (p.beat - mb) ** 2;
  }
  const slope = bb ? bt / bb : 0;
  return { slope, at: mt - slope * mb, bb, mb, mt };
}

/** The `count` points around a beat; points are in order. */
function around<T extends Point>(points: readonly T[], beat: number, count = 5): T[] {
  let from = 0;
  while (from + count < points.length && Math.abs(points[from + count]!.beat - beat) < Math.abs(points[from]!.beat - beat)) from++;
  return points.slice(from, from + count);
}

/** Where the beats around a beat put it. Medians, so one wild tap has no say. */
function pulseAt(points: readonly Point[], beat: number): number {
  const near = around(points, beat);
  const slope = median(near.flatMap((a, i) => near.slice(i + 1).map((b) => (b.at - a.at) / (b.beat - a.beat))));
  return median(near.map((p) => p.at + slope * (beat - p.beat)));
}

/** Numbers the taps. Of two taps on one beat the one nearer to the pulse stays, so a stray tap does not push the later beats along. */
export function numberTaps(taps: readonly number[]): Point[] {
  const usual = upperMedian(intervals(taps));
  const beats: Point[] = [];
  for (const at of taps) {
    const last = beats.at(-1);
    if (!last) {
      beats.push({ beat: 0, at });
      continue;
    }
    // The last tap may be the stray one, so the beats before it lead.
    const before = beats.slice(-6, -1);
    const lead = before.length > 0 ? before : [last];
    const pulse = before.length < 4 ? { slope: usual, at: upperMedian(lead.map((b) => b.at - usual * b.beat)) } : line(before);
    const beat = Math.round((at - pulse.at) / pulse.slope);
    const off = (t: number) => Math.abs(t - pulse.at - pulse.slope * last.beat);
    if (beat > last.beat) beats.push({ beat, at });
    else if (off(at) < off(last.at)) last.at = at;
  }
  return beats;
}

/** The hit a beat most likely belongs to within `reach` seconds (strong and near), and how likely. */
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
function snap(beats: readonly Point[], hits: readonly Hit[]) {
  const pace = line(beats).slope;
  const smooth = beats.map((b) => pulseAt(beats, b.beat));
  const reach = Math.min(0.055, pace * 0.16);
  const limit = Math.min(0.16, pace * 0.3);
  let late = 0;
  let best = 0;
  for (let shift = -limit; shift <= limit; shift += 0.004) {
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
    const { slope } = line(others);
    const expected = upperMedian(others.map((o) => o.at - slope * (o.beat - p.beat)));
    return Math.abs(p.at - expected) <= Math.min(0.03, pace * 0.09) ? p : { ...p, at: expected, snapped: false };
  });
  return { late, placed };
}

/**
 * The grid of the taps, or null with fewer than MIN_TAPS beats. `hits`: put the taps on these (none: believe the taps). `scale`:
 * beats per tap, 2 after tapping every second beat, 0.5 after tapping twice a beat.
 */
export function tapGrid(taps: readonly number[], hits: readonly Hit[] = [], scale = 1): TapGrid | null {
  const tapped = taps.length < MIN_TAPS ? [] : numberTaps(taps);
  if (tapped.length < MIN_TAPS) return null;
  const snapped = hits.length > 0 ? snap(tapped, hits) : null;
  const beats: PlacedTap[] = tapped.map((b, i) => ({
    beat: b.beat * scale,
    tapped: b.at,
    at: snapped?.placed[i]!.at ?? b.at,
    snapped: snapped?.placed[i]!.snapped ?? false,
  }));

  // One bad tap must not tilt the whole line.
  const rough = line(beats);
  const off = (b: Point) => Math.abs(b.at - rough.at - rough.slope * b.beat);
  const usual = 5 * upperMedian(beats.map(off)) + 0.001;
  const fair = beats.filter((b) => off(b) <= usual);
  const whole = line(fair);
  const square = fair.reduce((a, b) => a + (b.at - whole.at - whole.slope * b.beat) ** 2, 0);
  const bpm = 60 / whole.slope;
  const error = (bpm * Math.sqrt(square / Math.max(1, fair.length - 2) / whole.bb)) / whole.slope;
  const isWhole = error < 0.3 && Math.abs(bpm - Math.round(bpm)) < Math.max(0.02, 2 * error);
  const steadyBpm = isWhole ? Math.round(bpm) : Math.round(bpm * 1000) / 1000;
  const windows = beats.length < 9 ? [beats] : beats.slice(8).map((_, i) => beats.slice(i, i + 9));
  const local = windows.map((w) => 60 / line(w).slope);
  return {
    taps: beats,
    bpm,
    steadyBpm,
    error,
    spread: Math.sqrt(square / fair.length),
    origin: whole.mt - (60 / steadyBpm) * whole.mb,
    low: Math.min(...local),
    high: Math.max(...local),
    late: snapped?.late ?? null,
  };
}

/** The tempo moves along the taps by more than uneven tapping explains. */
export const drifts = (g: TapGrid): boolean => g.high - g.low > Math.max(1.5, g.bpm * 0.015) && g.spread > 0.02;

/** A bar start of a tapped song: `beat` counts from the first downbeat (a multiple of 4, negative before it). */
export interface TappedBar extends BeatPin {
  /** Its time is a hit of the song; otherwise it follows from the taps around it. */
  snapped: boolean;
}

/** The taps around the downbeat whose beats can be counted from it: up to a gap so long that the song's tempo may have moved by a beat. */
function countedTaps(grid: TapGrid, downbeat: number): PlacedTap[] {
  const unsure = (drifts(grid) ? (grid.high - grid.low) / 2 : 3 * grid.error) / grid.bpm;
  const runs: PlacedTap[][] = [[grid.taps[0]!]];
  for (const t of grid.taps.slice(1)) {
    const run = runs.at(-1)!;
    const gap = t.beat - run.at(-1)!.beat;
    if (gap > MAX_TAP_GAP && gap * unsure > COUNT_ERROR) runs.push([t]);
    else run.push(t);
  }
  const distance = (run: PlacedTap[]) => Math.min(...run.map((t) => Math.abs(t.at - downbeat)));
  return runs.reduce((a, b) => (distance(b) < distance(a) ? b : a));
}

/** The bars the taps cover, every 4th beat from the first downbeat `downbeat` (seconds); no bar is before 0 s or in a gap without taps. */
export function tappedBars(grid: TapGrid, downbeat: number): TappedBar[] {
  const taps = countedTaps(grid, downbeat);
  const first = taps[0]!.beat;
  const last = taps.at(-1)!.beat;
  // The number of the beat that is the downbeat, on the pulse of the taps nearest to it.
  const near = [...taps].sort((a, b) => Math.abs(a.at - downbeat) - Math.abs(b.at - downbeat)).slice(0, 5);
  const pulse = line(near);
  const one = Math.round((downbeat - pulse.at) / pulse.slope);
  const bars: TappedBar[] = [];
  for (let beat = one + 4 * Math.ceil((first - one) / 4); beat <= last; beat += 4) {
    const next = taps.findIndex((t) => t.beat >= beat);
    if (next > 0 && taps[next]!.beat !== beat && taps[next]!.beat - taps[next - 1]!.beat > MAX_TAP_GAP) continue;
    const own = taps.find((t) => t.beat === beat && t.snapped);
    const at = beat === one ? downbeat : (own?.at ?? pulseAt(taps, beat));
    if (at >= 0 && at > (bars.at(-1)?.at ?? -1)) bars.push({ beat: beat - one, at, snapped: own !== undefined || beat === one });
  }
  return bars;
}

/**
 * The bars as beat pins for the beat tracker, whose beat 0 is the first beat of the song: the beats before the first bar are counted
 * at `bpm` and the tempo `changes` before it. When the taps are on hits, a bar without one is left out: the tracker finds it between its
 * neighbours better than a tap.
 */
export function pinsOfBars(bars: readonly TappedBar[], bpm: number, changes: readonly TempoChange[] = []): BeatPin[] {
  const pinned = bars.some((b) => b.snapped && b.beat !== 0) ? bars.filter((b) => b.snapped) : bars;
  const first = pinned[0];
  if (!first) return [];
  const pickup = Math.floor(beatsUntil(first.at, bpm, changes) + 0.02);
  return pinned.map((b) => ({ beat: b.beat - first.beat + pickup, at: Number(b.at.toFixed(3)) }));
}
