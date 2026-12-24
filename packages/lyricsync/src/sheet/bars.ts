// src/sheet/bars.ts
// The bars of a song on its beat grid, and where a time falls in them. Bar 1 is the first downbeat and what comes before it is bar 0,
// the numbering of pve and of ust.map.json. No Node or Bun imports.
import { beatAt, beatTime } from '../beat-grid.ts';

export interface Bar {
  bar: number;
  /** Seconds. */
  start: number;
  end: number;
  /** Beats in the bar. */
  beats: number;
  /** Beat number (index into the grid) of its first beat; negative before the grid. */
  firstBeat: number;
}

/** The most common value; the smallest of several. */
function mostCommon(values: readonly number[]): number | undefined {
  const count = new Map<number, number>();
  for (const v of values) count.set(v, (count.get(v) ?? 0) + 1);
  return [...count].sort((a, b) => b[1] - a[1] || a[0] - b[0])[0]?.[0];
}

/** Beats per bar of most bars. */
export const usualMeter = (bars: readonly Bar[]): number => mostCommon(bars.filter((b) => b.bar > 0).map((b) => b.beats)) ?? 4;

/** The bars that cover the song from `from` (its first note, seconds) to `to` (its end). Without downbeats every fourth beat is one. */
export function songBars(grid: { beats: readonly number[]; downbeats: readonly number[] }, from: number, to: number): Bar[] {
  const { beats, downbeats } = grid;
  const at = (t: number): number => beatAt(beats, t);
  const starts = [...new Set(downbeats.map((t) => Math.round(at(t))))].sort((a, b) => a - b);
  if (starts.length === 0) starts.push(0);
  const lengths = starts.slice(1).map((s, i) => s - starts[i]!);
  const meter = mostCommon(lengths) ?? 4;
  while (at(to) - starts.at(-1)! > meter + 0.5) starts.push(starts.at(-1)! + meter);
  // A downbeat at the very end of the song starts no bar.
  while (starts.length > 1 && at(to) - starts.at(-1)! < 0.25) starts.pop();
  const bar = (n: number, first: number, end: number): Bar => ({ bar: n, start: beatTime(beats, first), end: beatTime(beats, end), beats: end - first, firstBeat: first });
  const out = starts.map((s, i) => bar(i + 1, s, starts[i + 1] ?? s + meter));
  const pickup = Math.min(0, Math.floor(snap(at(from), 4)));
  return pickup < starts[0]! ? [bar(0, pickup, starts[0]!), ...out] : out;
}

/** `beat` on the nearest of `steps` places per beat. */
export const snap = (beat: number, steps: number): number => Math.round(beat * steps) / steps;

/** The index in `bars` of beat number `beat`; the first or last bar outside them. */
export function barIndex(bars: readonly Bar[], beat: number): number {
  let [lo, hi] = [0, bars.length - 1];
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (bars[mid]!.firstBeat <= beat) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}
