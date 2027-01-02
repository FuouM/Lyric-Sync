// packages/lyricsync/web/src/lib/tap-tempo.ts
// Tap tempo for the new-song wizard: bars and beat pins from taps. beatsync (src/tap.ts, shared with Probable Audio Editor) numbers the
// taps, puts them on the hits of the song (hits.ts) and fits the tempo. Times are seconds.
import { beatLine, fitTaps, pulseAt, steadyBpm, type Hit, type PlacedTap } from "../../../../beatsync/src/tap.ts";
import { beatsUntil, type BeatPin, type TempoChange } from "./tempo-grid.ts";

export { addTap, MIN_TAPS, numberTaps } from "../../../../beatsync/src/tap.ts";

/** Beats without a tap that the taps around them still tell the time of. Over a longer gap no bar is made up. */
export const MAX_TAP_GAP = 8;
/** The beats in a gap can be counted when the tempo leaves the count off by less than this. */
const COUNT_ERROR = 0.35;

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

/**
 * The grid of the taps, or null with fewer than MIN_TAPS beats. `hits`: put the taps on these (none: believe the taps). `scale`:
 * beats per tap, 2 after tapping every second beat, 0.5 after tapping twice a beat.
 */
export function tapGrid(taps: readonly number[], hits: readonly Hit[] = [], scale = 1): TapGrid | null {
  const fit = fitTaps(taps, { hits, scale });
  if (!fit) return null;
  const bpm = 60 / fit.period;
  const error = bpm * fit.error;
  const steady = steadyBpm(bpm, error);
  return {
    taps: fit.taps,
    bpm,
    steadyBpm: steady,
    error,
    spread: fit.spread,
    origin: fit.center.at - (60 / steady) * fit.center.beat,
    low: 60 / fit.longest,
    high: 60 / fit.shortest,
    late: fit.late,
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
  const pulse = beatLine(near);
  const one = Math.round((downbeat - pulse.at) / pulse.period);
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
