// packages/lyricsync/tests/unit/tap-tempo.test.ts
import { describe, expect, test } from 'bun:test';
import { postprocessBeats } from '../../../beatsync/src/index.ts';
import { findHits } from '../../web/src/lib/hits.ts';
import { addTap, drifts, numberTaps, pinsOfBars, tapGrid, tappedBars } from '../../web/src/lib/tap-tempo.ts';
import { barsGrid, tempoGrid, tempoOfDraggedBeat } from '../../web/src/lib/tempo-grid.ts';

const RATE = 44100;
function random(seed: number) {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}

/** Drums with eighth-note hats over a held chord; beat i lasts 60 / bpm(i) seconds. */
function song(count: number, bpm: (i: number) => number, start = 1.3) {
  const beats: number[] = [];
  for (let i = 0, t = start; i < count; i++) {
    beats.push(t);
    t += 60 / bpm(i);
  }
  const x = new Float32Array(Math.round((beats.at(-1)! + 1) * RATE));
  const noise = random(5);
  for (let i = 0; i < x.length; i++) for (const hz of [220, 277, 330]) x[i]! += 0.08 * Math.sin((2 * Math.PI * hz * i) / RATE);
  const add = (t: number, length: number, f: (u: number) => number) => {
    const at = Math.round(t * RATE);
    for (let i = 0; i < length * RATE && at + i < x.length; i++) x[at + i]! += f(i / RATE);
  };
  const hat = (u: number) => 0.12 * Math.exp(-u * 60) * (noise() * 2 - 1);
  beats.forEach((t, i) => {
    if (i % 2) add(t, 0.2, (u) => 0.4 * Math.exp(-u * 22) * (noise() * 2 - 1));
    else add(t, 0.4, (u) => 0.8 * Math.exp(-u * 9) * Math.sin(2 * Math.PI * (50 * u + 6 * (1 - Math.exp(-u * 30)))));
    add(t, 0.05, hat);
    add(t + 30 / bpm(i), 0.05, hat);
  });
  return { x, beats };
}
const drift = (i: number) => 112 + 9 * Math.sin(i / 14);
/** Uneven taps (±25 ms) that are `late` seconds behind the beats. */
const tapsOn = (beats: readonly number[], late: number, seed = 100) => {
  const uneven = random(seed);
  return beats.map((b) => b + late + (uneven() - 0.5) * 0.05);
};

describe('hits', () => {
  test('drums under a chord are found within 5 ms; silence has none', () => {
    const { x, beats } = song(24, drift);
    const hits = findHits(x, RATE);
    for (const b of beats) expect(hits.some((h) => Math.abs(h.at - b) < 0.005)).toBe(true);
    expect(hits.length).toBeLessThan(60);
    expect(findHits(new Float32Array(RATE), RATE)).toEqual([]);
    expect(findHits(new Float32Array(0), RATE)).toEqual([]);
  });
});

describe('tap tempo', () => {
  test('without hits: skipped beats and double taps do not throw the numbering or the tempo off', () => {
    const beatTime = (k: number) => 3.2 + 0.5 * k + 0.015 * Math.sin(k * 2.7);
    const kept = [...Array(64).keys()].filter((k) => k !== 20 && k !== 21 && k !== 40);
    const taps = kept.flatMap((k) => (k === 30 ? [beatTime(k), beatTime(k) + 0.08] : [beatTime(k)]));
    expect(numberTaps(taps).map((p) => p.beat)).toEqual(kept);
    const grid = tapGrid(taps)!;
    expect(grid.steadyBpm).toBe(120);
    expect(Math.abs(grid.origin - 3.2)).toBeLessThan(0.01);
    expect(grid.error).toBeLessThan(tapGrid(taps.slice(0, 16))!.error / 4);
    expect(drifts(grid)).toBe(false);
    expect(tapGrid(taps.slice(0, 3))).toBeNull();
  });

  test('tapping again over a stretch replaces only the taps there', () => {
    const taps = [0, 1, 2, 3, 4, 5, 6, 7].map((k) => k * 0.5);
    let again = addTap(taps, 1.02, null);
    again = addTap(again, 1.52, 1.02);
    expect(again).toEqual([0, 0.5, 1.02, 1.52, 2, 2.5, 3, 3.5]);
  });

  test('late, uneven taps on a drifting song put every bar on the music, and the beat tracker takes them as pins', () => {
    const { x, beats } = song(96, drift);
    const hits = findHits(x, RATE);
    for (const late of [0.045, -0.03, 0]) {
      const taps = tapsOn(beats, late);
      taps.splice(30, 1);
      const grid = tapGrid(taps, hits)!;
      expect(Math.abs(grid.late! - late)).toBeLessThan(0.008);
      expect(drifts(grid)).toBe(true);
      const bars = tappedBars(grid, grid.taps[0]!.at);
      expect(bars.map((b) => b.beat)).toEqual([...Array(24).keys()].map((k) => k * 4));
      for (const b of bars) expect(Math.abs(b.at - beats[b.beat]!)).toBeLessThan(0.006);

      // The grid the wizard shows, and the one the tracker makes of the same pins with no help from the audio
      const end = x.length / RATE;
      const shown = barsGrid(bars, grid.bpm, [], end);
      expect(Math.abs(shown.times[shown.first]! - beats[0]!)).toBeLessThan(0.006);
      const silent = new Float32Array(Math.ceil(end * 50)).fill(-10);
      const pins = pinsOfBars(bars, grid.bpm);
      const tracked = postprocessBeats(silent, silent, { fps: 50, targetBpm: grid.bpm, beatPins: pins, firstDownbeatHint: bars[0]!.at });
      for (const b of bars.filter((bar) => bar.snapped)) expect(tracked.downbeats.some((d) => Math.abs(d - b.at) < 0.001)).toBe(true);
    }
  });

  test('a short tap run on a steady song gives its whole BPM, on the beat to the end', () => {
    const { x, beats } = song(400, () => 128);
    const grid = tapGrid(tapsOn(beats.slice(0, 24), 0.02, 11), findHits(x.subarray(0, 14 * RATE), RATE))!;
    expect(grid.steadyBpm).toBe(128);
    const { times, first } = tempoGrid(grid.origin, grid.steadyBpm, [], x.length / RATE);
    for (let i = 0; i < beats.length; i++) expect(Math.abs(times[first + i]! - beats[i]!)).toBeLessThan(0.006);
  });

  test('hits in other places leave the taps alone', () => {
    const taps = Array.from({ length: 24 }, (_, i) => 1.25 + i * 0.5);
    expect(tapGrid(taps, [{ at: 100, strength: 1 }])).toEqual(tapGrid(taps));
  });

  test('half-time taps and a downbeat set by hand decide which beats are bars', () => {
    const taps = Array.from({ length: 16 }, (_, i) => 2 + i);
    const grid = tapGrid(taps, [], 2)!;
    expect(grid.steadyBpm).toBe(120);
    // Beat 1 is set three seconds (six beats) after the first tap: the tapped bar before it is kept too.
    const bars = tappedBars(grid, 5);
    expect(bars[0]).toEqual({ beat: -4, at: 3, snapped: false });
    expect(bars[1]!.beat).toBe(0);
    expect(pinsOfBars(bars, 120).slice(0, 2)).toEqual([{ beat: 6, at: 3 }, { beat: 10, at: 5 }]);
  });
});

describe('bars of taps with a gap', () => {
  test('a steady song is counted through the gap, without bars made up inside it', () => {
    const beats = [...Array(16).keys(), ...Array.from({ length: 16 }, (_, k) => 200 + k)];
    const bars = tappedBars(tapGrid(beats.map((k) => 1 + k * 0.5))!, 1);
    expect(bars.map((b) => b.beat)).toEqual([0, 4, 8, 12, 200, 204, 208, 212]);
    for (const b of bars) expect(b.at).toBeCloseTo(1 + b.beat * 0.5, 6);
  });

  test('a drifting song keeps only the taps whose beats can be counted from the downbeat', () => {
    const times = [1];
    for (let i = 0; i < 300; i++) times.push(times[i]! + 60 / (112 + 9 * Math.sin(i / 14)));
    const taps = [...times.slice(0, 48), ...times.slice(220, 260)];
    const grid = tapGrid(taps)!;
    expect(drifts(grid)).toBe(true);
    const bars = tappedBars(grid, 1);
    expect(bars.length).toBe(12);
    expect(bars.at(-1)!.at).toBeLessThan(times[48]!);
  });
});

test('the beats before the first pinned bar are counted at the tempo of every change before it', () => {
  const bars = [0, 4].map((beat) => ({ beat, at: 20 + beat, snapped: true }));
  expect(pinsOfBars(bars, 60)[0]!.beat).toBe(20);
  // 10 s at 60 BPM, then 10 s at 120.
  expect(pinsOfBars(bars, 60, [{ at: 10, bpm: 120 }])[0]!.beat).toBe(30);
  expect(pinsOfBars(bars, 60, [{ at: 30, bpm: 120 }])[0]!.beat).toBe(20);
});

test('a dragged bar line sets the tempo of its stretch', () => {
  // Bar 11 of a 120 BPM guess is at 21 s; in the music it is at 20.2 s.
  expect(tempoOfDraggedBeat(1, 120, [], 21, 20.2)!.bpm).toBeCloseTo(125, 9);
  const changes = [{ at: 41, bpm: 60 }];
  expect(tempoOfDraggedBeat(1, 120, changes, 49, 51)).toEqual({ change: 0, bpm: 48 });
  expect(tempoOfDraggedBeat(1, 120, changes, 41, 42)).toBeNull();
  expect(tempoOfDraggedBeat(1, 120, [], 3, 9)).toBeNull();
});
