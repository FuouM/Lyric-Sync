import { expect, test } from 'bun:test';
import { addTap, fitTaps, steadyBpm } from '../../src/index.ts';

test('taps give the same beats in seconds and in frames', () => {
  const rate = 48000;
  const hits = Array.from({ length: 24 }, (_, i) => ({ at: 1 + i * 0.5, strength: i % 2 ? 0.6 : 1 }));
  const taps = hits.filter((_, i) => i !== 9).map((h, i) => h.at + 0.03 + 0.012 * Math.sin(i * 2.7));
  const seconds = fitTaps(taps, { hits })!;
  const frames = fitTaps(
    taps.map((t) => t * rate),
    { hits: hits.map((h) => ({ ...h, at: h.at * rate })), second: rate },
  )!;
  expect(frames.taps.map((t) => t.beat)).toEqual(seconds.taps.map((t) => t.beat));
  for (const [i, t] of seconds.taps.entries()) {
    expect(t.snapped).toBe(true);
    expect(t.at).toBeCloseTo(hits[t.beat]!.at, 9);
    expect(frames.taps[i]!.at / rate).toBeCloseTo(t.at, 9);
  }
  expect(seconds.late).toBeCloseTo(0.03, 1);
  expect(steadyBpm(60 / seconds.period, (60 / seconds.period) * seconds.error)).toBe(120);
  expect(fitTaps(taps, { hits, nudge: 0.01 })!.taps[0]!.at).toBeCloseTo(1.01, 9);
  expect(fitTaps(taps.slice(0, 3))).toBeNull();
  expect(addTap([], 5)).toEqual([5]);
});
