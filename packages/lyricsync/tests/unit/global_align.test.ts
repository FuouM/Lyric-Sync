// packages/lyricsync/tests/unit/global_align.test.ts
// The whole-song aligner on the synthetic two-line song of helpers/song.ts: hand-made boundary scores and phone posteriors.
import { describe, expect, test } from 'bun:test';
import { globalBoundaryTimes } from '../../src/engine/global_align.ts';
import { boundaryGuide, solveGuided } from '../../src/engine/guided.ts';
import type { ConsensusLine } from '../../src/engine/consensus.ts';
import type { Anchors, BoundaryModelEvidence, NucleusResolver, Posteriorgram } from '../../src/types.ts';
import { evidence, full, line, slicedLine0, times } from '../helpers/song.ts';

const FRAMES = 1200;
const TRUE_TIMES = [[1.0, 1.5, 2.0, 2.5, 3.0], [4.0, 4.5, 5.0, 5.5]];

/** One embedding channel per boundary, lit only at its frame. `at` moves (or, returning null, hides) a boundary. */
function model(at: (line: number, j: number, t: number) => number | null = (_l, _j, t) => t): BoundaryModelEvidence {
  const all = TRUE_TIMES.flatMap((l, li) => l.map((t, j) => ({ li, j, t })));
  const dim = all.length;
  const frames = new Float32Array(FRAMES * (dim + 1));
  const queries: Record<number, number[][]> = { 0: [], 1: [] };
  all.forEach(({ li, j, t }, k) => {
    const where = at(li, j, t);
    if (where !== null) frames[Math.round(where * 100) * (dim + 1) + k] = 40;
    queries[li]!.push(all.map((_, c) => (c === k ? 1 : 0)));
  });
  return { fps: 100, dim, frames, queries };
}

/** Phones: 0 = silence, 1 = the one vowel, sung wherever `sung` says. */
function phones(sung: (t: number) => boolean): Posteriorgram {
  const data = new Uint8Array(FRAMES * 2);
  for (let f = 0; f < FRAMES; f++) data[f * 2 + (sung(f / 100) ? 1 : 0)] = 255;
  return { frames: FRAMES, vocabSize: 2, data, silenceId: 0 };
}
const inLines = (t: number): boolean => (t >= 1 && t < 3) || (t >= 4 && t < 5.5);
const vowel: NucleusResolver = () => ({ nucleus: 1, first: -1, last: -1 });

/** Forced-aligner times moved by `by` seconds. */
const moved = (by: number): number[][] => TRUE_TIMES.map((l) => l.map((t) => t + by));
function expectClose(got: number[][] | null, want: number[][]): void {
  expect(got).not.toBeNull();
  want.forEach((l, li) => l.forEach((t, j) => expect(Math.abs(got![li]![j]! - t)).toBeLessThanOrEqual(0.021)));
}

describe('globalBoundaryTimes', () => {
  test('finds the song without any help, and when both forced aligners are lost', () => {
    expectClose(globalBoundaryTimes(full(), model(), phones(inLines), vowel), TRUE_TIMES);
    expectClose(globalBoundaryTimes(full(), model(), phones(inLines), vowel, [moved(4), moved(4)]), TRUE_TIMES);
  });

  test('the forced aligners decide where the boundary model has no opinion', () => {
    const m = model((li, j, t) => (li === 0 && j === 2 ? null : t));
    const opinion = TRUE_TIMES.map((l, li) => l.map((t, j) => (li === 0 && j === 2 ? 1.9 : t)));
    const got = globalBoundaryTimes(full(), m, phones(inLines), vowel, [opinion, opinion]);
    expect(Math.abs(got![0]![2]! - 1.9)).toBeLessThanOrEqual(0.021);
  });

  test('pins hold against all other evidence', () => {
    const got = globalBoundaryTimes(full(), model(), phones(inLines), vowel, [moved(0)], [[1.2], [undefined, undefined, 5.2]]);
    expect(got![0]![0]!).toBeCloseTo(1.2, 5);
    expect(got![1]![2]!).toBeCloseTo(5.2, 5);
  });

  test('a syllable whose phones are unknown does not absorb the next line, even one that is sung unclearly', () => {
    // "hello" is sung on vowel 1; "world" (no known phone) on a sound no word claims, 3, up to line 1; line 1 on vowel 2, heard at 5% only, with the boundary
    // model silent about it.
    const nuclei: Record<string, number> = { hello: 1, world: -1 };
    const nucleusFor: NucleusResolver = (word) => ({ nucleus: nuclei[word] ?? 2, first: -1, last: -1 });
    const data = new Uint8Array(FRAMES * 4);
    for (let f = 0; f < FRAMES; f++) {
      if (f >= 400 && f < 550) data[f * 4 + 2] = 13;
      else data[f * 4 + (f >= 100 && f < 200 ? 1 : f >= 200 && f < 400 ? 3 : 0)] = 255;
    }
    const got = globalBoundaryTimes(full(), model((li, _j, t) => (li === 1 ? null : t)), { frames: FRAMES, vocabSize: 4, data, silenceId: 0 }, nucleusFor);
    expect(got![0]![4]!).toBeLessThanOrEqual(4.021);
    expect(got![1]![0]!).toBeLessThanOrEqual(4.021);
    expect(Math.abs(got![1]![3]! - 5.5)).toBeLessThanOrEqual(0.021);
  });

  test('null when the evidence does not fit the lyrics', () => {
    const silent: Posteriorgram = { frames: 0, vocabSize: 1, data: new Uint8Array(0), silenceId: 0 };
    expect(globalBoundaryTimes(full(), model(), silent, vowel)).toBeNull();
    const oneMore: ConsensusLine[] = [...full(), full()[1]!];
    expect(globalBoundaryTimes(oneMore, model(), phones(inLines), vowel)).toBeNull();
  });
});

describe('solveGuided with the whole-song aligner', () => {
  // The forced aligner squeezes the held end of line 0 and starts line 1 inside it, 1.6 s early.
  const slipped = (): ConsensusLine[] => [
    line(0, 'hello world', [{ w: 'hello', syl: [1.0, 1.5, 2.0] }, { w: 'world', syl: [2.0, 2.2, 2.4] }]),
    line(1, 'good night moon', [{ w: 'good', syl: [2.4, 4.5] }, { w: 'night', syl: [4.5, 5.0] }, { w: 'moon', syl: [5.0, 5.5] }]),
  ];
  const japanese = (fullBase: ConsensusLine[]) => evidence({ language: 'ja', fullBase, fullCombined: null, boundary: model(), posteriors: phones(inLines), nucleusFor: vowel });

  test('a Japanese line that the forced aligner starts inside the held end of the line before goes back to its own start', () => {
    const out = solveGuided({ evidence: japanese(slipped()), anchors: { version: 1, lines: {} }, sliced: {}, guide: boundaryGuide(model()), design: { beatSnapSec: 0 } }).lines;
    expect(Math.abs(times(out, 1)[0]! - 4.0)).toBeLessThanOrEqual(0.05);
    expect(Math.abs(times(out, 0)[3]! - 2.5)).toBeLessThanOrEqual(0.05);
  });

  test('a Japanese line pinned at both ends keeps the estimate of its own cut of the audio', () => {
    const anchors: Anchors = { version: 1, lines: { '0': { start: 1.0, end: 3.0 } } };
    const solve = (globalPrior: number) =>
      solveGuided({ evidence: japanese(full()), anchors, sliced: { 0: { base: slicedLine0(), combined: null } }, guide: boundaryGuide(model()), design: { globalPrior } }).lines;
    expect(times(solve(1), 0)).toEqual(times(solve(0), 0));
  });

  test('pinned boundaries stay exactly where the user put them', () => {
    const m = model();
    const ev = evidence({ boundary: m, posteriors: phones(inLines), nucleusFor: vowel });
    const anchors: Anchors = { version: 1, lines: { '0': { boundaries: { '1': 1.437 } }, '1': { start: 4.213 } } };
    const out = solveGuided({ evidence: ev, anchors, sliced: {}, guide: boundaryGuide(m) }).lines;
    expect(times(out, 0)[1]).toBe(1.437);
    expect(times(out, 1)[0]).toBe(4.213);
  });
});
