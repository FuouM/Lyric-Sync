// packages/lyricsync/tests/unit/guided.test.ts
// The guided solver over the synthetic two-line song of helpers/song.ts, with a hand-made boundary model.
import { describe, expect, test } from 'bun:test';
import { boundaryGuide, solveGuided } from '../../src/engine/guided.ts';
import type { Anchors, BoundaryModelEvidence } from '../../src/types.ts';
import { evidence, times } from '../helpers/song.ts';

const none: Anchors = { version: 1, lines: {} };
// The song's boundaries (helpers/song.ts): line 0 at 1.0 1.5 2.0 2.5 3.0, line 1 at 4.0 4.5 5.0 5.5.
const BOUNDARIES: Array<[line: number, j: number, t: number]> = [
  [0, 0, 1.0], [0, 1, 1.5], [0, 2, 2.0], [0, 3, 2.5], [0, 4, 3.0],
  [1, 0, 4.0], [1, 1, 4.5], [1, 2, 5.0], [1, 3, 5.5],
];

/**
 * A model that knows where each boundary is (one embedding channel per boundary, lit only at its frame), except the boundaries in `unsure`,
 * whose queries are zero: every frame scores the same for them.
 */
function model(unsure: Array<[number, number]>, at: (line: number, j: number, t: number) => number = (_l, _j, t) => t): BoundaryModelEvidence {
  const dim = BOUNDARIES.length;
  const frames = new Float32Array(1200 * (dim + 1));
  const queries: Record<number, number[][]> = { 0: [], 1: [] };
  BOUNDARIES.forEach(([line, j, t], k) => {
    frames[Math.round(at(line, j, t) * 100) * (dim + 1) + k] = 40;
    const q = new Array<number>(dim).fill(0);
    if (!unsure.some(([l, jj]) => l === line && jj === j)) q[k] = 1;
    queries[line]![j] = q;
  });
  return { fps: 100, dim, frames, queries };
}

describe('solveGuided', () => {
  test('where the model and the other evidence disagree, the review reports that boundary as the most uncertain', () => {
    const review = (m: BoundaryModelEvidence) => solveGuided({ evidence: evidence({ boundary: m }), anchors: none, sliced: {}, guide: boundaryGuide(m) }).review;
    const agree = review(model([]));
    const disagree = review(model([], (line, j, t) => (line === 1 && j === 1 ? 4.62 : t)));
    const at = (r: typeof agree) => r.find((l) => l.line === 1)!.uncertain.find((b) => b.boundary === 1)!.expectedErrorMs;
    expect(at(agree)).toBeLessThan(1);
    expect(at(disagree)).toBeGreaterThan(100 * at(agree));
    expect(disagree.find((l) => l.line === 1)!.uncertain[0]!.boundary).toBe(1);
  });

  test('a sharp model (clean vocals) outweighs the other evidence where they disagree; with the fixed guide weight the votes win', () => {
    const m = model([], (line, j, t) => (line === 1 && j === 1 ? 4.62 : t));
    const solve = (design: { guideAdaptHi?: number }) => times(solveGuided({ evidence: evidence({ boundary: m }), anchors: none, sliced: {}, guide: boundaryGuide(m), design }).lines, 1)[1]!;
    expect(solve({})).toBeCloseTo(4.62, 1);
    expect(solve({ guideAdaptHi: 0 })).toBeCloseTo(4.5, 2);
  });

  test('lines never overlap, even when a pinned line end reaches past where the next line would start', () => {
    const m = model([]);
    const anchors: Anchors = { version: 1, lines: { '0': { end: 4.3 } } };
    const out = solveGuided({ evidence: evidence({ boundary: m }), anchors, sliced: {}, guide: boundaryGuide(m) });
    expect(times(out.lines, 0).at(-1)).toBe(4.3);
    expect(out.lines[1]!.start).toBeGreaterThanOrEqual(4.3);
    const t1 = times(out.lines, 1);
    for (let i = 1; i < t1.length; i++) expect(t1[i]!).toBeGreaterThan(t1[i - 1]!);
  });

  test('pins the previous line cannot honour or syllables shorter than the minimum still give finite, increasing times', () => {
    const m = model([]);
    const solveWith = (anchors: Anchors) => solveGuided({ evidence: evidence({ boundary: m }), anchors, sliced: {}, guide: boundaryGuide(m) });
    // Two pinned boundaries 20 ms apart (a short closure the user placed): a syllable shorter than any the chain accepts on its own.
    const short = solveWith({ version: 1, lines: { '0': { boundaries: { '1': 1.5, '2': 1.52 } } } });
    const t0 = times(short.lines, 0);
    expect(t0.every(Number.isFinite)).toBe(true);
    expect(t0[1]).toBe(1.5);
    expect(t0[2]).toBe(1.52);
    // A pin in line 1 that sits where line 0's last syllable is decoded (2.5, pinned boundary 1 at 2.6): the pin wins over the line before it.
    const early = solveWith({ version: 1, lines: { '1': { boundaries: { '1': 2.6 } } } });
    for (const line of [0, 1]) {
      const t = times(early.lines, line);
      expect(t.every(Number.isFinite)).toBe(true);
      expect(t.every((x, i) => i === 0 || x >= t[i - 1]!)).toBe(true);
    }
    expect(times(early.lines, 1)[1]).toBe(2.6);
  });

  test('the first line gets finite, increasing times when it is pinned to end before its aligned syllables', () => {
    const m = model([]);
    // The aligner puts the last word at 4.5, the user pins the line to 1.0-1.9: every candidate of that word lies after the pinned end.
    const e = evidence({ boundary: m });
    const sliced = { 0: { base: structuredClone(e.fullBase[0]!), combined: structuredClone(e.fullBase[0]!) } };
    for (const line of [sliced[0].base, sliced[0].combined]) line.words.at(-1)!.syl = [[4.5, 4.7], [4.7, 4.9]];
    const t = times(solveGuided({ evidence: e, anchors: { version: 1, lines: { '0': { start: 1.0, end: 1.9 } } }, sliced, guide: boundaryGuide(m) }).lines, 0);
    expect(t[0]).toBe(1.0);
    expect(t.at(-1)).toBe(1.9);
    for (let i = 1; i < t.length; i++) expect(t[i]!).toBeGreaterThan(t[i - 1]!);
  });

  test('an unpinned line that would run past the next line\'s pinned start is moved to sit before it', () => {
    const m = model([]);
    // Line 0 sits at 1.0-3.0 in the evidence; line 1 is pinned to start at 2.0. The pin is the measurement, so line 0 moves, whole, before it.
    const out = solveGuided({ evidence: evidence({ boundary: m }), anchors: { version: 1, lines: { '1': { start: 2.0 } } }, sliced: {}, guide: boundaryGuide(m) });
    const t0 = times(out.lines, 0);
    expect(times(out.lines, 1)[0]).toBe(2.0);
    expect(t0.every(Number.isFinite)).toBe(true);
    expect(t0.at(-1)!).toBeLessThanOrEqual(2.0);
    for (let i = 1; i < t0.length; i++) expect(t0[i]!).toBeGreaterThan(t0[i - 1]!);
  });

  test('picks a better-scoring fullCombined line over a misplaced fullBase line via the boundary model', () => {
    const m = model([]);
    const base = evidence({ boundary: m });
    const badLine0 = structuredClone(base.fullBase[0]!);
    // Shift line 0 far off the boundary model peaks
    badLine0.start = 0.1;
    badLine0.end = 0.5;
    badLine0.words.forEach((w, wi) => {
      const sylCount = w.syl?.length ?? 1;
      w.start = 0.1 + wi * 0.1;
      w.end = w.start + 0.1;
      w.syl = Array.from({ length: sylCount }, (_, si) => [
        w.start + (si * 0.1) / sylCount,
        w.start + ((si + 1) * 0.1) / sylCount,
      ]);
    });
    const out = solveGuided({
      evidence: { ...base, fullBase: [badLine0, base.fullBase[1]!], fullCombined: base.fullBase },
      anchors: none,
      sliced: {},
      guide: boundaryGuide(m),
    });
    expect(times(out.lines, 0)[0]).toBeCloseTo(1.0, 2);
    expect(times(out.lines, 0).at(-1)).toBeCloseTo(3.0, 2);
  });
});
