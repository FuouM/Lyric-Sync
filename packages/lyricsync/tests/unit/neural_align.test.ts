import { describe, expect, test } from 'bun:test';
import {
  isLineCollapsed,
  neuralAlignSpan,
  rescueLinesWithNeuralAlign,
  scoreLineAlignment,
} from '../../src/engine/neural_align.ts';
import type { ConsensusLine } from '../../src/engine/consensus.ts';
import type { BoundaryModelEvidence } from '../../src/types.ts';
import type { LinePins } from '../../src/engine/pins.ts';

function makeLine(times: number[], text = ['a', 'b', 'c', 'd']): ConsensusLine {
  const m = times.length - 1;
  return {
    start: times[0]!,
    end: times[m]!,
    words: Array.from({ length: m }, (_, i) => ({
      w: text[i] ?? `w${i}`,
      start: times[i]!,
      end: times[i + 1]!,
      syl: [[times[i]!, times[i + 1]!]] as Array<[number, number]>,
      sylText: [text[i] ?? `w${i}`],
    })),
  };
}

/** Builds a synthetic boundary model with sharp logit spikes at `peakTimes` for line 0. */
function makeSyntheticBoundary(totalSec: number, peakTimes: number[], fps = 100, dim = 4): BoundaryModelEvidence {
  const T = Math.round(totalSec * fps);
  const stride = dim + 1;
  const frames = new Float32Array(T * stride);
  const queries: number[][] = [];
  for (let j = 0; j < peakTimes.length; j++) {
    // Give each boundary its own orthogonal basis dimension when j < dim, else use logit bias.
    const q = new Array<number>(dim).fill(0);
    const d = j % dim;
    q[d] = Math.sqrt(dim);
    queries.push(q);
    const pf = Math.round(peakTimes[j]! * fps);
    for (let f = Math.max(0, pf - 2); f <= Math.min(T - 1, pf + 2); f++) {
      const dist = Math.abs(f - pf);
      const boost = (10 - dist * 2);
      if (j < dim) {
        frames[f * stride + d] = boost;
      } else {
        frames[f * stride + dim] = boost;
      }
    }
  }
  return { fps, dim, frames, queries: { 0: queries } };
}

describe('isLineCollapsed', () => {
  test('normal evenly spaced line is not collapsed', () => {
    expect(isLineCollapsed(makeLine([1.0, 1.3, 1.6, 1.9, 2.3]))).toBe(false);
  });

  test('detects giant non-final syllable', () => {
    expect(isLineCollapsed(makeLine([1.0, 1.2, 4.5, 4.7, 5.0]))).toBe(true);
  });

  test('detects duplicate/collapsed boundary timestamps', () => {
    expect(isLineCollapsed(makeLine([1.0, 1.01, 1.3, 1.6, 1.9]))).toBe(true);
  });

  test('detects cluster of squashed syllables', () => {
    expect(isLineCollapsed(makeLine([1.0, 1.02, 1.04, 1.3, 1.6]))).toBe(true);
  });
});

describe('neuralAlignSpan', () => {
  test('finds sharp synthetic boundary peaks monotonically and honors edge pins', () => {
    const peaks = [1.0, 1.35, 1.72, 2.08, 2.5];
    const boundary = makeSyntheticBoundary(4.0, peaks);
    // Start from a badly collapsed initial line inside [1.0, 2.5]
    const collapsed = makeLine([1.0, 1.05, 1.1, 2.4, 2.5]);
    const aligned = neuralAlignSpan(boundary, {}, collapsed, 0, 1.0, 2.5, {
      pinStart: true,
      pinEnd: true,
    });
    expect(aligned).not.toBeNull();
    const out = aligned!;
    expect(out.start).toBeCloseTo(1.0, 3);
    expect(out.end).toBeCloseTo(2.5, 3);
    for (let i = 0; i < 4; i++) {
      const [a, b] = out.words[i]!.syl![0]!;
      expect(b).toBeGreaterThan(a);
      expect(Math.abs(a - peaks[i]!)).toBeLessThanOrEqual(0.03);
      expect(Math.abs(b - peaks[i + 1]!)).toBeLessThanOrEqual(0.03);
    }
  });

  test('preserves interior pins exactly', () => {
    const peaks = [1.0, 1.35, 1.75, 2.1, 2.5];
    const boundary = makeSyntheticBoundary(4.0, peaks);
    const line = makeLine([1.0, 1.3, 1.6, 2.0, 2.5]);
    const pins: Array<number | undefined> = [1.0, undefined, 1.8, undefined, 2.5];
    const aligned = neuralAlignSpan(boundary, {}, line, 0, 1.0, 2.5, {
      pinStart: true,
      pinEnd: true,
      pins,
    });
    expect(aligned).not.toBeNull();
    expect(aligned!.words[1]!.syl![0]![1]).toBeCloseTo(1.8, 3);
    expect(aligned!.words[2]!.syl![0]![0]).toBeCloseTo(1.8, 3);
  });

  test('coarse-to-fine mode (span > 4s) still hits peaks accurately', () => {
    const peaks = [1.0, 2.1, 3.25, 4.4, 5.5];
    const boundary = makeSyntheticBoundary(7.0, peaks);
    const line = makeLine([1.0, 1.1, 1.2, 5.0, 5.5]);
    const aligned = neuralAlignSpan(boundary, {}, line, 0, 1.0, 5.5, {
      pinStart: true,
      pinEnd: true,
    });
    expect(aligned).not.toBeNull();
    for (let i = 0; i < 4; i++) {
      const [a, b] = aligned!.words[i]!.syl![0]!;
      expect(Math.abs(a - peaks[i]!)).toBeLessThanOrEqual(0.04);
      expect(Math.abs(b - peaks[i + 1]!)).toBeLessThanOrEqual(0.04);
    }
  });
});

describe('rescueLinesWithNeuralAlign', () => {
  test('rescues a collapsed free line when neural alignment strongly improves score', () => {
    const peaks = [1.0, 1.35, 1.72, 2.08, 2.5];
    const boundary = makeSyntheticBoundary(4.0, peaks);
    const collapsed = makeLine([1.0, 1.02, 1.04, 2.4, 2.5]);
    const lp: LinePins = {
      lineIndex: 0,
      syllableCount: 4,
      pins: [undefined, undefined, undefined, undefined, undefined],
      isAnchored: false,
    };
    const { lines, rescued } = rescueLinesWithNeuralAlign([collapsed], [lp], boundary, {});
    expect(rescued).toBe(1);
    expect(isLineCollapsed(lines[0]!)).toBe(false);
    expect(Math.abs(lines[0]!.words[1]!.start - 1.35)).toBeLessThanOrEqual(0.03);
  });

  test('leaves an already well-aligned anchored line untouched', () => {
    const peaks = [1.0, 1.35, 1.72, 2.08, 2.5];
    const boundary = makeSyntheticBoundary(4.0, peaks);
    const good = makeLine(peaks);
    const lp: LinePins = {
      lineIndex: 0,
      syllableCount: 4,
      pins: [1.0, undefined, undefined, undefined, 2.5],
      isAnchored: true,
    };
    const { lines, rescued } = rescueLinesWithNeuralAlign([good], [lp], boundary, {});
    expect(rescued).toBe(0);
    expect(scoreLineAlignment(lines[0]!, 0, boundary, {}, [])).toBeCloseTo(
      scoreLineAlignment(good, 0, boundary, {}, []),
      5
    );
  });
});
