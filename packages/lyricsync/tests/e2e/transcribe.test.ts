// packages/lyricsync/tests/e2e/transcribe.test.ts
// The real note models on synthetic plucked tones. It does not assess their quality; it proves that they run and that the pitches and
// times come out where they went in. Skipped when the (optional) model files are absent.
import { describe, expect, test } from 'bun:test';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { gpuExecutionProvider } from 'beatsync';
import { packageRoot } from '../../src/paths.ts';
import { transcribeBass } from '../../src/transcribe/bass.ts';
import { hearChords } from '../../src/transcribe/chords.ts';
import { transcribeDrums } from '../../src/transcribe/drums.ts';
import { transcribePiano } from '../../src/transcribe/piano.ts';

const has = (dir: string, file = 'score.onnx'): boolean => fs.existsSync(path.join(packageRoot(), 'models', dir, file));

/** One tone every 0.5 s, with eight harmonics. */
function plucks(keys: readonly number[], sampleRate: number) {
  const x = new Float32Array(Math.round((keys.length * 0.5 + 1) * sampleRate));
  keys.forEach((key, n) => {
    const hz = 440 * 2 ** ((key - 69) / 12);
    const from = Math.round((0.5 + n * 0.5) * sampleRate);
    for (let i = 0; i < 0.45 * sampleRate; i++) {
      const t = i / sampleRate;
      const env = 0.3 * Math.min(1, t * 500) * Math.min(1, (0.45 - t) * 50);
      for (let h = 1; h <= 8; h++) x[from + i]! += (env / h) * Math.exp(-t * (2 + h)) * Math.sin(2 * Math.PI * hz * h * t);
    }
  });
  return { left: x, right: x, sampleRate };
}

function check(notes: ReadonlyArray<{ start: number; pitch: number }>, keys: readonly number[]): void {
  const found = keys.filter((key, n) => notes.some((x) => x.pitch === key && Math.abs(x.start - (0.5 + n * 0.5)) < 0.05));
  expect(found).toEqual([...keys]);
}

test.skipIf(!has('adtof', 'adtof.onnx'))('drums: kicks and hats in turn, at any volume, and silence', async () => {
  const rate = 44100;
  const x = new Float32Array(6 * rate);
  let seed = 7;
  let low = 0;
  for (let beat = 0; beat < 10; beat++) {
    const from = Math.round((0.5 + beat / 2) * rate);
    for (let i = 0; i < 0.3 * rate; i++) {
      const t = i / rate;
      seed = (seed * 16807) % 2147483647;
      const noise = seed / 1073741824 - 1;
      low += 0.6 * (noise - low);
      // a kick falls to 50 Hz and has a click: ADTOF does not take a bare low tone for one
      x[from + i] = beat % 2 ? 0.25 * Math.exp(-t / 0.02) * (noise - low) : 0.8 * Math.exp(-t / 0.08) * Math.sin(2 * Math.PI * (50 * t + 3 * (1 - Math.exp(-t / 0.03)))) + 0.3 * Math.exp(-t / 0.004) * low;
    }
  }
  const hits = await transcribeDrums(x);
  for (const [drum, first] of [['kick', 0], ['hat', 1]] as const) {
    const found = Array.from({ length: 5 }, (_, i) => 0.5 + (first + 2 * i) / 2).filter((at) => hits.some((h) => h.drum === drum && Math.abs(h.time - at) < 0.03));
    expect(found.length).toBe(5);
  }
  expect((await transcribeDrums(x.map((v) => v * 0.1))).map((h) => [h.time, h.drum])).toEqual(hits.map((h) => [h.time, h.drum]));
  expect(await transcribeDrums(new Float32Array(rate))).toEqual([]);
});

// Each device on its own: a GPU provider can refuse an operator that the CPU takes.
const DEVICES = gpuExecutionProvider() ? (['cpu', 'gpu'] as const) : (['cpu'] as const);

describe.each(DEVICES)('note models on the %s', (device) => {
  test.skipIf(!has('tsumugi-bass'))('bass: a line longer than one window', async () => {
    const keys = [28, 31, 33, 35, 36, 40, 38, 35, 33, 31, 28, 33, 35, 36, 38, 40, 43, 40, 36, 33];
    check(await transcribeBass(plucks(keys, 22050), device), keys);
  }, 120_000);

  test.skipIf(!has('transkun'))('piano: a line of single notes', async () => {
    const keys = [60, 64, 67, 72, 71, 67, 64, 62, 60, 55];
    const { notes } = await transcribePiano(plucks(keys, 44100), device);
    check(notes, keys);
  }, 120_000);
});

test.skipIf(!has('lv-chordia', 'chords.onnx'))('chords: four of them, in tune and 40 cents sharp, and silence', async () => {
  const wanted = [[0, ''], [9, 'm'], [5, ''], [7, '7']] as const;
  const keys = [[36, 60, 64, 67], [45, 60, 64, 69], [41, 60, 65, 69], [43, 59, 62, 65, 67]];
  for (const cents of [0, 40]) {
    const x = new Float32Array(9 * 22050);
    keys.forEach((chord, n) =>
      chord.forEach((key) => {
        const hz = 440 * 2 ** ((key - 69 + cents / 100) / 12);
        for (let i = 0; i < 2 * 22050; i++) {
          const t = i / 22050;
          for (let h = 1; h <= 8 && hz * h < 11000; h++) x[Math.round((0.5 + 2 * n) * 22050) + i]! += (0.1 / h) * Math.min(1, t * 200, (2 - t) * 50) * Math.exp(-t) * Math.sin(2 * Math.PI * hz * h * t);
        }
      }),
    );
    const got = await hearChords(x);
    wanted.forEach(([root, quality], n) => expect(got.find((c) => c.start < 1.5 + 2 * n && c.end > 1.5 + 2 * n)).toMatchObject({ root, quality }));
  }
  expect(await hearChords(new Float32Array(22050))).toEqual([]);
}, 60_000);
