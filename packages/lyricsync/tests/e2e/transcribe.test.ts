// packages/lyricsync/tests/e2e/transcribe.test.ts
// The real note models on synthetic plucked tones. It does not assess their quality; it proves that they run and that the pitches and
// times come out where they went in. Skipped when the (optional) model files are absent.
import { describe, expect, test } from 'bun:test';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { gpuExecutionProvider } from 'beatsync';
import { packageRoot } from '../../src/paths.ts';
import { transcribeBass } from '../../src/transcribe/bass.ts';
import { transcribePiano } from '../../src/transcribe/piano.ts';

const has = (dir: string): boolean => fs.existsSync(path.join(packageRoot(), 'models', dir, 'score.onnx'));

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
