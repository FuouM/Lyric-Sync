import { describe, expect, test } from 'bun:test';
import { computeSpectrogram, SPECTROGRAM_BANDS, SPECTROGRAM_FPS, spectrogramY, type Spectrogram } from '../../web/src/lib/spectrogram.ts';

const tone = (hz: number, seconds: number, sr: number, from = 0) =>
  Float32Array.from({ length: Math.round(seconds * sr) }, (_, i) => (i / sr < from ? 0 : 0.5 * Math.sin((2 * Math.PI * hz * i) / sr)));

const loudestBand = (s: Spectrogram, frame: number) => {
  const col = s.data.subarray(frame * s.bands, (frame + 1) * s.bands);
  return col.indexOf(Math.max(...col));
};

describe('timeline spectrogram', () => {
  for (const sr of [44100, 48000, 96000]) {
    for (const hz of [220, 1000, 6000]) {
      test(`a ${hz} Hz tone at ${sr} Hz peaks where spectrogramY puts it`, () => {
        const s = computeSpectrogram(tone(hz, 1, sr), sr);
        expect(s.frames).toBe(SPECTROGRAM_FPS);
        expect(Math.abs(loudestBand(s, 50) + 0.5 - spectrogramY(hz) * SPECTROGRAM_BANDS)).toBeLessThanOrEqual(1);
      });
    }
  }

  test('an onset shows at its time', () => {
    const s = computeSpectrogram(tone(1000, 1, 48000, 0.5), 48000);
    const band = loudestBand(s, 80);
    const level = (frame: number) => s.data[frame * s.bands + band]!;
    expect(level(45)).toBe(0);
    // Half the window is filled at the onset: 6 dB under the steady level.
    expect(level(50)).toBeGreaterThan(200);
    expect(level(80)).toBe(255);
  });

  test('silence and empty audio stay empty', () => {
    expect(computeSpectrogram(new Float32Array(48000), 48000).data.every((v) => v === 0)).toBe(true);
    expect(computeSpectrogram(new Float32Array(0), 48000).frames).toBe(0);
  });

  test('a low sample rate leaves the bands above its Nyquist frequency empty', () => {
    const s = computeSpectrogram(tone(1000, 1, 16000), 16000);
    expect(s.data[50 * s.bands + s.bands - 1]).toBe(0);
    expect(Math.abs(loudestBand(s, 50) + 0.5 - spectrogramY(1000) * s.bands)).toBeLessThanOrEqual(1);
  });
});
