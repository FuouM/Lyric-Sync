// src/transcribe/fft.ts
// The spectrum levels of 2048 real samples, for the spectrograms of ADTOF and of the chord model's tuning. No Node or Bun imports.
import { fft1024 } from 'beatsync';

export const LEVELS_SIZE = 2048;
const HALF = LEVELS_SIZE / 2;
const [COS, SIN] = [Math.cos, Math.sin].map((f) => Float64Array.from({ length: HALF }, (_, k) => f((2 * Math.PI * k) / LEVELS_SIZE))) as [Float64Array, Float64Array];
const re = new Float32Array(HALF);
const im = new Float32Array(HALF);

/** |FFT| of `x[at .. at + 2048)` times `window`, bins 0 to 1023, into `level`. Samples outside `x` are 0. */
export function spectrumLevels(x: Float32Array, at: number, window: Float32Array, level: Float32Array): void {
  // The FFT of 2048 real samples from one of 1024 complex ones: the even samples are its real part, the odd ones its imaginary part.
  for (let k = 0; k < HALF; k++) {
    re[k] = (x[at + 2 * k] ?? 0) * window[2 * k]!;
    im[k] = (x[at + 2 * k + 1] ?? 0) * window[2 * k + 1]!;
  }
  fft1024(re, im);
  for (let k = 0; k < HALF; k++) {
    const m = (HALF - k) % HALF;
    const [evenRe, evenIm] = [(re[k]! + re[m]!) / 2, (im[k]! - im[m]!) / 2];
    const [oddRe, oddIm] = [(im[k]! + im[m]!) / 2, (re[m]! - re[k]!) / 2];
    level[k] = Math.hypot(evenRe + oddRe * COS[k]! + oddIm * SIN[k]!, evenIm + oddIm * COS[k]! - oddRe * SIN[k]!);
  }
}
