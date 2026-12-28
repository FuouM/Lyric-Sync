// src/transcribe/cqt.ts
// The constant-Q spectrogram that the chord model was trained on: a port of librosa's hybrid_cqt at 22050 Hz, a frame every 512 samples,
// 36 bands an octave from F#0, moved to the tuning of the song. No Node or Bun imports.
// Below about 2.2 kHz it is a real constant-Q transform, an octave at a time on audio that is halved in rate for each octave down. Above
// that the windows would be shorter than a frame, and the levels of a plain spectrogram are added up instead.
import { fft1024, HANN_WINDOW } from 'beatsync';
import { LEVELS_SIZE, spectrumLevels } from './fft.ts';

export const CQT_SAMPLE_RATE = 22050;
export const CQT_HOP = 512;
const BANDS_PER_OCTAVE = 36;
/** F#0, the lowest of the 288 bands of the whole transform. */
const LOWEST = 440 * 2 ** ((18 - 69) / 12);
const ALL_BANDS = 288;
/** The bands the model reads: 252 from C1. */
const FIRST_BAND = 18;
export const CQT_BANDS = 252;

/** Samples of a frame for the high bands, and for the low ones at their lower rates. A spectrum of 512 samples is every second bin of fft1024. */
const HIGH_SIZE = 1024;
const LOW_SIZE = 512;
const STEP = 2 ** (2 / BANDS_PER_OCTAVE);
/** Cycles in the window of a band. */
const Q = (STEP + 1) / (STEP - 1);

/**
 * How far the song is from A = 440 Hz, in bands (-0.5 to 0.5, steps of 0.01): the most common offset among the louder half of the
 * spectrum peaks from 150 to 4000 Hz. librosa's estimate_tuning.
 */
export function tuningOf(x: Float32Array): number {
  const window = Float32Array.from({ length: LEVELS_SIZE }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / LEVELS_SIZE));
  const level = new Float32Array(LEVELS_SIZE / 2);
  const hz = CQT_SAMPLE_RATE / LEVELS_SIZE;
  const [from, to] = [Math.ceil(150 / hz), Math.ceil(4000 / hz)];
  const pitches: number[] = [];
  const heights: number[] = [];
  for (let at = -LEVELS_SIZE / 2; at + LEVELS_SIZE / 2 <= x.length; at += CQT_HOP) {
    spectrumLevels(x, at, window, level);
    const least = 0.1 * level.reduce((m, v) => Math.max(m, v), 0);
    for (let k = from; k < to; k++) {
      const [below, v, above] = [level[k - 1]!, level[k]!, level[k + 1]!];
      if (v <= below || v < above || v <= least) continue;
      // The top of the parabola through the three levels.
      const [a, b] = [above + below - 2 * v, (above - below) / 2];
      const shift = Math.abs(b) < Math.abs(a) ? -b / a : 0;
      pitches.push((k + shift) * hz);
      heights.push(v + (b * shift) / 2);
    }
  }
  if (pitches.length === 0) return 0;
  const sorted = Float64Array.from(heights).sort();
  const mid = sorted.length >> 1;
  const median = sorted.length % 2 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
  const counts = new Array<number>(100).fill(0);
  pitches.forEach((f, i) => {
    if (heights[i]! < median) return;
    const bands = BANDS_PER_OCTAVE * Math.log2(f / 27.5);
    const offset = bands - Math.floor(bands);
    counts[Math.min(99, Math.floor((offset >= 0.5 ? offset - 0.5 : offset + 0.5) * 100))]!++;
  });
  return counts.indexOf(Math.max(...counts)) / 100 - 0.5;
}

/** What a band takes from a spectrum: weights of the bins from `first` on. */
interface Filter {
  first: number;
  re: Float32Array;
  im: Float32Array;
}

/** The filter of a band of `hz` at `rate`, for a spectrum of `size` samples: a windowed tone of Q cycles. The weakest bins, 1% of its sum, are left out. */
function filterOf(hz: number, rate: number, size: number, gain: number): Filter {
  const length = (Q * rate) / hz;
  const [from, to] = [Math.floor(-length / 2), Math.floor(length / 2)];
  const count = to - from;
  const re = new Float32Array(1024);
  const im = new Float32Array(1024);
  const window = Array.from({ length: count }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / count));
  const scale = (gain * length) / size / window.reduce((a, b) => a + b, 0);
  const left = (size - count) >> 1;
  window.forEach((w, i) => {
    const phase = (2 * Math.PI * (from + i) * hz) / rate;
    re[left + i] = scale * w * Math.cos(phase);
    im[left + i] = scale * w * Math.sin(phase);
  });
  fft1024(re, im);
  const bin = 1024 / size;
  const levels = Array.from({ length: size / 2 + 1 }, (_, k) => Math.hypot(re[bin * k]!, im[bin * k]!));
  const total = levels.reduce((a, b) => a + b, 0);
  let [least, sum] = [0, 0];
  for (const v of [...levels].sort((a, b) => a - b)) {
    sum += v;
    least = v;
    if (sum >= 0.01 * total) break;
  }
  const first = levels.findIndex((v) => v >= least);
  const last = levels.findLastIndex((v) => v >= least);
  const kept = (part: Float32Array): Float32Array => Float32Array.from({ length: last - first + 1 }, (_, i) => (levels[first + i]! >= least ? part[bin * (first + i)]! : 0));
  return { first, re: kept(re), im: kept(im) };
}

/** Half-band low-pass weights at 1, 3, 5, ... samples from the centre, which has 1/2: flat to 0.11 of the sample rate, nothing left from 0.39 on. */
const HALF_BAND = (() => {
  const reach = 24;
  const bessel = (v: number): number => {
    let [s, t] = [1, 1];
    for (let k = 1; k < 40; k++) s += t *= (v / (2 * k)) ** 2;
    return s;
  };
  return Float64Array.from({ length: reach / 2 }, (_, i) => {
    const d = 2 * i + 1;
    return ((bessel(10 * Math.sqrt(1 - (d / reach) ** 2)) / bessel(10)) * Math.sin((Math.PI * d) / 2)) / (Math.PI * d);
  });
})();

/** Every second sample of `x` after the low-pass, times the square root of 2 to keep the energy. */
function halved(x: Float32Array): Float32Array {
  const out = new Float32Array(Math.ceil(x.length / 2));
  for (let i = 0; i < out.length; i++) {
    let sum = x[2 * i]! / 2;
    for (let k = 0; k < HALF_BAND.length; k++) {
      const d = 2 * k + 1;
      sum += HALF_BAND[k]! * ((x[2 * i - d] ?? 0) + (x[2 * i + d] ?? 0));
    }
    out[i] = Math.SQRT2 * sum;
  }
  return out;
}

/** Mono audio at 22050 Hz as levels [frame][band], a frame centred on every 512th sample, 252 bands from C1. */
export function chordSpectrogram(x: Float32Array): Float32Array {
  const lowest = LOWEST * 2 ** (tuningOf(x) / BANDS_PER_OCTAVE);
  const hzOf = (band: number): number => lowest * 2 ** (band / BANDS_PER_OCTAVE);
  const frames = 1 + Math.floor(x.length / CQT_HOP);
  const out = new Float32Array(frames * CQT_BANDS);
  const re = new Float32Array(1024);
  const im = new Float32Array(1024);
  /** Runs `each` on the spectrum of every frame of `size` samples of `signal`. */
  const spectra = (signal: Float32Array, hop: number, size: number, window: Float32Array | null, each: (frame: number) => void): void => {
    for (let f = 0; f < frames; f++) {
      const at = f * hop - size / 2;
      re.fill(0);
      for (let i = 0; i < size; i++) re[i] = (signal[at + i] ?? 0) * (window ? window[i]! : 1);
      im.fill(0);
      fft1024(re, im);
      each(f);
    }
  };
  /** The bands from `from` to `to` (not included) that the model reads. */
  const wanted = (from: number, to: number): number[] => Array.from({ length: to - from }, (_, i) => from + i).filter((b) => b >= FIRST_BAND && b < FIRST_BAND + CQT_BANDS);

  // The bands whose window fits in 512 samples.
  let split = ALL_BANDS;
  while ((Q * CQT_SAMPLE_RATE) / hzOf(split - 1) <= 512) split--;
  const high = wanted(split, ALL_BANDS).map((band) => {
    const { first, re: a, im: b } = filterOf(hzOf(band), CQT_SAMPLE_RATE, HIGH_SIZE, 1 / Math.sqrt(HIGH_SIZE));
    return { band, first, weights: a.map((v, i) => Math.hypot(v, b[i]!)) };
  });
  const level = new Float32Array(HIGH_SIZE / 2 + 1);
  spectra(x, CQT_HOP, HIGH_SIZE, HANN_WINDOW, (f) => {
    for (let k = 0; k < level.length; k++) level[k] = Math.hypot(re[k]!, im[k]!);
    for (const { band, first, weights } of high) {
      let sum = 0;
      for (let i = 0; i < weights.length; i++) sum += weights[i]! * level[first + i]!;
      out[f * CQT_BANDS + band - FIRST_BAND] = sum;
    }
  });

  let [signal, rate, hop] = [x, CQT_SAMPLE_RATE, CQT_HOP];
  for (let top = split; top > 0; top -= BANDS_PER_OCTAVE) {
    [signal, rate, hop] = [halved(signal), rate / 2, hop / 2];
    // The gain makes a tone as loud in every octave: librosa divides by the root of the window's length at the first of these rates.
    const low = wanted(Math.max(0, top - BANDS_PER_OCTAVE), top).map((band) => {
      const own = CQT_SAMPLE_RATE / 2;
      return { band, ...filterOf(hzOf(band), rate, LOW_SIZE, Math.sqrt(own / rate) / Math.sqrt((Q * own) / hzOf(band))) };
    });
    spectra(signal, hop, LOW_SIZE, null, (f) => {
      for (const { band, first, re: a, im: b } of low) {
        let [sumRe, sumIm] = [0, 0];
        for (let i = 0; i < a.length; i++) {
          const k = 2 * (first + i);
          sumRe += a[i]! * re[k]! - b[i]! * im[k]!;
          sumIm += a[i]! * im[k]! + b[i]! * re[k]!;
        }
        out[f * CQT_BANDS + band - FIRST_BAND] = Math.hypot(sumRe, sumIm);
      }
    });
  }
  return out;
}
