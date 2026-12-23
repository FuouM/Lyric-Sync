// src/transcribe/audio.ts
// Stereo loading for the note models, and levels of the notes of a stem.
import * as fs from 'node:fs';
import * as path from 'node:path';
import { spawnSync } from 'node:child_process';
import { parseWav, resampleBandLimited } from '../audio/audio.ts';

export interface StereoAudio {
  left: Float32Array;
  right: Float32Array;
  sampleRate: number;
}

function decode(file: string): StereoAudio {
  const resolved = path.resolve(file);
  if (!fs.existsSync(resolved)) throw new Error(`Audio file not found: ${resolved}`);
  let samples: Float32Array;
  let channels = 2;
  let sampleRate = 44100;
  if (path.extname(resolved).toLowerCase() === '.wav') {
    ({ samples, channels, sampleRate } = parseWav(fs.readFileSync(resolved)));
  } else {
    const r = spawnSync('ffmpeg', ['-v', 'error', '-i', resolved, '-ac', '2', '-ar', String(sampleRate), '-f', 'f32le', '-'], { maxBuffer: 1024 * 1024 * 1024 });
    if (r.error) throw new Error(`Decoding ${path.extname(resolved)} files needs ffmpeg on PATH, which could not be run (${r.error.message}). Install ffmpeg or provide a WAV file.`);
    if (r.status !== 0 || r.stdout.length === 0) throw new Error(`ffmpeg could not decode ${resolved}: ${r.stderr.toString().trim() || `exit code ${String(r.status)}`}`);
    samples = new Float32Array(r.stdout.length >> 2);
    new Uint8Array(samples.buffer).set(r.stdout.subarray(0, samples.byteLength));
  }
  const frames = Math.floor(samples.length / channels);
  const channel = (c: number): Float32Array => {
    const out = new Float32Array(frames);
    for (let i = 0; i < frames; i++) out[i] = samples[i * channels + c]!;
    return out;
  };
  const left = channel(0);
  return { left, right: channels > 1 ? channel(1) : left, sampleRate };
}

/** The files added together as stereo at `sampleRate` (band-limited resampling). A mono file goes to both sides; channels past two are left out. */
export function loadStereo(files: readonly string[], sampleRate: number): StereoAudio {
  if (files.length === 0) throw new Error('No audio file given.');
  const parts = files.map((f) => {
    const a = decode(f);
    const left = resampleBandLimited(a.left, a.sampleRate, sampleRate);
    return { left, right: a.right === a.left ? left : resampleBandLimited(a.right, a.sampleRate, sampleRate) };
  });
  if (parts.length === 1) return { ...parts[0]!, sampleRate };
  const sum = (key: 'left' | 'right'): Float32Array => {
    const out = new Float32Array(Math.max(...parts.map((p) => p[key].length)));
    for (const p of parts) p[key].forEach((v, i) => (out[i] = out[i]! + v));
    return out;
  };
  return { left: sum('left'), right: sum('right'), sampleRate };
}

/** Mean of the two sides. */
export function monoOf(audio: StereoAudio): Float32Array {
  return audio.left === audio.right ? audio.left : audio.left.map((v, i) => (v + audio.right[i]!) / 2);
}

/** RMS level of `samples` between two times in seconds. */
export function levelBetween(samples: Float32Array, sampleRate: number, from: number, to: number): number {
  const a = Math.max(0, Math.round(from * sampleRate));
  const b = Math.min(samples.length, Math.max(a + 1, Math.round(to * sampleRate)));
  let sum = 0;
  for (let i = a; i < b; i++) sum += samples[i]! ** 2;
  return b > a ? Math.sqrt(sum / (b - a)) : 0;
}

/** Levels as MIDI-like velocities 0..1: relative to the loudest one, 40 dB below it is 0. */
export function velocities(levels: readonly number[]): number[] {
  const top = levels.reduce((m, v) => Math.max(m, v), 0);
  return levels.map((v) => (v > 0 ? Math.max(0, 1 + (20 * Math.log10(v / top)) / 40) : 0));
}
