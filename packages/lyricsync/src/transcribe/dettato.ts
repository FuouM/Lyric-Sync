// src/transcribe/dettato.ts
// The notes of the "other" stem (guitars, synths, strings, ...), read by dettato (https://github.com/kobimusic/dettato). It is a Python
// program that the user installs, not an ONNX file of models.json: this module runs its command line and reads the MIDI file it writes.
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { spawn } from 'node:child_process';
import type { InferenceDevice } from 'beatsync';
import { midiTickToSeconds, midiTrackName, parseMidi } from '../formats/midi.ts';
import { monoOf, type StereoAudio } from './audio.ts';
import type { OtherNote, OtherTrack } from './types.ts';

/**
 * Sample rate of the file given to dettato. Its note models work at 16 kHz. It skips its drum model below 40 kHz, and hits in this stem
 * are only the bleed of a drum stem that `transcribe` reads on its own.
 */
export const DETTATO_SAMPLE_RATE = 32000;

export interface DettatoOptions {
  /** The program (default `dettato`, looked up on PATH). */
  command?: string;
  device?: InferenceDevice;
  onProgress?: (message: string) => void;
}

/** A 32-bit float WAV with one channel: stems added together may pass 1.0. */
function floatWav(samples: Float32Array, sampleRate: number): Uint8Array {
  const out = new Uint8Array(44 + samples.length * 4);
  const view = new DataView(out.buffer);
  const tag = (at: number, s: string): void => [...s].forEach((c, i) => (out[at + i] = c.charCodeAt(0)));
  tag(0, 'RIFF');
  view.setUint32(4, out.length - 8, true);
  tag(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 3, true); // IEEE float
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 4, true);
  view.setUint16(32, 4, true);
  view.setUint16(34, 32, true);
  tag(36, 'data');
  view.setUint32(40, samples.length * 4, true);
  samples.forEach((v, i) => view.setFloat32(44 + i * 4, v, true));
  return out;
}

/** The pitched tracks of a MIDI file that dettato wrote: a track per instrument, with its name and General MIDI program. */
export function dettatoNotes(bytes: Uint8Array): { tracks: OtherTrack[]; notes: OtherNote[] } {
  const midi = parseMidi(bytes);
  const played = midi.tracks.filter((t) => t.notes.some((n) => !n.drum));
  return {
    tracks: played.map((t) => ({ name: midiTrackName(t) || 'unknown', program: t.programs[0]?.program ?? 0 })),
    notes: played
      .flatMap((t, track) => t.notes.filter((n) => !n.drum).map((n) => ({ track, start: midiTickToSeconds(midi, n.tick), end: midiTickToSeconds(midi, n.endTick), pitch: n.pitch, velocity: n.velocity / 127 })))
      .sort((a, b) => a.start - b.start || a.track - b.track || a.pitch - b.pitch),
  };
}

/** Runs the program and gives each line of its output to `onLine`. Throws with the end of its output when it fails. */
function run(command: string, args: readonly string[], onLine: (line: string) => void): Promise<void> {
  return new Promise((resolve, reject) => {
    // Python writes a pipe in the code page of the system, which cannot hold every file name.
    const child = spawn(command, args, { stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, PYTHONUTF8: '1' } });
    let out = '';
    let errors = '';
    let line = '';
    child.stdout.setEncoding('utf8').on('data', (text: string) => {
      out += text;
      const lines = (line + text).split(/\r?\n/);
      line = lines.pop()!;
      for (const l of lines) if (l.trim() !== '') onLine(l);
    });
    child.stderr.setEncoding('utf8').on('data', (text: string) => (errors += text));
    child.on('error', (e: NodeJS.ErrnoException) => {
      reject(new Error(e.code === 'ENOENT' ? `The "other" stem needs dettato, and "${command}" was not found. Install it (docs/transcribe.md) or give its path with --dettato.` : `dettato could not be run (${command}): ${e.message}`));
    });
    child.on('close', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`dettato failed (exit code ${String(code)}):\n${`${out}${errors}`.trim().split(/[\r\n]+/).slice(-12).join('\n')}`));
    });
  });
}

/** The notes of a stem without a program of its own, by instrument. The names are guesses, and `velocity` is how sure dettato is. */
export async function transcribeOther(audio: StereoAudio, options: DettatoOptions = {}): Promise<{ tracks: OtherTrack[]; notes: OtherNote[] }> {
  const { command = 'dettato', device = 'gpu', onProgress } = options;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lyricsync-dettato-'));
  try {
    const wav = path.join(dir, 'other.wav');
    fs.writeFileSync(wav, floatWav(monoOf(audio), audio.sampleRate));
    // Without --device it takes the GPU when its PyTorch can use one.
    await run(command, [wav, '-o', dir, ...(device === 'cpu' ? ['--device', 'cpu'] : [])], (l) => onProgress?.(`other: ${l}`));
    const file = path.join(dir, 'other.mid');
    if (!fs.existsSync(file)) throw new Error(`dettato (${command}) wrote no MIDI file.`);
    return dettatoNotes(new Uint8Array(fs.readFileSync(file)));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}
