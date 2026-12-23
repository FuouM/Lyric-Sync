// src/transcribe/bass.ts
// Bass notes with tsumugi's bass_v2 model (https://github.com/anime-song/tsumugi, MIT). A port of its V1 windowed decoding: windows of
// 8 s every 4 s, each read from where the last finished note of the pitch ended, and overlapping pieces of one note joined.
import type { InferenceDevice } from 'beatsync';
import { levelBetween, monoOf, velocities, type StereoAudio } from './audio.ts';
import { openNoteModel } from './model.ts';
import { continuousBernoulliMean } from './semi-crf.ts';
import type { TranscribedNote } from './types.ts';

export const BASS_SAMPLE_RATE = 22050;
const HOP = 512;
const WINDOW = 8 * BASS_SAMPLE_RATE;
const STRIDE = WINDOW / 2;
const PITCHES = 88;
const LOWEST = 21;
/** Two starts of one pitch closer than this are one note. */
const SAME_ONSET = Math.round(0.05 * BASS_SAMPLE_RATE);
/** Windows below this level (-72 dBFS) are skipped. */
const SILENCE = 10 ** (-72 / 20);
/** A note's velocity is its level over its first 80 ms: the model gives none. */
const ATTACK_SECONDS = 0.08;

/** A piece of a note as one window heard it, in samples. */
export interface NotePiece {
  start: number;
  end: number;
  hasOnset: boolean;
  hasOffset: boolean;
}

/** Joins the pieces of one pitch: a piece without its own start goes on from the note before it, and two starts within 50 ms are one note. */
export function joinPieces(pieces: readonly NotePiece[]): NotePiece[] {
  const out: NotePiece[] = [];
  for (const piece of [...pieces].sort((a, b) => a.start - b.start || a.end - b.end)) {
    const last = out.at(-1);
    const goesOn = last !== undefined && !piece.hasOnset && piece.start <= last.end + HOP;
    if (last && (goesOn || piece.start - last.start <= SAME_ONSET)) {
      last.end = Math.max(last.end, piece.end);
      last.hasOnset ||= piece.hasOnset;
      last.hasOffset = goesOn ? piece.hasOffset : last.hasOffset || piece.hasOffset;
    } else out.push({ ...piece });
  }
  return out;
}

export async function transcribeBass(audio: StereoAudio, device: InferenceDevice = 'gpu', onProgress?: (done: number, total: number) => void): Promise<TranscribedNote[]> {
  if (audio.sampleRate !== BASS_SAMPLE_RATE) throw new Error(`transcribeBass needs ${BASS_SAMPLE_RATE} Hz audio, got ${audio.sampleRate}.`);
  const samples = audio.left.length;
  const windowStarts: number[] = [];
  for (let s = 0; s + WINDOW <= samples; s += STRIDE) windowStarts.push(s);
  if (samples > 0 && (windowStarts.length === 0 || windowStarts.at(-1)! + WINDOW < samples)) windowStarts.push(Math.max(0, samples - WINDOW));

  const mono = monoOf(audio);
  const model = await openNoteModel('tsumugi-bass', device);
  const closed = new Array<number>(PITCHES).fill(0); // frame of the song where the last finished note of each pitch ended
  const pieces: NotePiece[][] = Array.from({ length: PITCHES }, () => []);
  for (const [w, at] of windowStarts.entries()) {
    const valid = Math.min(WINDOW, samples - at);
    if (levelBetween(mono, BASS_SAMPLE_RATE, at / BASS_SAMPLE_RATE, (at + valid) / BASS_SAMPLE_RATE) * Math.sqrt(valid / WINDOW) >= SILENCE) {
      const window = new Float32Array(2 * WINDOW);
      window.set(audio.left.subarray(at, at + WINDOW), 0);
      window.set(audio.right.subarray(at, at + WINDOW), WINDOW);
      const frames = Math.ceil(valid / HOP);
      const atFrame = Math.round(at / HOP);
      const { intervals, attributes } = await model.run(window, closed.map((f) => Math.max(0, Math.min(f - atFrame, frames - 1))), frames);
      let row = 0;
      intervals.forEach((list, p) => {
        for (const [b, e] of list) {
          const [onsetLogit, offsetLogit, beginShift, endShift] = attributes.bounds!.subarray(row * 4, (row + 1) * 4) as unknown as [number, number, number, number];
          row++;
          const shift = (logit: number): number => Math.min(1, Math.max(0, (continuousBernoulliMean(logit) - 0.005) / 0.99));
          const hasOffset = offsetLogit > 0;
          if (hasOffset) closed[p] = atFrame + e;
          const start = Math.min(at + Math.round((b + shift(beginShift)) * HOP), samples);
          const end = Math.max(start + 1, Math.min(at + Math.min(valid, Math.round((e + shift(endShift)) * HOP)), samples));
          if (start < at + valid) pieces[p]!.push({ start, end, hasOnset: onsetLogit > 0, hasOffset });
        }
      });
    }
    onProgress?.(w + 1, windowStarts.length);
  }
  await model.release();

  const notes = pieces.flatMap((list, p) => {
    if (list.length > 0) list.at(-1)!.hasOffset = true;
    return joinPieces(list)
      .filter((n) => n.hasOffset)
      .map((n) => ({ start: n.start / BASS_SAMPLE_RATE, end: n.end / BASS_SAMPLE_RATE, pitch: LOWEST + p, velocity: 0 }));
  });
  notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
  const loud = velocities(notes.map((n) => levelBetween(mono, BASS_SAMPLE_RATE, n.start, Math.min(n.end, n.start + ATTACK_SECONDS))));
  notes.forEach((n, i) => (n.velocity = loud[i]!));
  return notes;
}
