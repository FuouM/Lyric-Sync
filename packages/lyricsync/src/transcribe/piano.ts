// src/transcribe/piano.ts
// Piano notes and pedals with Transkun (https://github.com/Yujia-Yan/Transkun, MIT). A port of its transcribe(): windows of 16 s every
// 8 s, each read from where the last finished note of the track ended, and a note cut by the end of a window joined with its rest.
import type { InferenceDevice } from 'beatsync';
import type { StereoAudio } from './audio.ts';
import { openNoteModel } from './model.ts';
import { continuousBernoulliMean } from './semi-crf.ts';
import type { PedalSpan, TranscribedNote } from './types.ts';

export const PIANO_SAMPLE_RATE = 44100;
const HOP = 1024;
const WINDOW = 16 * PIANO_SAMPLE_RATE;
const PAD = 8 * PIANO_SAMPLE_RATE;
const STEP = Math.ceil((8 * PIANO_SAMPLE_RATE) / HOP) * HOP;
const LAST_FRAME = Math.round(WINDOW / HOP);
/** Tracks 0 and 1 are the pedals (MIDI controllers 64 and 67), then the keys 21..108. */
const PEDALS = ['sustain', 'soft'] as const;
const TRACKS = PEDALS.length + 88;

interface Event {
  track: number;
  start: number;
  end: number;
  velocity: number;
  hasOffset: boolean;
}

export async function transcribePiano(audio: StereoAudio, device: InferenceDevice = 'gpu', onProgress?: (done: number, total: number) => void): Promise<{ notes: TranscribedNote[]; pedals: PedalSpan[] }> {
  if (audio.sampleRate !== PIANO_SAMPLE_RATE) throw new Error(`transcribePiano needs ${PIANO_SAMPLE_RATE} Hz audio, got ${audio.sampleRate}.`);
  const model = await openNoteModel('transkun', device);
  const total = audio.left.length + 2 * PAD;
  const windows = Math.ceil(total / STEP);
  let starts = new Array<number>(TRACKS).fill(Math.floor(PAD / HOP));
  const byTrack: Event[][] = Array.from({ length: TRACKS }, () => []);
  for (let w = 0; w < windows; w++) {
    const at = w * STEP - PAD; // sample of the song at the start of the window
    const window = new Float32Array(2 * WINDOW);
    for (const [side, x] of [audio.left, audio.right].entries()) window.set(x.subarray(Math.max(0, at), Math.max(0, at + WINDOW)), side * WINDOW + Math.max(0, -at));
    // A silent window has no notes (its normalization would blow up rounding noise), and no open note goes on through it.
    const { intervals, attributes } = window.some((v) => v !== 0) ? await model.run(window, starts) : { intervals: byTrack.map(() => []), attributes: {} };
    let row = 0;
    starts = intervals.map((list, track) => {
      const events = byTrack[track]!;
      let lastEnd = 0;
      let closed = 0;
      for (const [b, e] of list) {
        const velocities = attributes.velocity!.subarray(row * 128, (row + 1) * 128);
        const [beginShift, endShift, beginLogit, endLogit] = attributes.bounds!.subarray(row * 4, (row + 1) * 4) as unknown as [number, number, number, number];
        row++;
        const shift = (logit: number): number => Math.min(0.5, Math.max(-0.5, (continuousBernoulliMean(logit) - 0.5) / 0.99));
        // Whether a note at the very edge of the window begins (ends) there or goes on is the model's own answer.
        const hasOnset = b > 0 || beginLogit > 0;
        const hasOffset = e < LAST_FRAME || endLogit > 0;
        const from = Math.max(((b + shift(beginShift)) * HOP) / PIANO_SAMPLE_RATE, lastEnd);
        const to = Math.max(((e + shift(endShift)) * HOP) / PIANO_SAMPLE_RATE, from + 1e-8);
        lastEnd = to;
        if (hasOffset) closed = e;
        const start = Math.max(0, from + at / PIANO_SAMPLE_RATE);
        const event: Event = { track, start, end: Math.max(start, to + at / PIANO_SAMPLE_RATE), velocity: velocities.indexOf(Math.max(...velocities)), hasOffset };
        const last = events.at(-1);
        if (last && event.start < last.end) {
          if (hasOnset) events[events.length - 1] = event;
          else {
            last.hasOffset = hasOffset;
            last.end = Math.max(last.end, event.end);
          }
        } else if (hasOnset) events.push(event);
      }
      return Math.max(0, closed - STEP / HOP);
    });
    onProgress?.(w + 1, windows);
  }
  await model.release();

  const notes: TranscribedNote[] = [];
  const pedals: PedalSpan[] = [];
  const duration = audio.left.length / PIANO_SAMPLE_RATE;
  byTrack.forEach((events, track) => {
    const last = events.at(-1);
    if (last) last.hasOffset = true;
    const done = events.filter((e) => e.hasOffset);
    done.forEach((e, k) => {
      const end = Math.min(e.end, done[k + 1]?.start ?? duration, duration);
      if (end <= e.start) return;
      if (track < PEDALS.length) pedals.push({ pedal: PEDALS[track]!, start: e.start, end });
      else notes.push({ start: e.start, end, pitch: 21 + track - PEDALS.length, velocity: e.velocity / 127 });
    });
  });
  return { notes: notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch), pedals: pedals.sort((a, b) => a.start - b.start) };
}
