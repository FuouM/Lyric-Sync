// src/formats/midi-write.ts
// Writes a Standard MIDI file (format 1) from notes in seconds. The tempo map follows the song's beats, so the notes sit where they are in
// the song (within one tick) and also on the bars of a DAW. The file starts at 0 s of the song.
// No Node or Bun imports.
import { beatTime } from '../beat-grid.ts';

export const MIDI_WRITE_DIVISION = 480;

export interface MidiOutNote {
  /** Seconds. */
  start: number;
  end: number;
  pitch: number;
  /** 0..1. */
  velocity: number;
  /** Written as a lyric event at the start of the note. */
  lyric?: string;
}

export interface MidiOutControl {
  time: number;
  controller: number;
  value: number;
}

export interface MidiOutTrack {
  name: string;
  /** Channel 0..15 (9 = drums). */
  channel: number;
  /** General MIDI program 0..127; not used on the drum channel. */
  program?: number;
  notes: readonly MidiOutNote[];
  controls?: readonly MidiOutControl[];
}

export interface MidiOutGrid {
  /** Beat times in seconds. */
  beats: readonly number[];
  /** Times of the first beat of each bar (a subset of `beats`). */
  downbeats: readonly number[];
}

interface Event {
  tick: number;
  /** Order at one tick: meta and program first, then note offs, controls, note ons. */
  order: number;
  bytes: number[];
}

const vlq = (value: number): number[] => {
  const out = [value & 0x7f];
  for (let v = Math.floor(value / 128); v > 0; v = Math.floor(v / 128)) out.unshift((v & 0x7f) | 0x80);
  return out;
};
const u32 = (v: number): number[] => [(v >>> 24) & 255, (v >>> 16) & 255, (v >>> 8) & 255, v & 255];
const meta = (type: number, bytes: ArrayLike<number>): number[] => [0xff, type, ...vlq(bytes.length), ...Array.from(bytes)];
const text = (type: number, s: string): number[] => meta(type, new TextEncoder().encode(s));

function trackChunk(events: Event[]): number[] {
  events.sort((a, b) => a.tick - b.tick || a.order - b.order);
  const body: number[] = [];
  let tick = 0;
  for (const e of events) {
    for (const v of vlq(e.tick - tick)) body.push(v);
    for (const v of e.bytes) body.push(v);
    tick = e.tick;
  }
  body.push(0, 0xff, 0x2f, 0);
  return [...'MTrk'].map((c) => c.charCodeAt(0)).concat(u32(body.length), body);
}

/** Where each beat of the file is in seconds (beat 0 = tick 0 = 0 s), and the bar lengths. */
function fileBeats(grid: MidiOutGrid | null, until: number): { times: number[]; bars: Array<{ beat: number; beats: number }> } {
  const src = grid?.beats ?? [];
  if (src.length < 2) {
    const times = [0];
    while (times.at(-1)! < until) times.push(times.length * 0.5);
    if (times.length < 2) times.push(0.5);
    return { times, bars: [{ beat: 0, beats: 4 }] };
  }
  const period = src[1]! - src[0]!;
  // The beats before the first one go down to 0 s. A first beat within a quarter beat of 0 s counts as 0 s itself: its bar line is off by
  // that much, and every time stays right. (A beat that short would need a tempo that programs do not accept.)
  const lead = src[0]! < period / 4 ? 0 : Math.max(1, Math.round(src[0]! / period));
  const times: number[] = [];
  for (let k = 0; k < lead; k++) times.push((src[0]! * k) / lead);
  times.push(...src);
  times[0] = 0;
  while (times.at(-1)! < until) times.push(beatTime(src, times.length - lead));
  const downs = grid!.downbeats
    .map((d) => lead + src.findIndex((b) => Math.abs(b - d) < 1e-3))
    .filter((k) => k >= lead);
  const bars: Array<{ beat: number; beats: number }> = [];
  if (downs.length === 0) bars.push({ beat: 0, beats: 4 });
  // The beats before bar 1 are a bar of their own.
  else if (downs[0]! > 0) bars.push({ beat: 0, beats: downs[0]! });
  let beats = 4;
  downs.forEach((beat, i) => {
    beats = (downs[i + 1] ?? beat + beats) - beat; // the last bar is as long as the one before it
    if (bars.at(-1)?.beats !== beats) bars.push({ beat, beats });
  });
  return { times, bars };
}

/** The bytes of the MIDI file. `grid` null: 120 BPM. */
export function writeMidi(tracks: readonly MidiOutTrack[], grid: MidiOutGrid | null = null): Uint8Array {
  const D = MIDI_WRITE_DIVISION;
  const until = tracks.reduce((m, t) => Math.max(t.notes.reduce((n, x) => Math.max(n, x.end), m), ...(t.controls ?? []).map((c) => c.time)), 0);
  const { times, bars } = fileBeats(grid, until);

  // The tempo of each beat in whole microseconds. The rounding error is carried on, so it never adds up over the song.
  const conductor: Event[] = [];
  const clock = [0]; // seconds at each beat as a player of the file counts them
  let last = 0;
  for (let k = 0; k + 1 < times.length; k++) {
    const us = Math.min(0xffffff, Math.max(1, Math.round((times[k + 1]! - clock[k]!) * 1e6)));
    // A steady beat differs only by rounding: one tempo event, not one per beat.
    const keep = last > 0 && Math.abs(us - last) <= 2;
    if (!keep) {
      conductor.push({ tick: k * D, order: 1, bytes: meta(0x51, [(us >> 16) & 255, (us >> 8) & 255, us & 255]) });
      last = us;
    }
    clock.push(clock[k]! + last / 1e6);
  }
  for (const b of bars) conductor.push({ tick: b.beat * D, order: 0, bytes: meta(0x58, [Math.min(255, b.beats), 2, 24, 8]) });

  const tickOf = (t: number): number => {
    let lo = 0;
    let hi = clock.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (clock[mid]! <= t) lo = mid;
      else hi = mid;
    }
    return Math.max(0, Math.round((lo + (t - clock[lo]!) / (clock[lo + 1]! - clock[lo]!)) * D));
  };

  const chunks = tracks.map((t) => {
    const ch = t.channel & 15;
    const events: Event[] = [{ tick: 0, order: 0, bytes: text(0x03, t.name) }];
    if (t.program !== undefined && ch !== 9) events.push({ tick: 0, order: 0, bytes: [0xc0 | ch, t.program & 127] });
    for (const c of t.controls ?? []) events.push({ tick: tickOf(c.time), order: 2, bytes: [0xb0 | ch, c.controller & 127, c.value & 127] });
    const open = new Map<number, { start: number; off: Event }>();
    for (const n of [...t.notes].sort((a, b) => a.start - b.start)) {
      const start = tickOf(n.start);
      const end = Math.max(start + 1, tickOf(n.end));
      // One key cannot sound twice on a channel: a note that starts under an older one of its key ends that one.
      const before = open.get(n.pitch);
      if (before && before.start === start) {
        before.off.tick = Math.max(before.off.tick, end);
        continue;
      }
      if (before && before.off.tick > start) before.off.tick = start;
      const off: Event = { tick: end, order: 1, bytes: [0x80 | ch, n.pitch & 127, 0] };
      open.set(n.pitch, { start, off });
      if (n.lyric !== undefined) events.push({ tick: start, order: 2, bytes: text(0x05, n.lyric) });
      events.push(off, { tick: start, order: 3, bytes: [0x90 | ch, n.pitch & 127, Math.min(127, Math.max(1, Math.round(n.velocity * 127)))] });
    }
    return trackChunk(events);
  });
  const all = [trackChunk(conductor), ...chunks];
  const head = [...'MThd'].map((c) => c.charCodeAt(0)).concat(u32(6), [0, 1, all.length >> 8, all.length & 255, D >> 8, D & 255]);
  return Uint8Array.from([head, ...all].flat());
}
