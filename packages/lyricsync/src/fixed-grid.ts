// src/fixed-grid.ts
// The beat grid of a song with one constant tempo (prompt.yaml `grid: fixed`): no beat tracker, no audio model. The grid itself is
// beatsync's exactBeatGrid (beat k at firstDownbeat + k * 60 / bpm, pickup beats included). The bars are 4/4, or follow the
// `time_signatures` of prompt.yaml.
import { exactBeatGrid } from 'beatsync';
import type { Midi } from './formats/midi.ts';
import type { BeatsDocument } from './workspace/session.ts';

/** From bar `bar` (1-based) on, a bar has `beats` beats of the grid (quarter notes). */
export interface MeterChange {
  bar: number;
  beats: number;
}

/**
 * The meter changes of a MIDI (or VSQ) file, with bar 1 at tick 0. 4/4 from bar 1 is not listed. Throws on a change inside a bar and
 * on a bar that is not a whole number of quarter notes (7/8).
 */
export function midiMeter(midi: Midi): MeterChange[] {
  const meter: MeterChange[] = [];
  let tick = 0;
  let bar = 1;
  let beats = 4;
  for (const s of midi.timeSignatures) {
    const bars = (s.tick - tick) / (beats * midi.division);
    if (!Number.isInteger(bars)) throw new Error(`The time signature ${s.numerator}/${s.denominator} at tick ${s.tick} is not at the start of a bar.`);
    tick = s.tick;
    bar += bars;
    const next = (s.numerator * 4) / s.denominator;
    if (!Number.isInteger(next) || next < 1) throw new Error(`Bar ${bar} is ${s.numerator}/${s.denominator}: a bar must be a whole number of quarter notes.`);
    if (next === beats) continue;
    beats = next;
    // Of several signatures at the same tick the last one counts.
    if (meter.at(-1)?.bar === bar) meter.pop();
    if (beats !== (meter.at(-1)?.beats ?? 4)) meter.push({ bar, beats });
  }
  return meter;
}

/**
 * The fixed grid of a song `duration` seconds long. `firstDownbeat` is the time of bar 1 (seconds, 0 or more). `meter` is sorted by
 * bar; the bars before its first change are 4/4, and the pickup bars before bar 1 are as long as bar 1. Throws on a tempo that is
 * not positive, a negative first downbeat, or a duration that is not positive.
 */
export function fixedBeatGrid(bpm: number, firstDownbeat: number, duration: number, meter: readonly MeterChange[] = []): BeatsDocument {
  if (!(bpm > 0) || !Number.isFinite(bpm)) throw new Error(`grid: fixed needs a positive nearest_bpm (got ${bpm}).`);
  if (!(firstDownbeat >= 0) || !Number.isFinite(firstDownbeat)) throw new Error(`grid: fixed needs first_downbeat_s of 0 or more (got ${firstDownbeat}).`);
  if (!(duration > 0) || !Number.isFinite(duration)) throw new Error(`grid: fixed needs a song duration above 0 (got ${duration}).`);
  const { beats, beatPeriod } = exactBeatGrid(bpm, firstDownbeat, duration);
  const bar1 = Math.floor(firstDownbeat / beatPeriod + 1e-9);
  let beatsInBar = meter[0]?.bar === 1 ? meter[0].beats : 4;
  const downbeats: number[] = [];
  for (let i = bar1 % beatsInBar; i < bar1 && i < beats.length; i += beatsInBar) downbeats.push(beats[i]!);
  let next = 0;
  for (let i = bar1, bar = 1; i < beats.length; i += beatsInBar, bar++) {
    if (meter[next]?.bar === bar) beatsInBar = meter[next++]!.beats;
    downbeats.push(beats[i]!);
  }
  return { v: 1, model: 'fixed', duration: Number(duration.toFixed(3)), bpm, beat_period: beatPeriod, beats, downbeats };
}
