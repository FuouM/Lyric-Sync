// packages/lyricsync/tests/unit/fixed-grid.test.ts
import { describe, expect, test } from 'bun:test';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { fixedBeatGrid, midiMeter } from '../../src/fixed-grid.ts';
import { parseMidi } from '../../src/formats/midi.ts';
import { writeFixedGrid } from '../../src/grid-song.ts';
import { readSongPrompt, withBeatMap, withGridMode, withTimeSignatures } from '../../src/song-folder.ts';
import { wavBytes } from '../helpers/wav.ts';

/** A MIDI file (480 ticks per quarter note) with time signatures [ticks after the one before, numerator, log2 of the denominator]. */
function signatureMidi(...signatures: Array<[delta: number, numerator: number, log2: number]>): Uint8Array {
  const track = signatures.flatMap(([d, n, l]) => [(d >> 14) | 0x80, ((d >> 7) & 0x7f) | 0x80, d & 0x7f, 0xff, 0x58, 4, n, l, 24, 8]);
  const body = [...track, 0, 0xff, 0x2f, 0];
  return new Uint8Array([0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 1, 0xe0, 0x4d, 0x54, 0x72, 0x6b, 0, 0, body.length >> 8, body.length & 255, ...body]);
}

describe('time signatures', () => {
  test('a single 2/4 bar shifts the bars after it by two beats; the beats stay', () => {
    const g = fixedBeatGrid(60, 0, 15, [{ bar: 2, beats: 2 }, { bar: 3, beats: 4 }]);
    expect(g.downbeats).toEqual([0, 4, 6, 10, 14]);
    expect(g.beats).toEqual(fixedBeatGrid(60, 0, 15).beats);
  });

  test('pickup bars are as long as bar 1', () => {
    expect(fixedBeatGrid(60, 7, 14, [{ bar: 1, beats: 3 }]).downbeats).toEqual([1, 4, 7, 10, 13]);
  });

  test('midiMeter counts bars over the changes and leaves out what changes nothing', () => {
    expect(midiMeter(parseMidi(signatureMidi([0, 4, 2], [1920 * 2, 2, 2], [960, 4, 2], [1920, 4, 2], [1920, 6, 3])))).toEqual([
      { bar: 3, beats: 2 },
      { bar: 4, beats: 4 },
      { bar: 6, beats: 3 },
    ]);
    expect(midiMeter(parseMidi(signatureMidi()))).toEqual([]);
    expect(midiMeter(parseMidi(signatureMidi([0, 3, 2], [0, 4, 2])))).toEqual([]);
  });

  test('a change inside a bar and a 7/8 bar are errors', () => {
    expect(() => midiMeter(parseMidi(signatureMidi([480, 2, 2])))).toThrow('not at the start of a bar');
    expect(() => midiMeter(parseMidi(signatureMidi([0, 7, 3])))).toThrow('whole number of quarter notes');
  });

  test('withTimeSignatures replaces and removes its block; a new tempo or grid mode keeps it', () => {
    const prompt = 'nearest_bpm: 60\r\ngrid: fixed\r\nfirst_downbeat_s: 0\r\nfiles:\r\n  song: mix.wav\r\n';
    const set = withTimeSignatures(prompt, [{ bar: 2, beats: 2 }]);
    expect(set).toBe('nearest_bpm: 60\r\ngrid: fixed\r\ntime_signatures:\r\n  - bar: 2\r\n    beats: 2\r\nfirst_downbeat_s: 0\r\nfiles:\r\n  song: mix.wav\r\n');
    expect(withTimeSignatures(withTimeSignatures(prompt, [{ bar: 9, beats: 3 }]), [{ bar: 2, beats: 2 }])).toBe(set);
    expect(withTimeSignatures(set, [])).toBe(prompt);
    const refit = Bun.YAML.parse(withGridMode(withBeatMap(set, 90, [], []), 'fixed'));
    expect(refit).toMatchObject({ nearest_bpm: 90, time_signatures: [{ bar: 2, beats: 2 }], files: { song: 'mix.wav' } });
  });
});

describe('fixedBeatGrid', () => {
  test('135 BPM from 0 s: beat 384 ends the 170.667 s song, every 4th beat is a downbeat', () => {
    const g = fixedBeatGrid(135, 0, 170.667);
    expect(g.model).toBe('fixed');
    expect(g.beats).toHaveLength(385);
    expect(g.downbeats).toHaveLength(97);
    expect(g.beats[0]).toBe(0);
    expect(g.beats[1]).toBe(0.444444);
    expect(g.beats.at(-1)).toBe(170.666667);
    expect(g.downbeats.slice(0, 3)).toEqual([0, 1.777778, 3.555556]);
    expect(g.downbeats.at(-1)).toBe(g.beats.at(-1)!);
    expect(g.beat_period).toBeCloseTo(60 / 135, 12);
    expect(g.duration).toBe(170.667);
    for (let k = 0; k < g.beats.length; k++) expect(Math.abs(g.beats[k]! - (k * 60) / 135)).toBeLessThanOrEqual(5e-7);
  });

  test('a beat past the end of the song is left out', () => {
    const g = fixedBeatGrid(120, 0, 2.4);
    expect(g.beats).toEqual([0, 0.5, 1, 1.5, 2]);
    expect(g.downbeats).toEqual([0, 2]);
  });

  test('a first downbeat after 0 s keeps the pickup beats; bar 1 is a downbeat, earlier bars count back', () => {
    const g = fixedBeatGrid(120, 1.25, 5);
    expect(g.beats).toEqual([0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25, 4.75]);
    // Bar 1 at 1.25 s; the beat 4 before it (-0.75 s) would be a downbeat but is before 0 s, so the first downbeat listed is 1.25.
    expect(g.downbeats).toEqual([1.25, 3.25]);
  });

  test('pickup bars: downbeats before bar 1 fall on every 4th beat back', () => {
    const g = fixedBeatGrid(60, 6, 12);
    expect(g.beats[0]).toBe(0);
    expect(g.downbeats).toEqual([2, 6, 10]);
  });

  test('bad input is an error', () => {
    expect(() => fixedBeatGrid(0, 0, 10)).toThrow('nearest_bpm');
    expect(() => fixedBeatGrid(120, -1, 10)).toThrow('first_downbeat_s');
    expect(() => fixedBeatGrid(120, 0, 0)).toThrow('duration');
  });
});

describe('prompt.yaml grid', () => {
  const song = (extra: string): string => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ls-grid-'));
    fs.mkdirSync(path.join(dir, 'user_input'), { recursive: true });
    fs.writeFileSync(path.join(dir, 'project.json'), '{}');
    fs.writeFileSync(path.join(dir, 'user_input', 'prompt.yaml'), `nearest_bpm: 135\n${extra}files:\n  song: mix.wav\n`);
    return dir;
  };
  test('absent means tracked; fixed and tracked are read; another value is an error', () => {
    expect(readSongPrompt(song('')).grid).toBe('tracked');
    expect(readSongPrompt(song('grid: fixed\n')).grid).toBe('fixed');
    expect(readSongPrompt(song('grid: tracked\n')).grid).toBe('tracked');
    expect(() => readSongPrompt(song('grid: free\n'))).toThrow('grid must be');
  });

  test('writes timing.ai.json from the mix duration, with the pins and tempo changes ignored', async () => {
    const dir = song('grid: fixed\nfirst_downbeat_s: 0\ntempo_changes:\n  - at: 3\n    bpm: 90\nbeat_pins:\n  - beat: 4\n    at: 9\n');
    fs.writeFileSync(path.join(dir, 'user_input', 'mix.wav'), wavBytes(new Float32Array(44100 * 4 + 22050), 44100));
    fs.writeFileSync(path.join(dir, 'user_input', 'prompt.yaml'), fs.readFileSync(path.join(dir, 'user_input', 'prompt.yaml'), 'utf8').replace('nearest_bpm: 135', 'nearest_bpm: 120'));
    const { doc, file } = await writeFixedGrid(dir);
    expect(doc.duration).toBe(4.5);
    expect(doc.beats).toEqual([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5]);
    expect(JSON.parse(fs.readFileSync(file, 'utf8')).downbeats).toEqual([0, 2, 4]);
  });

  test('the time signatures of a MIDI file are saved in prompt.yaml, and the next grid keeps them', async () => {
    const dir = song('grid: fixed\n');
    fs.writeFileSync(path.join(dir, 'user_input', 'mix.wav'), wavBytes(new Float32Array(44100 * 5), 44100));
    const midi = path.join(dir, 'song.mid');
    fs.writeFileSync(midi, signatureMidi([1920, 2, 2], [960, 4, 2]));
    const { doc } = await writeFixedGrid(dir, midi);
    expect(doc.downbeats).toEqual([0, 4, 6, 10].map((k) => doc.beats[k]!));
    expect(readSongPrompt(dir).timeSignatures).toEqual([{ bar: 2, beats: 2 }, { bar: 3, beats: 4 }]);
    expect((await writeFixedGrid(dir)).doc).toEqual(doc);
  });

  test('time_signatures out of order or not whole are errors', () => {
    expect(() => readSongPrompt(song('time_signatures:\n  - bar: 4\n    beats: 2\n  - bar: 4\n    beats: 4\n'))).toThrow('bar order');
    expect(() => readSongPrompt(song('time_signatures:\n  - bar: 4\n    beats: 3.5\n'))).toThrow('time_signatures must be a list');
  });
  test('a song without grid: fixed is refused', async () => {
    await expect(writeFixedGrid(song(''))).rejects.toThrow('grid: fixed');
  });
});
