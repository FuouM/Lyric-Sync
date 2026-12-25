// packages/lyricsync/tests/unit/dettato.test.ts
// The "other" stem: how dettato is run and its MIDI file read. A stand-in program takes its place; the real one is not tested here.
import { afterEach, beforeEach, describe, expect, test } from 'bun:test';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { midiTrackName, parseMidi } from '../../src/formats/midi.ts';
import { readTranscription, songFolderPaths } from '../../src/song-folder.ts';
import { DETTATO_SAMPLE_RATE, dettatoNotes, transcribeOther } from '../../src/transcribe/dettato.ts';
import { transcribe, transcribeSong, transcriptionMidi } from '../../src/transcribe/index.ts';
import { wavBytes } from '../helpers/wav.ts';

/**
 * A file that pretty_midi wrote with the calls of dettato's `Transcription.to_midi`, from made-up notes: an electric guitar, a synth pad
 * and drums. The guitar has two voices on B4 that overlap.
 */
const MIDI = 'TVRoZAAAAAYAAQAEANxNVHJrAAAAEwD/UQMHoSAA/1gEBAIYCAH/LwBNVHJrAAAAQgD/Aw9lbGVjdHJpYyBndWl0YXIAwBqBXJA0WgA7UAFAf4FbRzxYR0aBBDQUADsAAEAABDQAKEcAWEcAWDQAAf8vAE1UcmsAAAAkAP8DCXN5bnRoIHBhZADBWACRPGSNYDwAADxkhcwYPAAB/y8ATVRyawAAABgA/wMFRHJ1bXMAyQCBXJkkZCwkAAH/LwA=';

let dir: string;
beforeEach(() => (dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lyricsync-dettato-test-'))));
afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

test('reads an instrument per track and leaves out the drums', () => {
  const { tracks, notes } = dettatoNotes(new Uint8Array(Buffer.from(MIDI, 'base64')));
  expect(tracks).toEqual([{ name: 'electric guitar', program: 26 }, { name: 'synth pad', program: 88 }]);
  const guitar = notes.filter((n) => n.track === 0);
  const expected: Array<[start: number, end: number, pitch: number, velocity: number]> = [[0.5, 1.51, 52, 90], [0.5, 1.5, 59, 80], [0.503, 1.5, 64, 127], [1, 1.6, 71, 60], [1.2, 1.8, 71, 70], [1.5, 2, 52, 20]];
  expect(guitar.map((n) => [n.pitch, Math.round(n.velocity * 127)])).toEqual(expected.map(([, , pitch, velocity]) => [pitch, velocity]));
  guitar.forEach((n, i) => {
    expect(Math.abs(n.start - expected[i]![0])).toBeLessThan(0.0012);
    expect(Math.abs(n.end - expected[i]![1])).toBeLessThan(0.0012);
  });
  expect(notes.filter((n) => n.track === 1).map((n) => [n.pitch, n.start, n.end])).toEqual([[60, 0, 4], [60, 4, expect.closeTo(212.345, 2)]]);
});

const silence = { left: new Float32Array(10), right: new Float32Array(10), sampleRate: DETTATO_SAMPLE_RATE };

test('says what to do when dettato is not there', () => {
  expect(transcribeOther(silence, { command: path.join(dir, 'no-dettato') })).rejects.toThrow('Install it (docs/transcribe.md) or give its path with --dettato');
});

// A script file is not a program on Windows.
describe.skipIf(process.platform === 'win32')('running it', () => {
  /** A program that keeps its arguments and its input, and then does `body`. */
  function program(body: string): string {
    const file = path.join(dir, 'dettato');
    fs.writeFileSync(file, `#!${process.execPath}\nconst fs = require('node:fs');\nconst args = process.argv.slice(2);\nfs.writeFileSync(${JSON.stringify(path.join(dir, 'args.json'))}, JSON.stringify(args));\nfs.copyFileSync(args[0], ${JSON.stringify(path.join(dir, 'input.wav'))});\n${body}\n`);
    fs.chmodSync(file, 0o755);
    return file;
  }
  const writes = `console.log('dettato: 1 file(s) on cuda');\nfs.writeFileSync(args[2] + '/other.mid', Buffer.from('${MIDI}', 'base64'));`;
  const args = (): string[] => JSON.parse(fs.readFileSync(path.join(dir, 'args.json'), 'utf8'));

  function songFolder(stems: string): string {
    const song = path.join(dir, 'song');
    fs.mkdirSync(path.join(song, 'user_input', 'stems'), { recursive: true });
    fs.mkdirSync(path.join(song, 'generated'));
    fs.writeFileSync(path.join(song, 'user_input', 'prompt.yaml'), `project_code: demo\nfiles:\n  song: mix.wav\n  stems:\n    folder: stems\n${stems}`);
    const tone = (level: number): Uint8Array => wavBytes(Float32Array.from({ length: 44100 }, (_, i) => level * Math.sin((2 * Math.PI * 220 * i) / 44100)), 44100);
    fs.writeFileSync(path.join(song, 'user_input', 'stems', 'ギター.wav'), tone(0.7));
    fs.writeFileSync(path.join(song, 'user_input', 'stems', 'synth.wav'), tone(0.7));
    return song;
  }

  test('adds the part to the file of the song: several stems are added together, the other parts stay', async () => {
    const song = songFolder('    other: ["ギター.wav", "synth.wav"]\n');
    const bass = { source: ['b.wav'], method: 'tsumugi bass_v2', notes: [{ start: 0.5, end: 1, pitch: 33, velocity: 1 }] };
    fs.writeFileSync(songFolderPaths(song).transcriptionFile, JSON.stringify({ v: 1, parts: { bass } }));
    const said: string[] = [];
    const r = await transcribeSong(song, { only: ['other'], dettato: program(writes), onProgress: (m) => said.push(m) });
    expect(r.done).toEqual(['other']);
    expect(said).toContain('other: dettato: 1 file(s) on cuda');
    const doc = readTranscription(song)!;
    expect(doc).toEqual(r.doc);
    expect(doc.parts.bass).toEqual(bass);
    expect(doc.parts.other).toMatchObject({ source: ['ギター.wav', 'synth.wav'], method: 'dettato' });
    expect(doc.parts.other!.notes.length).toBe(8);

    // mono 32-bit float, not clipped where the stems add up to more than 1
    const wav = new DataView(new Uint8Array(fs.readFileSync(path.join(dir, 'input.wav'))).buffer);
    expect([wav.getUint16(20, true), wav.getUint16(22, true), wav.getUint32(24, true), wav.getUint16(34, true)]).toEqual([3, 1, DETTATO_SAMPLE_RATE, 32]);
    const samples = Array.from({ length: (wav.byteLength - 44) / 4 }, (_, i) => wav.getFloat32(44 + i * 4, true));
    expect(samples.length).toBe(DETTATO_SAMPLE_RATE);
    expect(Math.max(...samples)).toBeCloseTo(1.4, 1);
    // the folder it worked in is gone
    expect(fs.existsSync(path.dirname(args()[0]!))).toBe(false);

    const midi = parseMidi(transcriptionMidi(doc));
    expect(midi.tracks.slice(1).map((t) => [midiTrackName(t), t.notes[0]!.channel, t.programs[0]!.program])).toEqual([['Bass', 2, 33], ['Other: electric guitar', 3, 26], ['Other: synth pad', 4, 88]]);
  });

  test('is not run unless "other" is asked for', async () => {
    const song = songFolder('    other: synth.wav\n');
    expect(transcribeSong(song, { dettato: program(writes) })).rejects.toThrow('names no stem for vocal, piano, bass, drums');
    expect(fs.existsSync(path.join(dir, 'args.json'))).toBe(false);
  });

  test('passes the CPU on, and leaves the GPU to dettato', async () => {
    const command = program(writes);
    await transcribeOther(silence, { command, device: 'cpu' });
    expect(args().slice(3)).toEqual(['--device', 'cpu']);
    await transcribeOther(silence, { command, device: 'gpu' });
    expect(args().slice(3)).toEqual([]);
  });

  test('a failure stops the run before the other models, with what dettato said', async () => {
    const song = songFolder('    other: synth.wav\n    piano: synth.wav\n');
    const files = { piano: [path.join(song, 'user_input/stems/synth.wav')], other: [path.join(song, 'user_input/stems/synth.wav')] };
    const command = program(`console.log('FAILED other.wav: CUDA out of memory');\nprocess.exit(1);`);
    const said: string[] = [];
    expect(transcribe(files, { dettato: command, onProgress: (m) => said.push(m) })).rejects.toThrow(/exit code 1.*\n.*CUDA out of memory/);
    expect(said.some((m) => m.startsWith('piano'))).toBe(false);
    expect(transcribeOther(silence, { command: program('') })).rejects.toThrow('wrote no MIDI file');
  });
});
