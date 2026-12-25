// packages/lyricsync/tests/unit/transcribe.test.ts
// The parts of `lyricsync transcribe` that need no model.
import { afterEach, beforeEach, describe, expect, test } from 'bun:test';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { midiTickToSeconds, midiTrackName, parseMidi, type Midi } from '../../src/formats/midi.ts';
import { writeMidi } from '../../src/formats/midi-write.ts';
import { readTranscription, songFolderPaths } from '../../src/song-folder.ts';
import { joinPieces, type NotePiece } from '../../src/transcribe/bass.ts';
import { ADTOF_BANDS, adtofSpectrogram, pickPeaks } from '../../src/transcribe/adtof.ts';
import { ADT_STR_BANDS, ADT_STR_FRAMES, ADT_STR_SAMPLE_RATE, ADT_STR_WINDOW, adtStrSpectrogram, readTokens } from '../../src/transcribe/adt-str.ts';
import { drumsByBands, withoutRepeats, withTomsOf } from '../../src/transcribe/drums.ts';
import { transcribeSong, transcriptionMidi } from '../../src/transcribe/index.ts';
import { continuousBernoulliMean, decodeIntervals, endFeatures, type Interval } from '../../src/transcribe/semi-crf.ts';
import { parseTranscription, type Transcription } from '../../src/transcribe/types.ts';
import { syllableNotes } from '../../src/transcribe/vocal.ts';
import { wavBytes } from '../helpers/wav.ts';

const RATE = 44100;

/** A small seeded generator (mulberry32), so that the noise is the same in every run. */
function random(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('semi-CRF decoding', () => {
  /** Every set of intervals that may share end frames, by brute force: the best total. */
  function bestTotal(score: Float32Array, frames: number, from: number): number {
    const at = (b: number, e: number): number => score[b * frames + e]!;
    const rest = (b: number): number => {
      const single = Math.max(0, at(b, b));
      if (b === frames - 1) return single;
      let best = rest(b + 1);
      for (let e = b + 1; e < frames; e++) best = Math.max(best, at(b, e) + rest(e));
      return single + best;
    };
    return rest(from);
  }

  test('finds the best set of intervals of each track', () => {
    const next = random(1);
    const frames = 7;
    const tracks = 20;
    const score = Float32Array.from({ length: tracks * frames * frames }, () => next() * 4 - 2.5);
    const starts = Array.from({ length: tracks }, (_, p) => p % 3);
    decodeIntervals(score, tracks, frames, starts).forEach((list, p) => {
      const own = score.subarray(p * frames * frames, (p + 1) * frames * frames);
      const total = list.reduce((sum, [b, e]) => sum + own[b * frames + e]!, 0);
      expect(total).toBeCloseTo(bestTotal(own, frames, starts[p]!), 5);
      expect(list.every(([b]) => b >= starts[p]!)).toBe(true);
    });
  });

  test('leaves out the padded frames and rejects scores of another size', () => {
    const score = new Float32Array(16).fill(-1);
    score[1 * 4 + 3] = 5; // frames 1 to 3
    expect(decodeIntervals(score, 1, 4, [0])).toEqual([[[1, 3]]]);
    expect(decodeIntervals(score, 1, 4, [0], 3)).toEqual([[]]);
    expect(() => decodeIntervals(score, 2, 4, [0, 0])).toThrow('expected 2 x 4 x 4');
  });

  test('the mean of the continuous Bernoulli distribution is smooth at 0 and symmetric', () => {
    expect(continuousBernoulliMean(0)).toBe(0.5);
    expect(continuousBernoulliMean(0.00101)).toBeCloseTo(continuousBernoulliMean(0.00099), 5);
    expect(continuousBernoulliMean(3) + continuousBernoulliMean(-3)).toBeCloseTo(1, 10);
    expect(continuousBernoulliMean(40)).toBeCloseTo(0.975, 6);
  });

  test('takes the features of the two end frames of each note', () => {
    const features = Float32Array.from({ length: 2 * 3 * 2 }, (_, i) => i); // 2 tracks, 3 frames, 2 values
    const intervals: Interval[][] = [[[0, 2]], [[1, 1]]];
    expect(endFeatures(features, 3, 2, intervals)).toEqual({ begin: Float32Array.of(0, 1, 8, 9), end: Float32Array.of(4, 5, 8, 9), count: 2 });
  });
});

describe('bass: pieces of a note from overlapping windows', () => {
  const piece = (start: number, end: number, hasOnset = true, hasOffset = true): NotePiece => ({ start, end, hasOnset, hasOffset });

  test('a piece without a start goes on from the note before it', () => {
    expect(joinPieces([piece(0, 10000, true, false), piece(10400, 20000, false, true)])).toEqual([piece(0, 20000)]);
    expect(joinPieces([piece(0, 10000), piece(12000, 20000, false)]).length).toBe(2);
  });

  test('two starts within 50 ms are one note, and a new start is a new note', () => {
    expect(joinPieces([piece(0, 5000), piece(900, 6000)])).toEqual([piece(0, 6000)]);
    expect(joinPieces([piece(0, 5000), piece(5000, 9000)]).length).toBe(2);
  });
});

describe('vocal: one note per syllable', () => {
  const syllable = (start: number, end: number) => ({ line: 0, word: 0, syllable: 0, text: 'la', start, end });
  const hz = (key: number): number => 440 * 2 ** ((key - 69) / 12);
  const track = Array.from({ length: 300 }, (_, i) => (i < 100 ? hz(60) : i < 200 ? hz(64) : 0));

  test('takes the note that covers most of the syllable, and how much of the pitch track agrees', () => {
    const notes = [{ start: 0, end: 1, pitch: 60 }, { start: 1, end: 2, pitch: 64 }];
    const [a, b] = syllableNotes([syllable(0.1, 0.9), syllable(0.8, 1.6)], notes, track);
    expect(a).toMatchObject({ pitch: 60, confidence: 1, start: 0.1, end: 0.9, text: 'la' });
    expect(b!.pitch).toBe(64);
    expect(b!.confidence).toBeCloseTo(0.75, 1);
  });

  test('falls back to the pitch track, and leaves out a syllable without a pitch', () => {
    expect(syllableNotes([syllable(1.2, 1.5), syllable(2.2, 2.8)], [], track).map((n) => n.pitch)).toEqual([64]);
  });
});

describe('the input and output of ADTOF', () => {
  test('a tone is loudest in the filter of its pitch, in the middle of its frame', () => {
    const at = (hz: number): number => {
      const x = Float32Array.from({ length: RATE }, (_, i) => Math.sin((2 * Math.PI * hz * i) / RATE));
      const s = adtofSpectrogram(x);
      expect(s.length).toBe(101 * ADTOF_BANDS);
      const row = s.subarray(50 * ADTOF_BANDS, 51 * ADTOF_BANDS);
      return row.indexOf(Math.max(...row));
    };
    expect(ADTOF_BANDS).toBe(84);
    // an octave is 12 filters where the filters are wider than a bin
    expect(at(8000) - at(4000)).toBe(12);
    expect(at(4000) - at(2000)).toBe(12);
    // a click at 0.5 s: nothing in a frame that ends before it
    const click = new Float32Array(RATE);
    click[RATE / 2] = 1;
    const s = adtofSpectrogram(click);
    const loud = (frame: number): number => Math.max(...s.subarray(frame * ADTOF_BANDS, (frame + 1) * ADTOF_BANDS));
    expect(loud(50)).toBeGreaterThan(loud(49));
    expect(loud(50)).toBeGreaterThan(loud(51));
    expect(loud(46)).toBe(0);
  });

  test('peaks over the limit, one for each stroke, also at the edges', () => {
    const x = new Float32Array(60);
    for (const [i, v] of [[0, 0.9], [20, 0.5], [21, 0.8], [40, 0.6], [44, 0.7], [59, 0.9]] as const) x[i] = v;
    expect(pickPeaks(x, 0.3)).toEqual([21, 40, 44, 59]);
    expect(pickPeaks(x, 0.95)).toEqual([]);
    // a steady level is no stroke
    expect(pickPeaks(new Float32Array(60).fill(0.9), 0.3)).toEqual([]);
  });
});

describe('the input and output of ADT_STR', () => {
  test('a tone is loudest in the filter of its pitch, and silence is all 0', () => {
    const at = (hz: number): number => {
      const s = adtStrSpectrogram(Float32Array.from({ length: ADT_STR_WINDOW }, (_, i) => Math.sin((2 * Math.PI * hz * i) / ADT_STR_SAMPLE_RATE)));
      expect(s.length).toBe(246 * 128);
      const row = s.subarray(100 * ADT_STR_BANDS, 101 * ADT_STR_BANDS);
      return row.indexOf(Math.max(...row));
    };
    expect(ADT_STR_FRAMES).toBe(246);
    const mel = (hz: number): number => 2595 * Math.log10(1 + hz / 700);
    for (const hz of [500, 1000, 4000, 9000]) expect(Math.abs(at(hz) - (((mel(hz) - mel(20)) / (mel(12000) - mel(20))) * 129 - 1))).toBeLessThan(1);
    expect(Math.max(...adtStrSpectrogram(new Float32Array(ADT_STR_WINDOW)))).toBeLessThan(0.01);
    expect(() => adtStrSpectrogram(new Float32Array(10))).toThrow('windows of 61440');
  });

  test('tokens: a time, a drum and a velocity for each hit', () => {
    // 0.10 s bass drum, 0.10 s crash, 1.20 s floor tom, 1.30 s cowbell (left out), end, and what follows it
    const tokens = [2, 14, 335, 500, 14, 346, 480, 124, 341, 450, 134, 352, 450, 3, 54, 335, 500];
    expect(readTokens(tokens)).toEqual([{ time: 0.105, drum: 'kick' }, { time: 0.105, drum: 'crash' }, { time: 1.205, drum: 'tom' }]);
    // silence, a time without a drum, and a hit without a velocity
    expect(readTokens([2, 0, 3])).toEqual([]);
    expect(readTokens([2, 14, 24, 338, 3])).toEqual([{ time: 0.205, drum: 'snare' }]);
  });

  test('one stroke named twice is one hit, and combined takes only the toms', () => {
    const hit = (time: number, drum: 'kick' | 'tom' | 'hat') => ({ time, drum, velocity: 1 });
    expect(withoutRepeats([hit(1, 'kick'), hit(1.01, 'kick'), hit(1.01, 'tom'), hit(1.05, 'kick')])).toEqual([hit(1, 'kick'), hit(1.01, 'tom'), hit(1.05, 'kick')]);
    expect(withTomsOf([hit(1, 'kick'), hit(2, 'tom')], [hit(0.5, 'tom'), hit(1.5, 'hat')])).toEqual([hit(0.5, 'tom'), hit(1, 'kick')]);
  });
});

describe('drums by rules', () => {
  const next = random(7);
  const seconds = 6;
  const stem = new Float32Array(seconds * RATE);
  /** Adds a sound with an exponential decay. */
  const hit = (at: number, level: number, decay: number, wave: (t: number) => number): void => {
    for (let i = Math.round(at * RATE); i < Math.min(stem.length, (at + decay * 8) * RATE); i++) {
      const t = i / RATE - at;
      stem[i]! += level * Math.exp(-t / decay) * wave(t);
    }
  };
  let low = 0;
  const highNoise = (): number => {
    const v = next() * 2 - 1;
    low += 0.6 * (v - low);
    return v - low;
  };
  const kicks = [0.5, 1.5, 2.5, 3.5, 4.5];
  const snares = [1, 2, 3, 4];
  const hats = [1.25, 2.25, 3.25];
  for (const t of kicks) hit(t, 0.9, 0.08, (s) => Math.sin(2 * Math.PI * 60 * s));
  // The limits are relative to the loud hits, so the balance matters: a snare much softer than this next to the kick is a ghost note.
  let dark = 0;
  for (const t of snares) hit(t, 1.5, 0.07, () => (dark += 0.25 * (next() * 2 - 1 - dark)));
  hit(5, 0.5, 0.4, highNoise);
  for (const t of hats) hit(t, 0.25, 0.02, highNoise);
  const hits = drumsByBands(stem);
  const times = (drum: string): number[] => hits.filter((h) => h.drum === drum).map((h) => h.time);
  const near = (found: number[], expected: number[]): void => {
    expect(found.length).toBe(expected.length);
    found.forEach((t, i) => expect(Math.abs(t - expected[i]!)).toBeLessThan(0.02));
  };

  test('tells a kick, a snare, a hat and a crash apart', () => {
    near(times('kick'), kicks);
    near(times('snare'), snares);
    near(times('crash'), [5]);
    near(times('hat'), hats);
  });

  test('the volume of the stem changes nothing, and silence has no hits', () => {
    for (const gain of [0.05, 0.4, 2]) expect(drumsByBands(stem.map((v) => v * gain))).toEqual(hits.map((h) => ({ ...h, velocity: expect.closeTo(h.velocity, 2) })));
    expect(drumsByBands(new Float32Array(RATE))).toEqual([]);
  });
});

describe('writing MIDI', () => {
  const secondsOf = (midi: Midi, track: number): Array<[number, number]> => midi.tracks[track]!.notes.map((n) => [midiTickToSeconds(midi, n.tick), midiTickToSeconds(midi, n.endTick)]);
  const track = (notes: Array<[number, number, number]>) => ({ name: 'Bass', channel: 2, program: 33, notes: notes.map(([start, end, pitch]) => ({ start, end, pitch, velocity: 0.5 })) });
  const notes: Array<[number, number, number]> = [[0.1, 0.3, 40], [1.234, 1.9, 41], [30.5, 31.25, 42]];

  test('without beats: 120 BPM, and every note where it is in the song', () => {
    const midi = parseMidi(writeMidi([track(notes)]));
    expect(midi.tempos.length).toBe(1);
    expect(midiTrackName(midi.tracks[1]!)).toBe('Bass');
    expect(midi.tracks[1]!.programs[0]).toMatchObject({ channel: 2, program: 33 });
    secondsOf(midi, 1).forEach(([a, b], i) => {
      expect(Math.abs(a - notes[i]![0])).toBeLessThan(0.0011);
      expect(Math.abs(b - notes[i]![1])).toBeLessThan(0.0011);
    });
  });

  test('on the beats of the song, also when they drift: bars at the downbeats, a pickup bar before them, no time error', () => {
    const next = random(3);
    const beats = [1.1];
    while (beats.length < 60) beats.push(beats.at(-1)! + 0.45 + next() * 0.01);
    const downbeats = beats.filter((_, i) => i % 4 === 1);
    const on = beats.slice(5, 50).map((t): [number, number, number] => [t, t + 0.2, 50]);
    const midi = parseMidi(writeMidi([track(on)], { beats, downbeats }));
    secondsOf(midi, 1).forEach(([a], i) => expect(Math.abs(a - on[i]![0])).toBeLessThan(0.001));
    for (const n of midi.tracks[1]!.notes) expect(n.tick % midi.division).toBe(0);
    // 1.1 s before the first beat is two beats; with the beat before the first downbeat, the pickup bar has three.
    expect(midi.timeSignatures.map((s) => [s.tick / midi.division, s.numerator])).toEqual([[0, 3], [3, 4]]);
  });

  test('a note that starts while its key still sounds ends the older note', () => {
    const midi = parseMidi(writeMidi([track([[0, 1, 40], [0.5, 2, 40], [0.5, 1, 41]])]));
    const own = midi.tracks[1]!.notes.filter((n) => n.pitch === 40);
    expect(own.map((n) => [n.tick, n.endTick])).toEqual([[0, 480], [480, 1920]]);
  });
});

const DOC: Transcription = {
  v: 1,
  parts: {
    vocal: { source: ['v.wav'], method: 'rmvpe', notes: [{ start: 0.5, end: 1, pitch: 60, velocity: 0.8, confidence: 0.9, line: 0, word: 0, syllable: 0, text: 'こ' }] },
    piano: { source: ['p.wav'], method: 'transkun 2.0', notes: [{ start: 0.5, end: 1, pitch: 64, velocity: 0.7 }], pedals: [{ pedal: 'sustain', start: 0.4, end: 1.2 }] },
    bass: { source: ['b.wav'], method: 'tsumugi bass_v2', notes: [{ start: 0.5, end: 1, pitch: 33, velocity: 1 }] },
    drums: { source: ['d.wav'], method: 'band levels', hits: [{ time: 0.5, drum: 'kick', velocity: 1 }, { time: 1, drum: 'crash', velocity: 0.5 }] },
  },
};

describe('the transcription document', () => {
  test('is checked when it is read', () => {
    expect(parseTranscription(JSON.parse(JSON.stringify(DOC)))).toEqual(DOC);
    const broken = (change: (d: any) => void): (() => void) => {
      const d = JSON.parse(JSON.stringify(DOC));
      change(d);
      return () => void parseTranscription(d);
    };
    expect(broken((d) => (d.v = 2))).toThrow('v: 1');
    expect(broken((d) => (d.parts.guitar = d.parts.bass))).toThrow('unknown part "guitar"');
    expect(broken((d) => (d.parts.bass.notes[0].pitch = 128))).toThrow('parts.bass');
    expect(broken((d) => (d.parts.drums.hits[0].drum = 'gong'))).toThrow('parts.drums');
    expect(broken((d) => delete d.parts.vocal.notes[0].confidence)).toThrow('confidence');
    expect(broken((d) => (d.parts.piano.pedals[0].pedal = 'left'))).toThrow('pedal');
  });

  test('becomes a MIDI file with a track per part, the lyrics and the pedal', () => {
    const midi = parseMidi(transcriptionMidi(DOC));
    expect(midi.tracks.slice(1).map((t) => midiTrackName(t))).toEqual(['Vocal', 'Piano', 'Bass', 'Drums']);
    expect(midi.tracks[1]!.texts.filter((t) => t.kind === 'lyric').map((t) => new TextDecoder().decode(t.bytes))).toEqual(['こ']);
    expect(midi.tracks[4]!.notes.map((n) => [n.pitch, n.drum])).toEqual([[36, true], [49, true]]);
  });
});

describe('transcribeSong', () => {
  let dir: string;
  const put = (rel: string, content: string | Uint8Array): void => {
    const file = path.join(dir, rel);
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, content);
  };
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lyricsync-transcribe-'));
    put('user_input/prompt.yaml', ['project_code: demo', 'files:', '  song: mix.wav', '  stems:', '    folder: stems', '    vocal:', '      main_vocal: v.wav', '    drums: d.wav', ''].join('\n'));
    const x = new Float32Array(2 * RATE);
    for (const at of [0.5, 1]) for (let i = 0; i < 0.3 * RATE; i++) x[at * RATE + i] = 0.9 * Math.exp(-i / RATE / 0.08) * Math.sin((2 * Math.PI * 60 * i) / RATE);
    put('user_input/stems/d.wav', wavBytes(x, RATE));
  });
  afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));

  test('writes the parts asked for and keeps the others of the file', async () => {
    const p = songFolderPaths(dir);
    expect(readTranscription(dir)).toBeNull();
    const { vocal } = DOC.parts;
    put('generated/transcription.json', JSON.stringify({ v: 1, parts: { vocal } }));
    const r = await transcribeSong(dir, { only: ['drums'], drumMethod: 'bands' });
    expect(r.done).toEqual(['drums']);
    const doc = readTranscription(dir)!;
    expect(doc).toEqual(r.doc);
    expect(doc.parts.vocal).toEqual(vocal!);
    expect(doc.parts.drums!.method).toBe('band levels');
    expect(doc.parts.drums!.hits.filter((h) => h.drum === 'kick').length).toBe(2);
    expect(parseMidi(new Uint8Array(fs.readFileSync(p.transcriptionMidiFile))).tracks.length).toBe(3);
  });

  test('names what is missing', async () => {
    expect(transcribeSong(dir, { only: ['piano', 'bass'] })).rejects.toThrow('names no stem for piano, bass');
    expect(transcribeSong(dir)).rejects.toThrow('Stem not found');
  });
});
