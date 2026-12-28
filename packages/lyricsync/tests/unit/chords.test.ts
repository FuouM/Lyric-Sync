// packages/lyricsync/tests/unit/chords.test.ts
// The chord model's spectrogram and chord search, and what the sheet and the MIDI file make of the chords. None of it needs the model file.
import { describe, expect, test } from 'bun:test';
import { midiTrackName, parseMidi } from '../../src/formats/midi.ts';
import { placeChords } from '../../src/sheet/harmony.ts';
import { buildSheet, formatSheet } from '../../src/sheet/index.ts';
import { chordKeys, decodeChords, type ChordProbabilities } from '../../src/transcribe/chords.ts';
import { chordSpectrogram, CQT_BANDS, tuningOf } from '../../src/transcribe/cqt.ts';
import { transcriptionMidi } from '../../src/transcribe/index.ts';
import { parseTranscription, type HeardChord } from '../../src/transcribe/types.ts';
import { time, twinkle } from '../helpers/twinkle.ts';

describe('the spectrogram of the chord model', () => {
  // Fading tones 10 cents above their keys: a third of a band.
  const x = new Float32Array(3 * 22050);
  for (const [key, level] of [[36, 0.3], [48, 0.2], [55, 0.15], [64, 0.15], [96, 0.05], [103, 0.05]] as const) {
    const hz = 440 * 2 ** ((key - 69 + 0.1) / 12);
    for (let i = 0; i < x.length; i++) x[i]! += level * Math.sin((2 * Math.PI * hz * i) / 22050) * Math.exp(-i / 44100);
  }

  test('has the levels of librosa', () => {
    const got = chordSpectrogram(x);
    expect(got.length).toBe(130 * CQT_BANDS);
    // librosa 1.1.0: hybrid_cqt(x, sr=22050, hop_length=512, fmin='F#0', n_bins=288, bins_per_octave=36, tuning=None), from its band 18 on
    const librosa: ReadonlyArray<readonly [band: number, frame30: number, frame60: number]> = [
      [0, 0.01341, 0.00098], [36, 13.94595, 9.84569], [37, 6.31351, 4.45663], [72, 6.56492, 4.63408],
      [93, 4.02132, 2.8387], [120, 3.0988, 2.18741], [216, 0.41019, 0.28954], [237, 0.19741, 0.13935],
    ];
    for (const [band, frame30, frame60] of librosa) {
      expect(got[30 * CQT_BANDS + band]!).toBeCloseTo(frame30, 3);
      expect(got[60 * CQT_BANDS + band]!).toBeCloseTo(frame60, 3);
    }
  });

  test('finds the tuning, and takes silence as in tune', () => {
    expect(tuningOf(x)).toBeCloseTo(0.37, 6);
    expect(tuningOf(new Float32Array(22050))).toBe(0);
    expect(chordSpectrogram(new Float32Array(1000)).every((v) => v === 0)).toBe(true);
  });
});

describe('the chord search', () => {
  /** Probabilities of `frames` frames in which the given classes have 0.9 and the others share the rest. */
  function frames(...parts: Array<{ frames: number; triad: number; bass: number; seventh?: number; ninth?: number }>): ChordProbabilities {
    const head = (width: number, pick: (p: (typeof parts)[number]) => number): Float32Array =>
      Float32Array.from(parts.flatMap((p) => Array.from({ length: p.frames }, () => Array.from({ length: width }, (_, k) => (k === pick(p) ? 0.9 : 0.1 / (width - 1)))).flat()));
    return { triad: head(73, (p) => p.triad), bass: head(13, (p) => p.bass), seventh: head(4, (p) => p.seventh ?? 0), ninth: head(4, (p) => p.ninth ?? 0), eleventh: head(3, () => 0), thirteenth: head(3, () => 0) };
  }
  const NONE = { triad: 0, bass: 0 };
  const major = (root: number, bass = root) => ({ triad: 1 + root, bass: 1 + bass });
  const minor = (root: number, bass = root) => ({ triad: 13 + root, bass: 1 + bass });
  const FRAME = 512 / 22050;

  test('names chords with their bass and seventh, and leaves out stretches without one', () => {
    const got = decodeChords(frames({ frames: 40, ...NONE }, { frames: 40, ...major(0) }, { frames: 40, ...major(0, 4) }, { frames: 40, ...minor(9), seventh: 2 }, { frames: 40, ...minor(9), seventh: 2, ninth: 1 }, { frames: 40, ...NONE }));
    expect(got.map((c) => [Math.round(c.start / FRAME), Math.round(c.end / FRAME), c.root, c.quality, c.bass])).toEqual([[40, 80, 0, '', null], [80, 120, 0, '', 4], [120, 160, 9, 'm7', null], [160, 200, 9, 'm9', null]]);
    expect(got[0]!.confidence).toBeCloseTo(0.9, 5);
  });

  test('a flicker is not a chord', () => {
    const got = decodeChords(frames({ frames: 40, ...major(0) }, { frames: 3, ...major(5) }, { frames: 40, ...major(0) }));
    expect(got.map((c) => [c.root, c.quality])).toEqual([[0, '']]);
    expect(decodeChords(frames())).toEqual([]);
  });

  test('gives the keys of a chord', () => {
    expect(chordKeys({ root: 0, quality: '', bass: 4 })).toEqual([40, 48, 52, 55]);
    expect(chordKeys({ root: 9, quality: 'm7b5', bass: null })).toEqual([45, 57, 60, 63, 67]);
    expect(chordKeys({ root: 7, quality: '13', bass: null })).toEqual([43, 55, 59, 62, 65, 69, 72, 76]);
    expect(chordKeys({ root: 2, quality: 'dim7', bass: null })).toEqual([38, 50, 53, 56, 59]);
  });
});

const chord = (start: number, end: number, root: number, quality = '', bass: number | null = null, confidence = 0.9): HeardChord => ({ start, end, root, quality, bass, confidence });

describe('heard chords on the beats', () => {
  test('a beat gets the chord that fills most of it', () => {
    const placed = placeChords([0, 1, 2, 3, 4, 5], [chord(0.1, 1.9, 0), chord(1.9, 2.4, 5), chord(2.4, 3.2, 7, '7', 11, 0.4)]);
    expect(placed).toEqual([{ from: 0, to: 2, root: 0, quality: '', bass: null, sure: true }, { from: 2, to: 3, root: 7, quality: '7', bass: 11, sure: false }]);
    expect(placeChords([0, 1], [])).toEqual([]);
  });

  /** The song of the sheet's tests with a guitar's chords, heard a little late, over the verse from bar 3. */
  function withChords(): ReturnType<typeof twinkle> {
    const s = twinkle();
    s.transcription!.parts.chords = { source: ['mix.wav'], method: 'lv-chordia', chords: [chord(time(3) + 0.08, time(4) + 0.1, 9, 'm7'), chord(time(4) + 0.1, time(4, 2) - 0.1, 5, 'maj7'), chord(time(4, 2) - 0.1, time(6), 0, '', 4, 0.3)] };
    return s;
  }
  const row = (text: string, bar: number): string[] => text.split('\n').find((l) => l.startsWith(`${bar} | `))!.split(' | ').map((c) => c.trim());

  test('the sheet prints them in place of those of the notes, and says so', () => {
    const sheet = buildSheet(withChords());
    const text = formatSheet(sheet);
    expect(sheet.chordsFrom).toBe('mix');
    expect([3, 4, 5].map((b) => row(text, b)[3])).toEqual(['1 Am7', '1 Fmaj7, 3 C/E?', '1 C/E?']);
    expect(text).toContain('chords: heard in the whole mix');
    expect(text).not.toMatch(/Read from the stems:.*chords/);
    // Everything else is the same.
    const plain = twinkle();
    const usual = buildSheet(plain);
    expect(usual.chordsFrom).toBe('notes');
    expect(formatSheet(usual)).toContain('chords: worked out from the piano and bass notes');
    expect(sheet.bars.map((b) => ({ ...b, chords: null }))).toEqual(usual.bars.map((b) => ({ ...b, chords: null })));
    expect(sheet.keys).toEqual(usual.keys);
  });

  test('a song without a piano has chords', () => {
    const s = withChords();
    delete s.transcription!.parts.piano;
    const text = formatSheet(buildSheet(s));
    expect(row(text, 3)[3]).toBe('1 Am7');
    expect(text).toContain('! Not transcribed: piano.\n');
    delete s.transcription!.parts.chords;
    expect(formatSheet(buildSheet(s))).toContain('Chords need the piano, or "lyricsync transcribe --only chords".');
  });

  test('the MIDI file has them as a track, and the file is checked', () => {
    const doc = withChords().transcription!;
    const midi = parseMidi(transcriptionMidi(doc));
    expect(midi.tracks.map((t) => midiTrackName(t))).toContain('Chords');
    expect(parseTranscription(JSON.parse(JSON.stringify(doc)))).toEqual(doc);
    const bad = structuredClone(doc);
    bad.parts.chords!.chords[0]!.root = 12;
    expect(() => parseTranscription(bad)).toThrow('parts.chords has an invalid chord list');
  });
});
