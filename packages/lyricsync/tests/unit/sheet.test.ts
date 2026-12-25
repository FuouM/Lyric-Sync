// packages/lyricsync/tests/unit/sheet.test.ts
// The song sheet on a song whose notes, bars and chords are known.
import { afterEach, beforeEach, describe, expect, test } from 'bun:test';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { songBars } from '../../src/sheet/bars.ts';
import { findChords, pitchClassTime, rankKeys } from '../../src/sheet/harmony.ts';
import { buildSheet, formatSheet, songSheet, type SheetInput } from '../../src/sheet/index.ts';
import { pitchNames } from '../../src/sheet/text.ts';
import { time, twinkle } from '../helpers/twinkle.ts';

/** The printed line of bar `n`, split into its columns. */
const row = (text: string, n: number | string): string[] => text.split('\n').find((l) => l.startsWith(`${n} | `))!.split(' | ').map((c) => c.trim());
/** The song without some of its files or parts. */
function song(change: (s: SheetInput) => void = () => {}): SheetInput {
  const s = twinkle();
  change(s);
  return s;
}
const sheetText = (s: SheetInput, options = {}): string => formatSheet(buildSheet(s), options);

describe('a song sheet', () => {
  const sheet = buildSheet(twinkle());
  const text = formatSheet(sheet);

  test('finds the chords and the key', () => {
    const chords = (from: number, to: number): string[] => sheet.bars.filter((b) => b.bar >= from && b.bar <= to).map((b) => b.chords!.map((c) => `${c.at} ${pitchNames(undefined)[c.root]}${c.quality}${c.sure ? '' : '?'}`).join(', '));
    const verse = ['1 C', '1 F, 3 C', '1 F, 3 C', '1 G, 3 C'];
    expect(chords(3, 14)).toEqual([...verse, '1 C, 3 F', '1 C, 3 G', '1 C, 3 F', '1 C, 3 G', ...verse]);
    expect(chords(1, 2)).toEqual(['', '']);
    expect(sheet.keys[0]).toMatchObject({ tonic: 0, mode: 'major' });
    expect(text).toContain('Key: C major (fit');
  });

  test('prints a line per bar', () => {
    expect(row(text, 3)).toEqual(['3', '4.50', '6', '1 C', '1 C4, 2 C4, 3 G4, 4 G4', 'Twin-kle twin-kle', '1 C4, 1.5 E4, 2 G4', '1 C2', '[KC].h. S.h. K.K. S.h.']);
    expect(row(text, 5).slice(3, 6)).toEqual(['1 F, 3 C', '1 F4, 2 F4, 3 E4, 4 E4', '/ How I won-der']);
    expect(text).toContain('## Middle: bars 7-10, 12.50-20.50 s');
  });

  test('bar 1 is the first downbeat, and the pickup is bar 0', () => {
    expect(text).toContain('0 (1 beat) | 0.00 | 3 | nothing');
    expect(sheet.bars.find((b) => b.bar === 1)!.start).toBe(0.5);
    expect(text).toContain('## Intro: bars 0-2');
  });

  test('folds what was printed before, down to a cell', () => {
    expect(text).toContain('12-14 | 22.50 | 999 | same as 4-6');
    expect(row(text, 9)[4]).toBe('=7');
    expect(row(text, 11)[8]).toBe('=3');
    const full = sheetText(twinkle(), { fold: false });
    expect(full).not.toContain('same as');
    expect(full).not.toContain('=7');
    expect(full.split('\n').filter((l) => /^\d+ .*\| /.test(l)).length).toBe(15);
  });

  test('a range of bars refers only to bars of the range', () => {
    const part = sheetText(twinkle(), { bars: { from: 11, to: 12 } });
    expect(part).not.toContain('## Middle');
    expect(row(part, 11)[8]).toBe('[KC].h. S.h. K.K. S.h.');
    expect(row(part, 12)[4]).toBe('1 A4, 2 A4, 3 G4');
  });

  test('marks an unsure pitch and a syllable without a note', () => {
    const t = sheetText(
      song((s) => {
        const { notes } = s.transcription!.parts.vocal!;
        notes[1]!.confidence = 0.5;
        notes.splice(3, 1);
      }),
    );
    expect(row(t, 3).slice(4, 6)).toEqual(['1 C4, 2 C4?, 3 G4, 4 -', 'Twin-kle twin-(kle)']);
    expect(t).toContain('vocal 41 notes (1 unsure)');
  });

  test('says so when the lyrics changed after the vocal was read', () => {
    const t = sheetText(song((s) => void (s.lyrics!.lines[0]!.words[0]!.sylText[0] = 'Win')));
    expect(t).toContain('! The lyrics changed after the vocal was transcribed.');
    expect(row(t, 3)[5]).toBe('Twin-kle twin-kle');
  });

  test('gives the syllables their beats when no vocal was transcribed', () => {
    const t = sheetText(song((s) => void delete s.transcription!.parts.vocal));
    expect(t).toContain('! Not transcribed: vocal.');
    expect(row(t, 5)[4]).toBe('1 /How, 2 I, 3 won, 4 -der');
  });

  test('works from the beats alone', () => {
    const t = sheetText(song((s) => Object.assign(s, { transcription: null, lyrics: null, features: null })));
    expect(t).toContain('No generated/transcription.json');
    expect(t).toContain('## Bars 0-14');
    expect(t).not.toContain('Key:');
  });

  test('names a section that is in another key or at another tempo', () => {
    const t = sheetText(
      song((s) => {
        for (const p of ['vocal', 'piano', 'bass'] as const) for (const n of s.transcription!.parts[p]!.notes) if (n.start >= time(7) && n.start < time(11)) n.pitch += 6;
        s.timing.bpm = 100;
      }),
    );
    expect(t).toContain('## Middle: bars 7-10, 12.50-20.50 s, 120 BPM, here more like F# major');
  });
});

describe('the "other" stem', () => {
  const chordsOf = (s: SheetInput): string[] => buildSheet(s).bars.map((b) => (b.chords ?? []).map((c) => `${c.at} ${c.root}${c.quality}`).join(', '));
  /** Moves the piano notes to a guitar of the "other" stem. A guitar has no pedal: its notes ring on for the chord. */
  const asGuitar = (s: SheetInput): void => {
    const { parts } = s.transcription!;
    const notes = parts.piano!.notes.map((n) => ({ ...n, track: 0, end: n.start + 0.5 }));
    parts.other = { source: ['o.wav'], method: 'dettato', tracks: [{ name: 'electric guitar', program: 26 }], notes };
    delete parts.piano;
  };

  test('gives the chords and the key of a song without a piano', () => {
    const s = song(asGuitar);
    expect(chordsOf(s)).toEqual(chordsOf(twinkle()));
    const t = sheetText(s);
    expect(t).toContain('Key: C major (fit');
    expect(t).not.toContain('Chords need the piano');
    expect(t).toContain('chords: worked out from the bass and other notes');
    expect(t).toContain(', other 66 notes (electric guitar 66). A program read them and it makes mistakes.');
    expect(row(t, 3).slice(3)).toEqual(['1 C', '1 C4, 2 C4, 3 G4, 4 G4', 'Twin-kle twin-kle', '1 C2', '[KC].h. S.h. K.K. S.h.', 'electric guitar: 1 C4, 1.5 E4, 2 G4']);
  });

  test('lists the instruments that play in the bar, and keeps sound effects out of the chords', () => {
    const s = song((x) => {
      const at = time(3);
      x.transcription!.parts.other = {
        source: [],
        method: 'dettato',
        tracks: [{ name: 'synth pad', program: 88 }, { name: 'sound effect', program: 120 }],
        notes: [...[60, 64, 67].map((pitch) => ({ track: 0, start: at, end: at + 2, pitch, velocity: 0.8 })), ...[61, 66, 68, 70].map((pitch) => ({ track: 1, start: at, end: at + 8, pitch, velocity: 1 }))],
      };
    });
    const t = sheetText(s);
    expect(chordsOf(s)).toEqual(chordsOf(twinkle()));
    expect(row(t, 3).at(-1)).toBe('synth pad: 1 G4+2; sound effect: 1 A#4+3');
    expect(row(t, 4).at(-1)).toBe('');
    expect(t).toContain('worked out from the piano, bass and other notes');
  });
});

describe('notes in a bar', () => {
  /** A bass line of [beat from 0, beats, key] on a grid of 4/4 bars at 60 BPM. */
  const bass = (notes: Array<[number, number, number]>, extra: Partial<SheetInput> = {}): string =>
    sheetText({
      title: 'line',
      timing: { beats: Array.from({ length: 13 }, (_, k) => k), downbeats: [0, 4, 8], bpm: 60, duration: 12 },
      transcription: { v: 1, parts: { bass: { source: [], method: '', notes: notes.map(([start, length, pitch]) => ({ start, end: start + length, pitch, velocity: 0.5 })) } } },
      lyrics: null,
      features: null,
      ...extra,
    });
  const cell = (t: string, n: number | string): string => row(t, n)[2]!;

  test('a held note, a rest and a run', () => {
    const t = bass([[0, 0.5, 40], [0.5, 0.5, 40], [1, 0.5, 40], [1.5, 0.5, 40], [3, 6.5, 45], [10, 1, 40]]);
    expect(cell(t, 1)).toBe('1 E2 x4/0.5, 3 -, 4 A2');
    expect(cell(t, 2)).toBe('1 ~A2');
    expect(cell(t, 3)).toBe('1 ~A2, 2.5 -, 3 E2, 4 -');
  });

  test('a note just before the downbeat is on it, and two notes in one place keep their times', () => {
    const t = bass([[3.95, 1, 40], [5.9, 0.15, 41], [6.05, 1.95, 43]]);
    expect(t).toContain('1 | 0.00 | nothing');
    expect(cell(t, 2)).toBe('1 E2, 2 -, 2.9 F2, 3.05 G2');
  });

  test('triplets', () => {
    expect(cell(bass([[0, 1 / 3, 40], [1 / 3, 1 / 3, 41], [2 / 3, 1 / 3, 43], [1, 3, 45]]), 1)).toBe('1 E2, 1.33 F2, 1.67 G2, 2 A2');
  });

  test('one bar for several', () => {
    const t = bass([0, 4, 8].flatMap((b): Array<[number, number, number]> => [[b, 2, 40], [b + 2, 2, 41]]));
    expect(t).toContain('2-3 | 4.00 | same as 1, each');
  });
});

describe('bars', () => {
  const beats = Array.from({ length: 20 }, (_, k) => 1 + k * 0.5);

  test('follow the downbeats, also when the meter changes, and go on to the end of the song', () => {
    const bars = songBars({ beats, downbeats: [1, 3, 4, 6] }, 1, 12);
    expect(bars.map((b) => [b.bar, b.beats])).toEqual([[1, 4], [2, 2], [3, 4], [4, 4], [5, 4], [6, 4]]);
    expect(bars.at(-1)!.end).toBe(12);
  });

  test('a downbeat at the end of the song starts no bar', () => {
    expect(songBars({ beats, downbeats: [1, 3, 5] }, 1, 5).length).toBe(2);
  });

  test('a note before the first beat is in bar 0', () => {
    expect(songBars({ beats, downbeats: [1, 3] }, 0.4, 5)[0]).toMatchObject({ bar: 0, beats: 2, firstBeat: -2, start: 0 });
  });
});

describe('chords and keys', () => {
  const grid = { edges: Array.from({ length: 13 }, (_, k) => k * 0.5), inBar: Array.from({ length: 12 }, (_, k) => k % 4) };
  const block = (start: number, end: number, ...keys: number[]) => keys.map((pitch) => ({ start, end, pitch, velocity: 0.7 }));

  test('a bass under a chord gives a slash chord, and a long silence ends a chord', () => {
    const piano = [...block(0, 2, 60, 64, 67), ...block(5, 6, 57, 60, 64)];
    const bass = block(0, 2, 40);
    expect(findChords(grid, piano, [], bass)).toMatchObject([{ from: 0, to: 4, root: 0, quality: '', bass: 4 }, { from: 10, to: 12, root: 9, quality: 'm', bass: null }]);
    expect(findChords(grid, [], [], [])).toEqual([]);
  });

  test('the last moment of a note in a beat without a bass does not take the chords of the song away', () => {
    // half a second a beat: the first chord ends 40 ms into the fifth beat, and nothing else plays there
    const beats = { edges: Array.from({ length: 13 }, (_, i) => i / 2), inBar: Array.from({ length: 12 }, (_, i) => i % 4) };
    const at = (start: number, end: number, ...keys: number[]) => keys.map((pitch) => ({ start, end, pitch, velocity: 0.8 }));
    const chords = findChords(beats, [...at(0, 2.04, 48, 64, 67), ...at(4, 6, 45, 60, 64)], [], []);
    expect(chords.map((c) => [c.root, c.quality])).toEqual([[0, ''], [9, 'm']]);
  });

  test('sevenths, and chords with an open third', () => {
    const name = (...keys: number[]): string => findChords(grid, block(0, 6, ...keys), [], [])[0]!.quality;
    expect([name(48, 64, 67, 70), name(48, 63, 67, 70), name(48, 64, 67, 71), name(48, 65, 67), name(48, 55, 60), name(48, 63, 66)]).toEqual(['7', 'm7', 'maj7', 'sus4', '5', 'dim']);
  });

  test('a key and the names of its notes', () => {
    const scale = [62, 64, 65, 67, 69, 70, 73, 62, 65, 69, 62].flatMap((k, i) => block(i, i + 1, k));
    const key = rankKeys(pitchClassTime(scale))[0]!;
    expect(key).toMatchObject({ tonic: 2, mode: 'minor' });
    expect([1, 3, 6, 10].map((pc) => pitchNames(key)[pc])).toEqual(['C#', 'Eb', 'F#', 'Bb']);
  });
});

describe('songSheet', () => {
  let dir: string;
  beforeEach(() => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'lyricsync-sheet-'));
    fs.mkdirSync(path.join(dir, 'generated'));
    fs.mkdirSync(path.join(dir, 'user_input'));
  });
  afterEach(() => fs.rmSync(dir, { recursive: true, force: true }));
  const put = (rel: string, data: unknown): void => fs.writeFileSync(path.join(dir, rel), JSON.stringify(data));

  test('reads the files of a song folder', () => {
    const s = twinkle();
    expect(() => songSheet(dir)).toThrow('Beat grid not found');
    put('generated/timing.ai.json', { ...s.timing, beat_period: 0.5 });
    expect(songSheet(dir).warnings[0]).toContain('No generated/transcription.json');
    put('generated/transcription.json', s.transcription);
    put('generated/features.json', s.features);
    // The last solve counts until something is calibrated.
    put('generated/lyrics.json', { lines: s.lyrics!.lines });
    expect(songSheet(dir).sections.map((x) => x.name)).toEqual(['']);
    put('user_input/lyrics.calibrated.json', s.lyrics);
    const plain = { ...buildSheet(s), title: path.basename(dir) };
    expect(songSheet(dir)).toEqual(plain);
    const { transcription } = s;
    put('generated/transcription.json', { v: 1, parts: { ...transcription!.parts, other: { source: [], method: 'dettato', tracks: [{ name: 'organ', program: 16 }], notes: [{ track: 0, start: 5, end: 9, pitch: 61, velocity: 1 }] } } });
    expect(songSheet(dir).parts.other).toEqual({ notes: 1, instruments: [{ name: 'organ', notes: 1 }] });
    expect(songSheet(dir, { other: false })).toEqual(plain);
  });
});
