// packages/lyricsync/tests/unit/section-marks.test.ts
// Rough section times: written on the headers, read into start windows, and used by both whole-song aligners.
import { describe, expect, test } from 'bun:test';
import { globalBoundaryTimes } from '../../src/engine/global_align.ts';
import { AlignmentDecoder } from '../../src/evidence/decoder.ts';
import { lyricsSectionOutline, parseLyricsJson, parseLyricsText, parseStoredDefinition, SECTION_TIME_TOLERANCE as TOL } from '../../src/lyrics/parse.ts';
import { formatSectionTime, parseSectionTime, splitSectionHeader } from '../../src/lyrics/scan.ts';
import type { BoundaryModelEvidence, Posteriorgram, StartWindow } from '../../src/types.ts';
import { sectionsFromOutline, syncLines } from '../../web/server/wizard.ts';
import { markRange, sectionMarks, sectionToMark, withSectionMark } from '../../web/src/lib/section-marks.ts';
import { full } from '../helpers/song.ts';

const TEXT = '[Intro] @ 0:02\n[Verse 1]\nhello world\n[Solo] @ 0:40\n[Chorus] @ 1:05.5\nhello world\nhello world\n[Outro] @ 95\n';
const windows = (text: string) => parseLyricsText(text, 'en').definition.lines.map((l) => l.startsIn);

describe('section times in the lyrics text', () => {
  test('are read as minutes and seconds, or seconds', () => {
    expect(['1:05', '0:07.5', '65', ' 12.5 ', '1:75', '1:5', 'soon', ''].map(parseSectionTime)).toEqual([65, 7.5, 65, 12.5, null, null, null, null]);
    expect([0, 59.7, 65.4].map(formatSectionTime)).toEqual(['0:00', '1:00', '1:05']);
  });

  test('follow the brackets of a header, and only those', () => {
    expect(splitSectionHeader('[Verse 1]')).toEqual({ name: 'Verse 1', time: null });
    expect(splitSectionHeader('[Verse [a]]@ 1:05')).toEqual({ name: 'Verse [a]', time: '1:05' });
    expect(['[]', 'hello [x]', '[x] hello', 'me @ home', ''].map(splitSectionHeader)).toEqual([null, null, null, null, null]);
  });

  test('bound the first line of their section, and the lines around a section without lines', () => {
    expect(windows(TEXT)).toEqual([[0, 40 + TOL], [65.5 - TOL, 65.5 + TOL], [null, 95 + TOL]]);
    expect(lyricsSectionOutline(TEXT).map((s) => s.at)).toEqual([2, undefined, 40, 65.5, 95]);
  });

  test('lyrics without times give the same definition as before', () => {
    const { definition } = parseLyricsText('[Verse 1]\nhello world\n', 'en');
    expect(Object.keys(definition.lines[0]!)).toEqual(['index', 'text', 'words', 'section']);
  });

  test('survive lyrics.sync.json and the stored definition', () => {
    const parsed = parseLyricsText(TEXT, 'en');
    expect(parseLyricsJson({ language: 'en', lines: syncLines(parsed) }, 'en').definition).toEqual(parsed.definition);
    expect(parseStoredDefinition(JSON.parse(JSON.stringify(parsed.definition)))).toEqual(parsed.definition);
  });

  test('that cannot be right are refused with the line', () => {
    expect(() => windows('[Verse 1] @ 0:50\nhello\n[Chorus] @ 0:20\nhello\n')).toThrow('line 3: [Chorus] is marked at 0:20, but [Verse 1] before it at 0:50');
    expect(() => windows('[Verse 1] @ soon\nhello\n')).toThrow('line 1 ([Verse 1])');
  });

  test('place an instrumental section inside its gap', () => {
    const outline = lyricsSectionOutline('[A]\nhello\n[Break]\n[Solo] @ 0:25\n[B]\nhello\n');
    const starts = sectionsFromOutline(outline, [{ start: 5, end: 10 }, { start: 30, end: 35 }], 60).map((s) => s.start);
    expect(starts).toEqual([0, 10, 25, 30]);
  });

  test('leave room for an unmarked section after a marked one in the same gap', () => {
    const at = (text: string) => sectionsFromOutline(lyricsSectionOutline(text), [{ start: 5, end: 10 }, { start: 30, end: 35 }], 60).map((s) => s.start);
    expect(at('[A]\nhello\n[Break] @ 0:25\n[Solo]\n[B]\nhello\n')).toEqual([0, 25, 27.5, 30]);
    expect(at('[A]\nhello\n[Break]\n[Fill]\n[Solo] @ 0:26\n[Rise]\n[B]\nhello\n')).toEqual([0, 10, 18, 26, 28, 30]);
    // A time outside the gap is ignored.
    expect(at('[A]\nhello\n[Break] @ 0:50\n[Solo]\n[B]\nhello\n')).toEqual([0, 10, 20, 30]);
  });

  test('a header needs a name', () => {
    expect(splitSectionHeader('[   ]')).toBeNull();
    expect(splitSectionHeader('[]')).toBeNull();
    expect(splitSectionHeader('[ A ] @ 0:05')).toEqual({ name: 'A', time: '0:05' });
  });
});

describe('marking sections in the player', () => {
  const text = '[Verse 1]\nla\n[Chorus]\nla\n[Verse 2] @ 1:00\nla\n[Chorus]\nla\n';
  test('changes only the header line', () => {
    const marked = withSectionMark(text, 2, 32.4);
    expect(marked).toBe(text.replace('[Chorus]\n', '[Chorus] @ 0:32\n'));
    expect(withSectionMark(marked, 2, null)).toBe(text);
    expect(withSectionMark(text, 1, 5)).toBe(text);
  });

  test('takes the section of the cursor, then the next unmarked one that fits the time', () => {
    const marks = sectionMarks(text);
    expect(sectionToMark(marks, 30, 3)).toBe(1);
    expect(sectionToMark(marks, 30, 0)).toBe(0);
    expect(sectionToMark(marks, 80, 0)).toBe(3);
    expect(sectionToMark(sectionMarks(withSectionMark(text, 6, 90)), 100, null)).toBeNull();
    expect(markRange(marks, 1, 120)).toEqual([0, 59]);
  });
});

describe('start windows in the aligners', () => {
  // "la la" is sung twice, at 1 s and at 4 s, and the lyrics have it once: nothing but the window tells which.
  const vocab = { SP: 0, a: 1 };
  const T = 600;
  const sung = (t: number) => (t >= 100 && t < 150) || (t >= 400 && t < 450);
  const decode = (window?: StartWindow) => {
    const frames = new Float32Array(2 * T);
    const edges = new Float32Array(T).fill(-6);
    for (let t = 0; t < T; t++) {
      frames[T + t] = sung(t) ? 4 : -4;
      frames[t] = sung(t) ? -4 : 4;
    }
    for (const e of [100, 150, 400, 450]) edges[e] = 6;
    const d = new AlignmentDecoder({ vocab, sampleRate: 44100, hopSize: 441 });
    return d.decode(frames, edges, T / 100, ['SP', 'a', 'SP'], ['la'], [-1, 0, -1], true, new Map(window ? [[0, window]] : [])).words[0]!.start;
  };

  test('decide between two copies of a phrase in the forced aligner', () => {
    expect(Math.abs(decode([0, 2]) - 1)).toBeLessThan(0.05);
    expect(Math.abs(decode([3, 5]) - 4)).toBeLessThan(0.05);
    // Impossible windows still leave a path.
    expect(Number.isFinite(decode([50, 40]))).toBe(true);
  });

  test('hold for a phrase sung from the very first frame', () => {
    // "la" at 0 s, and a little less clearly at 4 s.
    const at = (window?: StartWindow) => {
      const frames = new Float32Array(2 * T);
      const edges = new Float32Array(T).fill(-6);
      for (let t = 0; t < T; t++) {
        const sure = t < 50 ? 4 : t >= 400 && t < 450 ? 3.9 : -4;
        frames[T + t] = sure;
        frames[t] = -sure;
      }
      for (const e of [50, 400, 450]) edges[e] = 6;
      const d = new AlignmentDecoder({ vocab, sampleRate: 44100, hopSize: 441 });
      return d.decode(frames, edges, T / 100, ['SP', 'a', 'SP'], ['la'], [-1, 0, -1], true, new Map(window ? [[0, window]] : [])).words[0]!.start;
    };
    expect(at()).toBeLessThan(0.05);
    expect(Math.abs(at([3, 5]) - 4)).toBeLessThan(0.05);
  });

  test('and in the whole-song aligner, where a pin still wins', () => {
    const FRAMES = 1200;
    const all = [[1, 1.5, 2, 2.5, 3], [4, 4.5, 5, 5.5]];
    const dim = 9;
    // Line 1 fits equally well at 4 s and 3 s later.
    const frames = new Float32Array(FRAMES * (dim + 1));
    const queries: Record<number, number[][]> = { 0: [], 1: [] };
    all.flatMap((l, li) => l.map((t) => ({ li, t }))).forEach(({ li, t }, k) => {
      for (const at of li === 1 ? [t, t + 3] : [t]) frames[Math.round(at * 100) * (dim + 1) + k] = 40;
      queries[li]!.push(Array.from({ length: dim }, (_, c) => (c === k ? 1 : 0)));
    });
    const boundary: BoundaryModelEvidence = { fps: 100, dim, frames, queries };
    // The phones say nothing either way, so only the boundary scores and the window decide.
    const data = new Uint8Array(FRAMES * 2).fill(128);
    const posteriors: Posteriorgram = { frames: FRAMES, vocabSize: 2, data, silenceId: 0 };
    const start = (window: StartWindow, pin?: number) =>
      globalBoundaryTimes(full(), boundary, posteriors, () => ({ nucleus: 1, first: -1, last: -1 }), [], pin === undefined ? [] : [[], [pin]], {}, [undefined, window])![1]![0]!;
    expect(start([3, 5])).toBeCloseTo(4, 1);
    expect(start([6, 9])).toBeCloseTo(7, 1);
    expect(start([6, 9], 4)).toBeCloseTo(4, 5);
  });
});
