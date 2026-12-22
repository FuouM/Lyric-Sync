// packages/lyricsync/tests/unit/vsq-import.test.ts
// VSQ parsing and the alignment of its notes with the lyrics, on small files built here.
import { describe, expect, test } from 'bun:test';
import { parseVsq } from '../../src/formats/vsq.ts';
import { parseLyricsText } from '../../src/lyrics/parse.ts';
import { importVsq, type VsqImport } from '../../src/vsq-import.ts';

/** Shift_JIS for ASCII and hiragana (U+3041..U+3093 = 0x829F..0x82F1). */
function sjis(text: string): number[] {
  return [...text].flatMap((ch) => {
    const cp = ch.codePointAt(0)!;
    if (cp < 0x80) return [cp];
    if (cp >= 0x3041 && cp <= 0x3093) return [0x82, 0x9f + (cp - 0x3041)];
    throw new Error(`no Shift_JIS for ${ch} in the test encoder`);
  });
}
const be32 = (n: number): number[] => [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
const vlq = (n: number): number[] => (n < 128 ? [n] : [(n >> 7) | 0x80, n & 0x7f]);
const meta = (type: number, data: number[]): number[] => [0, 0xff, type, ...vlq(data.length), ...data];
const chunk = (events: number[][]): number[] => {
  const body = [...events.flat(), 0, 0xff, 0x2f, 0];
  return [...sjis('MTrk'), ...be32(body.length), ...body];
};

type N = [tick: number, len: number, lyric: string];

/** A VSQ at 120 BPM (480 ticks = 0.5 s). The text is cut every `cut` bytes, so a kana can span two events. */
function vsq(notes: N[], cut = 101): Uint8Array {
  const id = (k: number): string => String(k + 1).padStart(4, '0');
  const text = sjis(
    [
      '[Common]', 'Version=DSB301', 'Name=lead', '[Master]', 'PreMeasure=2', '[EventList]', '0=ID#0000',
      ...notes.map((n, k) => `${n[0]}=ID#${id(k)}`),
      '9999=EOS', '[ID#0000]', 'Type=Singer',
      ...notes.flatMap((n, k) => [`[ID#${id(k)}]`, 'Type=Anote', `Length=${n[1]}`, 'Note#=60', 'Dynamics=64', `LyricHandle=h#${id(k)}`]),
      ...notes.flatMap((n, k) => [`[h#${id(k)}]`, `L0="${n[2]}","x",0.000000,0,0`]),
    ].join('\n') + '\n',
  );
  const events: number[][] = [];
  for (let at = 0; at < text.length; at += cut) events.push(meta(1, [...sjis(`DM:${String(events.length).padStart(4, '0')}:`), ...text.slice(at, at + cut)]));
  const master = chunk([meta(0x51, [0x07, 0xa1, 0x20])]);
  return new Uint8Array([...sjis('MThd'), ...be32(6), 0, 1, 0, 2, 1, 0xe0, ...master, ...chunk(events)]);
}

/** Notes of 480 ticks (0.5 s) one after the other, from tick 0. */
const run = (...kana: string[]): N[] => kana.map((k, i) => [i * 480, 480, k]);
const imported = (notes: N[], lyrics: string, offset = 0) => importVsq(parseVsq(vsq(notes)), parseLyricsText(lyrics, 'ja'), { offset });
const syllables = (r: VsqImport) =>
  r.doc.lines.flatMap((l) => l.words.flatMap((w) => w.sylText.map((t, k) => [t, ...w.syl[k]!, w.sylCalibrated![k]!])));

describe('parseVsq', () => {
  test('reads the notes when a kana is cut between two text events', () => {
    for (const cut of [100, 101]) {
      const v = parseVsq(vsq([[960, 240, 'か'], [480, 480, 'さ']], cut));
      expect(v.preMeasure).toBe(2);
      expect(v.tracks).toEqual([
        {
          name: 'lead',
          notes: [
            { tick: 480, len: 480, pitch: 60, lyric: 'さ', phonemes: 'x', dynamics: 64 },
            { tick: 960, len: 240, pitch: 60, lyric: 'か', phonemes: 'x', dynamics: 64 },
          ],
        },
      ]);
    }
  });

  test('rejects a MIDI file without a VOCALOID track', () => {
    const plain = new Uint8Array([...sjis('MThd'), ...be32(6), 0, 0, 0, 1, 1, 0xe0, ...chunk([])]);
    expect(() => parseVsq(plain)).toThrow('no VOCALOID track');
  });
});

describe('importVsq', () => {
  test('a held vowel extends its syllable, over the offset', () => {
    const r = imported(run('か', 'あ', 'さ'), 'kasa', 1);
    expect(syllables(r)).toEqual([['ka', 1, 2, true], ['sa', 2, 2.5, true]]);
    expect(r.issues).toEqual([]);
  });

  test('a long o is sung as お, and its extra notes hold it', () => {
    const r = imported(run('よ', 'お', 'お', 'な'), 'you na');
    expect(syllables(r)).toEqual([['yo', 0, 0.5, true], ['u', 0.5, 1.5, true], ['na', 1.5, 2, true]]);
    expect(r.issues).toEqual([]);
  });

  test('a closure without a note shares the note before it and is not pinned', () => {
    const r = imported(run('か', 'た'), 'katta');
    expect(syllables(r)).toEqual([['ka', 0, 0.25, false], ['t', 0.25, 0.5, false], ['ta', 0.5, 1, true]]);
    expect(r.issues).toEqual([]);
  });

  test('ad-libs are reported and do not stretch the lyrics', () => {
    const r = imported([...run('きゃ', 'か', 'さ'), [4800, 480, 'あ'], [5280, 480, 'あ']], 'kasa');
    expect(syllables(r)).toEqual([['ka', 0.5, 1, true], ['sa', 1, 1.5, true]]);
    expect(r.issues.map((i) => [i.kind, i.note, i.time, i.line])).toEqual([['extra', 'きゃ', 0, null], ['extra', 'あ', 5, 0], ['extra', 'あ', 5.5, 0]]);
  });

  test('a long ad-lib after the last line does not pull its last syllable away', () => {
    const adlib = Array.from({ length: 12 }, (_, k): N => [4800 + k * 480, 480, 'あ']);
    const r = imported([...run('か', 'さ', 'あ'), ...adlib], 'kasa');
    expect(syllables(r)).toEqual([['ka', 0, 0.5, true], ['sa', 0.5, 1.5, true]]);
    expect(r.issues.map((i) => i.kind)).toEqual(adlib.map(() => 'extra'));
  });

  test('a line of vowels after a long rest does not take the held vowel of the line before it', () => {
    const tail = [0, 1, 2].map((k): N => [9600 + k * 480, 480, 'あ']);
    const r = imported([...run('さ', 'あ', 'あ'), ...tail], 'sa\na|a|a');
    expect(syllables(r)).toEqual([['sa', 0, 1.5, true], ['a', 10, 10.5, true], ['a', 10.5, 11, true], ['a', 11, 11.5, true]]);
    expect(r.issues).toEqual([]);
  });
  test('a different mora is reported and not pinned; the syllables around it are', () => {
    const r = imported(run('か', 'み', 'た'), 'ka|so|ta');
    expect(syllables(r).map((s) => s[3])).toEqual([true, false, true]);
    expect(r.issues.map((i) => [i.kind, i.syllable, i.note])).toEqual([['mismatch', 'so', 'み']]);
  });

  test('fewer notes than lines is an error', () => {
    expect(() => imported(run('か'), 'ka\nsa')).toThrow('too few notes');
  });
});
