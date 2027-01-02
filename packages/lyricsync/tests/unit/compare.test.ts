// packages/lyricsync/tests/unit/compare.test.ts
// Lyrics against heard words: a small song sung at one word every 0.4 s, heard with or without mistakes.
import { describe, expect, test } from 'bun:test';
import { heardMorae, heardWords, type DraftWord } from '../../src/draft.ts';
import { addHeardStarts, compareWithHeard, parseHeardSong, type HeardSong } from '../../src/lyrics/compare.ts';
import { parseLyricsText } from '../../src/lyrics/parse.ts';

const VERSE_1 = ['walking down the empty river road', 'nobody remembers where the morning goes'];
const CHORUS = ['carry me over the silver mountain', 'sing me a story about tomorrow'];
const VERSE_2 = ['seven yellow candles in the window', 'grandmother whispers to the garden stone'];
const SUNG = [...VERSE_1, ...CHORUS, ...VERSE_2, ...CHORUS];
const WORD_SEC = 0.4;
const LINE_PAUSE = 1.6;

/** The lines sung one after the other, and when each starts. */
function sing(lines: readonly string[]): { heard: HeardSong; starts: number[] } {
  const words: DraftWord[] = [];
  const starts: number[] = [];
  let t = 2;
  for (const l of lines) {
    starts.push(t);
    for (const w of l.split(' ')) {
      words.push({ w, start: t, opensPhrase: false });
      t += WORD_SEC;
    }
    t += LINE_PAUSE;
  }
  return { heard: { language: 'en', units: heardWords(words, 2.5), voiced: '1'.repeat(Math.ceil(t * 10)) }, starts };
}
const withInsert = (text: string, insert: { at: number; text: string }) => text.slice(0, insert.at) + insert.text + text.slice(insert.at);

describe('compareWithHeard', () => {
  const { heard } = sing(SUNG);

  test('complete lyrics: every line is placed and nothing is missing', () => {
    expect(compareWithHeard(SUNG.join('\n'), {}, heard)).toEqual({ lines: 8, placed: 8, unclear: false, missing: [], unsung: [] });
  });

  test('a chorus that is written only once is offered in the words of the lyrics, and inserting it completes them', () => {
    const text = `[Verse 1]\n${VERSE_1.join('\n')}\n\n[Chorus]\n${CHORUS.join('\n')}\n\n[Verse 2]\n${VERSE_2.join('\n')}\n`;
    const { missing } = compareWithHeard(text, {}, heard);
    expect(missing.length).toBe(1);
    expect(missing[0]!.repeats).toEqual({ from: 2, to: 4 });
    expect(missing[0]!.text).toBe(CHORUS.join('\n'));
    expect(missing[0]!.asHeard).toBe(false);
    const full = withInsert(text, missing[0]!.insert);
    expect(full).toBe(`${text.trimEnd()}\n\n${CHORUS.join('\n')}\n`);
    expect(compareWithHeard(full, {}, heard).missing).toEqual([]);
  });

  test('a passage left out in the middle goes back before the header that follows it', () => {
    const text = `${[...VERSE_1, ...CHORUS].join('\n')}\n\n[Chorus]\n${CHORUS.join('\n')}`;
    const { missing } = compareWithHeard(text, {}, heard);
    expect(missing.map((m) => m.text)).toEqual([VERSE_2.join('\n')]);
    expect(withInsert(text, missing[0]!.insert)).toBe(`${[...VERSE_1, ...CHORUS].join('\n')}\n\n${VERSE_2.join('\n')}\n\n[Chorus]\n${CHORUS.join('\n')}`);
  });

  test('singing before the first line goes above it, under its header', () => {
    const text = `[Chorus]\n${[...CHORUS, ...VERSE_2, ...CHORUS].join('\n')}`;
    const { missing } = compareWithHeard(text, {}, heard);
    expect(withInsert(text, missing[0]!.insert)).toBe(`[Chorus]\n${VERSE_1.join('\n')}\n\n${[...CHORUS, ...VERSE_2, ...CHORUS].join('\n')}`);
  });

  test('next to a line that was hardly heard, a passage goes to the stanza break and not into the stanza', () => {
    // A chorus sung twice is missing, and two of the six words of the second verse's first line are heard.
    const { heard: misheard } = sing([...VERSE_1, ...CHORUS, ...CHORUS, 'oh my in the', VERSE_2[1]!]);
    const text = `${VERSE_1.join('\n')}\n\n${VERSE_2.join('\n')}`;
    const { missing } = compareWithHeard(text, {}, misheard);
    expect(missing.length).toBe(1);
    expect(withInsert(text, missing[0]!.insert)).toBe(`${VERSE_1.join('\n')}\n\n${missing[0]!.text}\n\n${VERSE_2.join('\n')}`);
  });

  test('a verse that is not sung is pointed out', () => {
    const extra = ['captain of the broken orchestra', 'purple elephants are dancing every thursday'];
    const { heard: close } = sing(SUNG.slice(0, 4));
    const { unsung } = compareWithHeard([...VERSE_1, ...extra, ...CHORUS].join('\n'), {}, { ...close, voiced: '1'.repeat(400) });
    expect(unsung).toEqual([{ from: 2, to: 4 }]);
  });

  test('the lyrics of another song: unclear, and no line is called unsung', () => {
    const r = compareWithHeard('bright copper kettles and warm woolen mittens\nbrown paper packages tied up with strings', {}, heard);
    expect(r.unclear).toBe(true);
    expect(r.unsung).toEqual([]);
    expect(r.placed).toBe(0);
  });

  test('text without lines, and words no dictionary knows, are no error', () => {
    expect(compareWithHeard('# nothing\n\n[Verse]', {}, heard).lines).toBe(0);
    expect(compareWithHeard(`xqzt 12 ${SUNG[0]}\n${SUNG.slice(1).join('\n')}`, {}, heard).placed).toBe(8);
  });
});

describe('addHeardStarts', () => {
  const { heard, starts } = sing(SUNG);
  const text = SUNG.join('\n');

  test('each window holds the start of its line, with a repeated chorus too', () => {
    const { definition } = parseLyricsText(text, 'en');
    expect(addHeardStarts(definition, text, {}, heard)).toBe(8);
    definition.lines.forEach((l, k) => {
      expect(l.startsIn![0]!).toBeLessThanOrEqual(starts[k]!);
      expect(l.startsIn![1]!).toBeGreaterThanOrEqual(starts[k]!);
    });
  });

  test('a time on a header stays, and heard starts on the wrong side of it are left out', () => {
    const marked = `[Verse] @ 1:30\n${text}`;
    const { definition } = parseLyricsText(marked, 'en');
    expect(addHeardStarts(definition, marked, {}, heard)).toBe(0);
    expect(definition.lines.map((l) => l.startsIn)).toEqual([[85, 95], ...new Array(7).fill(undefined)]);
  });

  test('words heard in another language are not used', () => {
    const { definition } = parseLyricsText(text, 'en');
    expect(addHeardStarts(definition, text, {}, { ...heard, language: 'ja' })).toBe(0);
  });
});

describe('heard Japanese', () => {
  // Stands in for Mecari: two words per line.
  const KANA: Record<string, string> = { 夜空: 'よぞら', に: 'に', 星: 'ほし', が: 'が' };
  const reader = { read: (t: string) => (t.match(/夜空|に|星|が/g) ?? []).map((surface) => ({ surface, pron: KANA[surface]!, foreign: false })) };
  const words: DraftWord[] = [['夜', 10], ['空', 10.4], ['に', 10.9], ['星', 13], ['が', 13.4]].map(([w, start]) => ({ w: w as string, start: start as number, opensPhrase: false }));

  test('morae share the time of their word, and words and lines are marked', () => {
    const units = heardMorae(words, 0, reader);
    expect(units.map((u) => u.sound)).toEqual(['yo', 'zo', 'ra', 'ni', 'ho', 'shi', 'ga']);
    expect(units.map((u) => Number(u.start.toFixed(2)))).toEqual([10, 10.25, 10.5, 10.9, 13, 13.2, 13.4]);
    expect(units.flatMap((u) => (u.word === undefined ? [] : [`${u.line ? '/' : ''}${u.word}`]))).toEqual(['/yozora', 'ni', '/hoshi', 'ga']);
  });
});

describe('parseHeardSong', () => {
  test('takes what it is given back, and refuses anything else', () => {
    const { heard } = sing(SUNG.slice(0, 1));
    expect(parseHeardSong(JSON.parse(JSON.stringify(heard)))).toEqual(heard);
    for (const bad of [null, {}, { ...heard, language: 'de' }, { ...heard, voiced: '012' }, { ...heard, units: [{ sound: 'a' }] }]) expect(() => parseHeardSong(bad)).toThrow('heard words');
  });
});
