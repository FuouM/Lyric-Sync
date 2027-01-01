// packages/lyricsync/tests/unit/draft.test.ts
import { describe, expect, test } from 'bun:test';
import { draftText, songPieces, wordsOfTokens, type DraftWord } from '../../src/draft.ts';

const RATE = 44100;
const word = (w: string, start: number, opensPhrase = false): DraftWord => ({ w, start, opensPhrase });

describe('wordsOfTokens', () => {
  test('joins word pieces, drops punctuation and lone marks', () => {
    const words = wordsOfTokens([
      { text: '\u2581Don', time: 1 },
      { text: '\u2019', time: 1.04 },
      { text: 't', time: 1.08 },
      { text: '\u2581stop', time: 1.5 },
      { text: ',', time: 1.6 },
      { text: '\u2581', time: 2 },
      { text: '.', time: 2.1 },
      { text: "\u2581I'm", time: 3 },
    ]);
    expect(words).toEqual([word("Don't", 1, true), word('stop', 1.5), word("I'm", 3)]);
  });

  test('a first piece without a word mark still starts a word', () => {
    expect(wordsOfTokens([{ text: 'ing', time: 0.5 }])).toEqual([word('ing', 0.5)]);
  });

  test('nothing heard', () => {
    expect(wordsOfTokens([])).toEqual([]);
  });
});

describe('draftText', () => {
  test('breaks lines at pauses and stanzas at long ones', () => {
    const words = [word('a', 0), word('b', 0.3), word('c', 0.6), word('d', 2), word('e', 2.3), word('f', 2.6), word('g', 9), word('h', 9.3)];
    expect(draftText(words)).toBe('a b c\nd e f\n\ng h');
  });

  test('slow singing is not broken into single words', () => {
    expect(draftText([0, 1.5, 3, 4.5, 6].map((t) => word('la', t)))).toBe('la la la la la');
  });

  test('a capital letter breaks at a shorter pause', () => {
    const at = (opensPhrase: boolean) => draftText([word('a', 0), word('b', 0.3), word('c', 0.6), word('D', 1.4, opensPhrase), word('e', 1.7)]);
    expect(at(false)).toBe('a b c D e');
    expect(at(true)).toBe('a b c\nD e');
  });

  test('no words and one word', () => {
    expect(draftText([])).toBe('');
    expect(draftText([word('oh', 3)])).toBe('oh');
  });
});

describe('songPieces', () => {
  const tone = (seconds: number, quiet: ReadonlyArray<[number, number]> = []): Float32Array => {
    const x = Float32Array.from({ length: Math.round(seconds * RATE) }, (_, i) => 0.3 * Math.sin(i * 0.05));
    for (const [from, to] of quiet) x.fill(0, from * RATE, to * RATE);
    return x;
  };

  test('cuts inside a pause, covers the whole song and keeps pieces short', () => {
    const pieces = songPieces(tone(50, [[18, 18.5]]));
    expect(pieces[0]![0]).toBe(0);
    expect(pieces[0]![1] / RATE).toBeWithin(18, 18.5);
    for (let i = 1; i < pieces.length; i++) expect(pieces[i]![0]).toBe(pieces[i - 1]![1]);
    expect(pieces[pieces.length - 1]![1]).toBe(50 * RATE);
    for (const [from, to] of pieces) expect((to - from) / RATE).toBeLessThanOrEqual(24);
  });

  test('leaves out silent pieces', () => {
    const pieces = songPieces(tone(70, [[10, 60]]));
    expect(pieces.length).toBeGreaterThan(0);
    const heard = pieces.reduce((n, [from, to]) => n + (to - from), 0) / RATE;
    expect(heard).toBeLessThan(50);
    for (const t of [5, 65]) expect(pieces.some(([from, to]) => t * RATE >= from && t * RATE < to)).toBe(true);
  });

  test('silence and an empty file have no pieces', () => {
    expect(songPieces(new Float32Array(30 * RATE))).toEqual([]);
    expect(songPieces(new Float32Array(0))).toEqual([]);
  });
});
