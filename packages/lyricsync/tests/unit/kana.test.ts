// packages/lyricsync/tests/unit/kana.test.ts
// Japanese text -> romaji lyrics (src/lyrics/kana.ts). The kana tables and the word spelling run without Mecari; the last block
// runs the real Mecari WebAssembly build when `bun run fetch-models` has put it in models/mecari/ (CI sets MECARI_REQUIRED=1 so
// it cannot skip there).
import { describe, expect, test } from 'bun:test';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { dictionaryG2P } from '../../src/lyrics/dictionary.ts';
import { convertJapaneseLyrics, hasJapaneseScript, kanaMorae, lyricWord, plainRomaji, type JapaneseReader, type KanaWord } from '../../src/lyrics/kana.ts';
import { japaneseLyricsToRomaji, MECARI_FILES } from '../../src/lyrics/kana-node.ts';
import { lintLyricsText, parseLyricsText } from '../../src/lyrics/parse.ts';
import { packageRoot } from '../../src/paths.ts';

const g2p = dictionaryG2P('ja');
const morae = (kana: string) => kanaMorae(kana).map((m) => m.text);
const word = (kana: string) => lyricWord(kanaMorae(kana), g2p);

/** The syllables and phones the parser gives a converted lyrics text, line by line. */
function parsed(text: string) {
  expect(lintLyricsText(text, 'ja', {})).toEqual([]);
  const def = parseLyricsText(text, 'ja', {}).definition;
  return def.lines.map((l) => ({
    syllables: l.words.flatMap((w) => w.syllables.map((s) => s.replace(/[()]/g, ''))),
    phones: l.words.flatMap((w) => w.phones ?? g2p.phonesForWord(w.w) ?? []),
  }));
}

describe('kanaMorae', () => {
  test('spells morae as the dictionary does (Hepburn: shi, chi, tsu, fu, ji)', () => {
    expect(morae('しちつふじぢづを')).toEqual(['shi', 'chi', 'tsu', 'fu', 'ji', 'ji', 'zu', 'o']);
    expect(morae('きゃしゅちょじゃ')).toEqual(['kya', 'shu', 'cho', 'ja']);
    expect(morae('ふぁてぃでぃうぃ')).toEqual(['fa', 'ti', 'di', 'wi']);
  });

  test('reads katakana like hiragana', () => {
    expect(morae('ラブソング')).toEqual(['ra', 'bu', 'so', 'n', 'gu']);
    expect(morae('ヴァイオリン')).toEqual(['va', 'i', 'o', 'ri', 'n']);
  });

  test('a long vowel mark repeats the vowel as its own mora; っ is a closure', () => {
    expect(morae('とーきょー')).toEqual(['to', 'o', 'kyo', 'o']);
    expect(morae('がっこー')).toEqual(['ga', 'cl', 'ko', 'o']);
  });

  test('every mora is an entry of the Japanese dictionary', () => {
    const all = 'あいうえおかきくけこがぎぐげごさしすせそざじずぜぞたちつてとだぢづでどなにぬねのはひふへほばびぶべぼぱぴぷぺぽまみむめもやゆよらりるれろわをんゔ'
      + 'きゃきゅきょしゃしゅしょちゃちゅちょにゃにゅにょひゃひゅひょみゃみゅみょりゃりゅりょぎゃぎゅぎょじゃじゅじょびゃびゅびょぴゃぴゅぴょ'
      + 'ふぁふぃふぇふぉうぃうぇうぉいぇてぃとぅでぃどぅてゅでゅつぁつぃつぇつぉしぇじぇちぇくぁぐぁゔぁゔぃゔぇゔぉ';
    for (const m of kanaMorae(all)) expect(g2p.phonesForWord(m.text)).not.toBeNull();
  });
});

describe('lyricWord', () => {
  test('plain romaji when the automatic split gives the same morae', () => {
    expect(word('とーきょー')).toBe('tookyoo');
    expect(word('きって')).toBe('kitte');
    expect(word('まっちゃ')).toBe('maccha');
    expect(word('ふたり')).toBe('futari');
    expect(plainRomaji(kanaMorae('あっ'))).toBe('acl');
  });

  test('writes the morae and phones out where the plain romaji would read differently', () => {
    expect(word('かんい')).toBe('ka|n|i'); // "kani" reads かに
    expect(word('きんよう')).toBe('ki|n|yo|u{ki|n|yo|u}'); // "kinyou" reads きにょう, with other phones
    expect(word('こんにちわ')).toBe('ko|n|ni|chi|wa{ko|n|ni|chi|wa}'); // "konnichiwa" would make ん a closure
  });

  test('the parser reads every word back as its morae with the intended phones', () => {
    const lines = parsed([word('かんい'), word('こんにちわ'), word('がっこー'), word('あっ')].join(' '));
    expect(lines[0]!.syllables).toEqual(['ka', 'n', 'i', 'ko', 'n', 'ni', 'chi', 'wa', 'ga', 'k', 'ko', 'o', 'a', 'cl']);
    expect(lines[0]!.phones.join(' ')).toBe('k a n i k o n n i ch i w a g a cl k o o a cl');
  });
});

describe('convertJapaneseLyrics', () => {
  // A stand-in for Mecari: a fixed reading per surface, split on spaces.
  const readings: Record<string, KanaWord> = {
    君: { surface: '君', pron: 'きみ', foreign: false },
    の: { surface: 'の', pron: 'の', foreign: false },
    声: { surface: '声', pron: 'こえ', foreign: false },
    は: { surface: 'は', pron: 'わ', foreign: false },
    LOVE: { surface: 'LOVE', pron: 'らぶ', foreign: true },
    '、': { surface: '、', pron: '', foreign: false },
    今日: { surface: '今日', pron: 'きょー', foreign: false },
    ねえ: { surface: 'ねえ', pron: 'ねー', foreign: false },
  };
  const reader: JapaneseReader = {
    read: (text) => text.split(/\s+/).filter(Boolean).map((s) => readings[s] ?? { surface: s, pron: s, foreign: false }),
  };

  test('converts the Japanese lines and keeps headers, comments and romaji lines', () => {
    const text = '[Verse 1]\n君 の 声 は 、\n# a comment\nkoyoi wa\n\n今日 LOVE (ねえ)\r\n';
    const out = convertJapaneseLyrics(text, reader, g2p);
    expect(out.text).toBe('[Verse 1]\nkimi no koe wa\n# a comment\nkoyoi wa\n\nkyoo rabu (nee)\r\n');
    expect(out.changed.map((c) => [c.lineNo, c.after, c.foreign])).toEqual([
      [1, 'kimi no koe wa', []],
      [5, 'kyoo rabu (nee)', ['LOVE']],
    ]);
    expect(parsed(out.text).map((l) => l.syllables)).toEqual([
      ['ki', 'mi', 'no', 'ko', 'e', 'wa'],
      ['ko', 'yo', 'i', 'wa'],
      ['kyo', 'o', 'ra', 'bu', 'ne', 'e'],
    ]);
  });

  test('full-width parentheses mark backing vocals too, and braced words keep their phones', () => {
    const r: JapaneseReader = { read: (t) => (t.trim() ? [{ surface: t, pron: 'こんにちわ', foreign: false }] : []) };
    const out = convertJapaneseLyrics('こんにちは（こんにちは）', r, g2p);
    expect(out.text).toBe('ko|n|ni|chi|wa{ko|n|ni|chi|wa} (ko|n|ni|chi|wa){ko|n|ni|chi|wa}');
    expect(parsed(out.text)[0]!.syllables).toEqual(['ko', 'n', 'ni', 'chi', 'wa', 'ko', 'n', 'ni', 'chi', 'wa']);
  });

  test('hasJapaneseScript', () => {
    expect(hasJapaneseScript('koyoi wa')).toBe(false);
    expect(hasJapaneseScript('今宵は')).toBe(true);
    expect(hasJapaneseScript('ｶﾀｶﾅ')).toBe(true);
  });
});

const mecariDir = path.join(packageRoot(), 'models', 'mecari');
const haveMecari = Object.values(MECARI_FILES).every((f) => fs.existsSync(path.join(mecariDir, f)));
if (!haveMecari && process.env.MECARI_REQUIRED === '1') throw new Error(`MECARI_REQUIRED=1 but ${mecariDir} lacks the Mecari files (bun run fetch-models).`);

describe.skipIf(!haveMecari)('Mecari (WebAssembly)', () => {
  const syllables = async (text: string) => parsed((await japaneseLyricsToRomaji(text)).text)[0]!;

  test('reads kanji with the spoken pronunciation: particles as sung, long vowels as morae', async () => {
    expect((await syllables('東京へ行く')).syllables).toEqual(['to', 'o', 'kyo', 'o', 'e', 'i', 'ku']);
    expect((await syllables('君の名は')).syllables).toEqual(['ki', 'mi', 'no', 'na', 'wa']);
  }, 60_000);

  test('closures and ん keep their own morae and phones', async () => {
    const s = await syllables('学校で、こんにちは');
    expect(s.syllables).toEqual(['ga', 'k', 'ko', 'o', 'de', 'ko', 'n', 'ni', 'chi', 'wa']);
    expect(s.phones.join(' ')).toBe('g a cl k o o d e k o n n i ch i w a');
  }, 60_000);

  test('numbers are read out', async () => {
    expect((await syllables('2人で')).syllables).toEqual(['fu', 'ta', 'ri', 'de']);
  }, 60_000);

  test('English words become kana and are listed for review; romaji lines are left alone', async () => {
    const out = await japaneseLyricsToRomaji('[Chorus]\nI love you 愛してる\nkoyoi wa\n');
    expect(out.changed).toHaveLength(1);
    expect(out.changed[0]!.foreign.length).toBeGreaterThan(0);
    expect(out.text.split('\n')[2]).toBe('koyoi wa');
    expect(parsed(out.text)[0]!.syllables.slice(-5)).toEqual(['a', 'i', 'shi', 'te', 'ru']);
    console.log(`MECARI_SAMPLE ${JSON.stringify(out.changed)}`);
  }, 60_000);
});
