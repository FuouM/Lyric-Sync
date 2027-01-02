// packages/lyricsync/tests/unit/cleanup.test.ts
import { describe, expect, test } from 'bun:test';
import { cleanPastedLyrics } from '../../src/lyrics/cleanup.ts';

const cleaned = (text: string, language: 'en' | 'ja' = 'en') => {
  const { text: out } = cleanPastedLyrics(text, language);
  expect(cleanPastedLyrics(out, language).changes).toEqual([]); // nothing is left to do
  return out;
};

describe('cleanPastedLyrics', () => {
  test('a page copied from a lyrics website becomes lyrics', () => {
    const page = [
      '12 ContributorsMy Song Lyrics', '[Verse 1: Jane]', 'I was walking… down—the street', '“Hello,” she said', '', 'Chorus:', 'We are the moon (x2)', 'And I’m the sun', '',
      'You might also like', '[Verse 2]', '♪ la la la ♪', '', '(Repeat Chorus)', '', 'Written by John Smith & Co', '5Embed',
    ].join('\n');
    const chorus = ['[Chorus]', 'We are the moon', 'We are the moon', "And I'm the sun"];
    expect(cleaned(page)).toBe(['[Verse 1: Jane]', 'I was walking... down the street', '"Hello," she said', '', ...chorus, '', '[Verse 2]', 'la la la', '', ...chorus, '', '# Written by John Smith & Co'].join('\n'));
  });

  test('an .lrc file loses its tags and timestamps', () => {
    expect(cleaned('[ar:Someone]\n[00:12.50]First line\n[00:15.20] <00:15.20> Second <00:16.00> line\n[00:20.00]\n[01:02]Rock & roll')).toBe('First line\nSecond line\nRock and roll');
  });

  test('a repeated section is written out after its own stanza', () => {
    expect(cleaned('[Chorus x2]\nla la\nda da\n\nhey you')).toBe('[Chorus]\nla la\nda da\n\n[Chorus]\nla la\nda da\n\nhey you');
    expect(cleaned('[Outro] (x3)\nbye')).toBe('[Outro]\nbye\n\n[Outro]\nbye\n\n[Outro]\nbye');
    expect(cleaned('la la (x0)\n[Outro x1]\nbye')).toBe('la la\n[Outro]\nbye');
    expect(cleaned('la la\nda da\nx2')).toBe('la la\nda da\n\nla la\nda da');
  });

  test('a repeat of a section that is not in the text is kept as a comment', () => {
    expect(cleaned('la la\n(Repeat Chorus)')).toBe('la la\n# (Repeat Chorus)');
  });

  test('Japanese brackets, headings and credits', () => {
    expect(cleaned('作詞：だれか\n【サビ】\n街明かり　（ああ）\n\nサビ\nmachiakari ×2', 'ja')).toBe('# 作詞：だれか\n[サビ]\n街明かり (ああ)\n\n[サビ]\nmachiakari\nmachiakari');
  });

  test('sung words that look like headings or credits, and the editor markup, stay', () => {
    const text = '[Verse 1] @ 0:12\nre|con|cil|i|a|tion (oh)\nfoom {f | uw}\nbreak\nhook\n(break)\nmusic by the river\nVerse of love\nI  have two  spaces\n# a comment (x2)\n@pron foo = f uw';
    expect(cleanPastedLyrics(text, 'en')).toEqual({ text, changes: [] });
  });

  test('each change says where it is in the new text', () => {
    const { text, changes } = cleanPastedLyrics('[ti:Song]\nhey (x3)\nBridge:\nyou', 'en');
    const lines = text.split('\n');
    for (const c of changes) expect(lines.slice(c.lineNo, c.lineNo + c.after.length)).toEqual(c.after);
    expect(changes.map((c) => c.before)).toEqual(['[ti:Song]', 'hey (x3)', 'Bridge:']);
  });
});
