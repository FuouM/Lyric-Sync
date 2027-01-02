// What the wizard's check (web/server/wizard.ts checkLyrics) says today about text as it is pasted from a lyrics site, kind by kind.
import { checkLyrics } from '../../packages/lyricsync/web/server/wizard.ts';
const body = 'walking down the road\nsinging to the moon';
const cases: Array<[string, string, 'en' | 'ja']> = [
  ['[Chorus x2]', `[Chorus x2]\n${body}`, 'en'],
  ['"Chorus:" line', `Chorus:\n${body}`, 'en'],
  ['"(x2)" after a line', `walking down the road (x2)\nsinging to the moon`, 'en'],
  ['"x2" line', `${body}\nx2`, 'en'],
  ['"(Repeat chorus)" line', `${body}\n(Repeat chorus)`, 'en'],
  ['credit line', `Written by John Smith\n${body}`, 'en'],
  ['"12 Contributors" line', `12 Contributors\n${body}`, 'en'],
  ['"Embed" glued to the end', `${body}5Embed`, 'en'],
  ['numeral 2', `2 hearts\n${body}`, 'en'],
  ['dash as a word', `walking - down the road`, 'en'],
  ['curly apostrophe', `don\u2019t walk away`, 'en'],
  ['ellipsis, em dash', `walking\u2026 down\u2014the road`, 'en'],
  ['LRC time tags', `[00:12.50] walking down the road\n[00:15.00] singing to the moon`, 'en'],
  ['kanji and kana', '今宵風吹き抜ける丘の上', 'ja'],
  ['full-width header', '［サビ］\nkoyoi kaze', 'ja'],
  ['【サビ】', '【サビ】\nkoyoi kaze', 'ja'],
];
for (const [name, text, language] of cases) {
  const r = checkLyrics(text, language, {});
  console.log(`| ${name} | ${r.ok ? 'accepted' : 'refused'} | ${r.lines} lines, sections ${JSON.stringify(r.sections.map((s) => s.name))} | ${r.issues.map((i) => `${i.word ? `"${i.word}" ` : ''}${i.unknown ? 'not in the dictionary' : i.message}`).join('; ').slice(0, 170)} |`);
}
