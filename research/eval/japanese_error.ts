// Heard Japanese lyrics (draft_japanese.py) against the real ones, both as morae in romaji: wrong or missed and extra. usage: bun research/eval/japanese_error.ts <json>...
import * as fs from 'node:fs';
import { japaneseLyricsToRomaji } from '../../packages/lyricsync/src/lyrics/index.ts';
const morae = (t: string): string[] => t.toLowerCase().replace(/[^a-z]/g, '').match(/(?:[kgsztdnhbpmyrwfjcv]*(?:sh|ch|ts)?[yh]?[aiueo])|n|cl/g) ?? [];
let W = 0, X = 0, N = 0;
for (const f of process.argv.slice(2)) for (const [id, s] of Object.entries(JSON.parse(fs.readFileSync(f, 'utf8')) as Record<string, { heard: string; truth: string }>)) {
  const r = await japaneseLyricsToRomaji(s.heard.replace(/[。、？！「」?!,.]/g, '\n'));
  const text = r.text;
  const a = morae(s.truth.replace(/\bcl\b/g, '')), b = morae(text);
  const d = Array.from({ length: a.length + 1 }, (_, i) => Int32Array.from({ length: b.length + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) d[i]![j] = Math.min(d[i - 1]![j]! + 1, d[i]![j - 1]! + 1, d[i - 1]![j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1));
  let i = a.length, j = b.length, w = 0, x = 0;
  while (i || j) { if (i && j && d[i]![j] === d[i - 1]![j - 1]! + (a[i - 1] === b[j - 1] ? 0 : 1)) { w += a[i - 1] === b[j - 1] ? 0 : 1; i--; j--; } else if (i && d[i]![j] === d[i - 1]![j]! + 1) { w++; i--; } else { x++; j--; } }
  W += w; X += x; N += a.length;
  console.log(`${id}: ${a.length} morae, ${(100 * w / a.length).toFixed(0)}% wrong or missed, ${(100 * x / a.length).toFixed(0)}% extra | ${text.replaceAll('\n', ' / ').slice(0, 150)}`);
}
console.log(`all: ${(100 * W / N).toFixed(1)}% wrong or missed, ${(100 * X / N).toFixed(1)}% extra`);
