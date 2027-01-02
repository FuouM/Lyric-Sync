// The product's matcher (src/lyrics/match-heard.ts) against the prototype on every case of the study, and the product's own path (heardWords,
// heardMorae, addHeardStarts, compareWithHeard) on the songs' complete lyrics. Saved drafts only, no model runs but Mecari.
// usage: bun product.ts      (from the scratch folder; finds the checkout and the saved songs beside it)
import * as fs from 'node:fs';
import * as path from 'node:path';
import { makeCases } from './cases.ts';
import { loadSongs } from './lib.ts';
import { matchPasted as prototype } from './matcher.ts';
import { matchPasted } from '../../packages/lyricsync/src/lyrics/match-heard.ts';
import { addHeardStarts, compareWithHeard } from '../../packages/lyricsync/src/lyrics/compare.ts';
import { heardMorae, heardWords } from '../../packages/lyricsync/src/draft.ts';
import { loadMecariReader } from '../../packages/lyricsync/src/lyrics/kana-node.ts';
import { parseLyricsText } from '../../packages/lyricsync/src/lyrics/parse.ts';
import type { LyricsDefinition } from '../../packages/lyricsync/src/types.ts';
const CACHE = 'K:/REALAI/Lyric-Sync-exp/.cache', HERE = `${CACHE}/pasted`;
process.env.APP = '1';
const songs = await loadSongs('all');
let same = 0, other = 0;
const EVERY = 6; // a sixth of the cases: all of them take over 5 minutes
for (const [n, c] of makeCases(songs).entries()) {
  if (n % EVERY !== 0) continue;
  const pasted = c.lines.map((l) => l.units);
  const a = prototype(c.song.heard, pasted, {}, c.song.singing);
  const { heardShare: _, ...b } = matchPasted(c.song.heard, pasted, c.song.singing);
  if (JSON.stringify(a) === JSON.stringify(b)) same++;
  else other++;
}
console.log(`matcher: ${same} cases the same, ${other} different`);
const reader = await loadMecariReader();
const ja = JSON.parse(fs.readFileSync(`${CACHE}/ja_app_cpu.json`, 'utf8'));
const groups: Record<string, [number, number, number, number]> = {};
for (const s of songs) {
  const file = `${HERE}/heard/${s.id}.json`;
  const words = s.group === 'ja' ? (ja[s.id] ?? JSON.parse(fs.readFileSync(file, 'utf8'))).words : fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')).words : null;
  if (!words) continue;
  const language = s.group === 'ja' ? 'ja' : 'en';
  const voiced = Array.from({ length: 6000 }, (_, i) => (s.singing(i / 10, (i + 1) / 10) > 0.05 ? '1' : '0')).join('');
  const heard = { language: language as 'ja' | 'en', units: language === 'ja' ? heardMorae(words, 0, reader) : heardWords(words, 2.5), voiced };
  const text = s.lines.map((l) => l.text).join('\n');
  let definition: LyricsDefinition;
  try { definition = parseLyricsText(text, language).definition; } catch (e) { definition = { language, lines: s.lines.map((l, index) => ({ index, text: l.text, words: [] })) }; }
  const t = performance.now();
  addHeardStarts(definition, text, {}, heard);
  const ms = performance.now() - t;
  const g = (groups[s.group] ??= [0, 0, 0, 0]);
  s.lines.forEach((l, i) => { const at = l.start; if (at === null) return; const w = definition.lines[i]!.startsIn; if (!w) g[2]++; else if ((w[0] === null || at >= w[0] - 0.01) && (w[1] === null || at <= w[1] + 0.01)) g[0]++; else g[1]++; });
  g[3] = Math.max(g[3], ms);
  if (process.env.SHOW === s.id) console.log(JSON.stringify(compareWithHeard(text, {}, heard), null, 1).slice(0, 2500));
}
for (const [k, [good, bad, none, ms]] of Object.entries(groups)) console.log(`${k}: complete lyrics, windows right ${good}, wrong ${bad}, none ${none}; slowest ${ms.toFixed(0)} ms`);
