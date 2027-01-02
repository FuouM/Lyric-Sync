// The free solve with the words a recogniser heard (<words.json>: { song: [[word, seconds]] }) as evidence for the song-wide alignment, against the
// solve without them. Saved evidence only, no model runs. MUSDB tuning songs, or the held-out ones with HELD=1. Word errors are capped at 1 s.
// usage: bun research/eval/heard_screen.ts <words.json> <constant>=<value>,... ...
import * as fs from 'node:fs';
import * as path from 'node:path';
import { GLOBAL_ALIGN } from '../../packages/lyricsync/src/engine/global_align.ts';
import { boundaryGuide, GUIDED_DESIGN, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { loadEvidence } from '../../packages/lyricsync/src/evidence/index.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import { emptyAnchors } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';
import oovPhones from './musdb_oov.json' with { type: 'json' };

const [wordsFile, ...settings] = process.argv.slice(2);
if (!wordsFile || settings.length === 0) throw new Error('usage: heard_screen.ts <words.json> <constant>=<value>,... ...');
const root = '.cache/musdb';
const ids: string[] = JSON.parse(fs.readFileSync(path.join(root, 'songs.json'), 'utf8'));
const offsets: Record<string, number> = JSON.parse(fs.readFileSync(path.join(root, 'phone_offsets.json'), 'utf8'));
const words: Record<string, Array<[string, number]>> = JSON.parse(fs.readFileSync(wordsFile, 'utf8'));
const oov = new Map(Object.entries(oovPhones));
const g2p = dictionaryG2P('en');
const sum = (xs: number[]): number => xs.reduce((a, b) => a + b, 0);
const variants = ['current', ...settings];
const songs: Array<{ id: string; n: number; errors: number[][] }> = [];
const raw: number[][][] = [];
for (const id of ids.filter((_, i) => i % 2 === (process.env.HELD === '1' ? 1 : 0))) {
  const ws = path.join(root, 'songs', id, 'ws');
  const session = Session.open(ws);
  const evidence = await loadEvidence(path.join(ws, 'evidence'), path.resolve(ws, session.manifest.vocal));
  const truth: Array<[number, number, number]> = JSON.parse(fs.readFileSync(path.join(root, 'songs', id, 'truth.json'), 'utf8'));
  const want = truth.map(([l, w, t]) => {
    const text = session.definition.lines[l]!.words[w]!.w;
    return [l, w, t + (offsets[(oov.get(text)?.split(' ') ?? g2p.getPhones(text))?.[0] ?? ''] ?? offsets['*']!)] as const;
  });
  const heard = words[id]!.map(([w, start]) => ({ w, start }));
  const errors = variants.map((v) => {
    const constants = v === 'current' ? {} : Object.fromEntries(v.split(',').map((kv) => [kv.split('=')[0]!, Number(kv.split('=')[1])]));
    for (const k of Object.keys(constants)) if (!(k in GLOBAL_ALIGN) && !(k in GUIDED_DESIGN)) throw new Error(`unknown constant ${k}`);
    const { lines } = solveGuided({ evidence, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(evidence.boundary), design: { ...constants, beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 }, align: constants, heard });
    return want.map(([l, w, t]) => 1000 * Math.abs(lines[l]!.words[w]!.syl![0]![0] - t));
  });
  raw.push(errors);
  songs.push({ id, n: want.length, errors: errors.map((e) => e.map((x) => Math.min(1000, x))) });
}
console.log(`| song | ${variants.join(' | ')} |\n|${'---|'.repeat(variants.length + 1)}`);
for (const s of songs) console.log(`| ${s.id.slice(0, 28)} | ${s.errors.map((e) => (sum(e) / s.n).toFixed(0)).join(' | ')} |`);
console.log('\n| setting | mean ms | uncapped mean | P95 | P99 | over 300 ms | change ms (95%) | songs better / worse |\n|---|---|---|---|---|---|---|---|');
variants.forEach((v, k) => {
  const all = songs.flatMap((s) => s.errors[k]!);
  const sorted = raw.flatMap((e) => e[k]!).sort((x, y) => x - y);
  const at = (q: number): string => sorted[Math.floor(q * (sorted.length - 1))]!.toFixed(0);
  const d = songs.map((s) => ({ sum: sum(s.errors[k]!) - sum(s.errors[0]!), n: s.n }));
  const ratio = (r: typeof d): number => sum(r.map((x) => x.sum)) / sum(r.map((x) => x.n));
  let seed = 1;
  const rand = (): number => (seed = (seed * 48271) % 2147483647) / 2147483647;
  const boot = Array.from({ length: 4000 }, () => ratio(d.map(() => d[Math.floor(rand() * d.length)]!))).sort((x, y) => x - y);
  console.log(`| ${v} | ${(sum(all) / all.length).toFixed(1)} | ${(sum(sorted) / sorted.length).toFixed(0)} | ${at(0.95)} | ${at(0.99)} | ${((100 * all.filter((x) => x > 300).length) / all.length).toFixed(1)}% | ${ratio(d).toFixed(1)} (${boot[100]!.toFixed(1)} to ${boot[3899]!.toFixed(1)}) | ${d.filter((x) => x.sum / x.n < -0.3).length} / ${d.filter((x) => x.sum / x.n > 0.3).length} |`);
});
