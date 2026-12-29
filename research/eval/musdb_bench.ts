// The 44-song English benchmark (musdb_build.py): free guided solve of every song with each evidence variant, word starts against the labels.
//   bun research/eval/musdb_bench.ts prepare <root>                      workspaces and evidence (GPU), and <root>/manifest.json
//   bun research/eval/musdb_bench.ts run <root> [--alt <name>=<dir>]... [--guide <dir>]...  the table (see evidence_variants.ts)
// No beats: the songs' tempi are not known, so the beat and eighth votes, the beat phase and the snap are off for every variant.
// Error = |word start - label| capped at 1 s. The labels mark the first consonant 200 ms off, the solver the vowel: a median offset per
// initial phone, fitted on the shipped variant and the tuning songs (every second one), is removed from every variant alike.
// The interval is a paired bootstrap over songs of the difference to "shipped".
import * as fs from 'node:fs';
import * as path from 'node:path';
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import { emptyAnchors } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';
import oovPhones from './musdb_oov.json' with { type: 'json' };
import { evidenceVariants } from './evidence_variants.ts';

const [command, rootArg] = process.argv.slice(2);
if (!rootArg || (command !== 'prepare' && command !== 'run')) throw new Error('usage: musdb_bench.ts prepare|run <root> [--alt name=dir]');
const root = path.resolve(rootArg);
const ids: string[] = JSON.parse(fs.readFileSync(path.join(root, 'songs.json'), 'utf8'));
const oov = new Map(Object.entries(oovPhones));
const NO_BEATS = { beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 };

if (command === 'prepare') {
  const beats = path.join(root, 'beats.json');
  fs.writeFileSync(beats, JSON.stringify({ beats: Array.from({ length: 1400 }, (_, i) => i * 0.5) }));
  for (const id of ids) {
    const dir = path.join(root, 'songs', id);
    const lyrics = path.join(dir, 'lyrics.json');
    const lines = fs.readFileSync(path.join(dir, 'lyrics.txt'), 'utf8').trim().split('\n');
    fs.writeFileSync(lyrics, JSON.stringify({ language: 'en', lines: lines.map((l) => ({ words: l.split(' ').map((w) => (oov.has(w) ? { w, phones: oov.get(w)!.split(' ') } : w)) })) }));
    const ws = path.join(dir, 'ws');
    const session = fs.existsSync(path.join(ws, 'lyricsync.json')) ? Session.open(ws)
      : Session.init({ dir: ws, vocalPath: path.join(dir, 'vocal.wav'), lyricsPath: lyrics, language: 'en', beats: { kind: 'file', path: beats } }).session;
    const t = Date.now();
    const r = await session.prepare({ onProgress: () => {} });
    console.log(id, r.skipped ? 'up to date' : `prepared in ${((Date.now() - t) / 1000).toFixed(0)} s`);
  }
  fs.writeFileSync(path.join(root, 'manifest.json'), JSON.stringify({ songs: ids.map((id) => ({ id, workspace: `songs/${id}/ws`, calibrated: '' })) }, null, 1));
} else {
  const g2p = dictionaryG2P('en');
  const variants = evidenceVariants(process.argv, (id) => path.join(root, 'songs', id, 'ws'));
  /** Per variant, per song: [first phone, solved start - label] of every labelled word, s. */
  const raw: Record<string, Array<Array<[string, number]>>> = Object.fromEntries(Object.keys(variants).map((k) => [k, []]));
  for (const id of ids) {
    const session = Session.open(path.join(root, 'songs', id, 'ws'));
    const evidence = await session.loadEvidence();
    const truth: Array<[number, number, number]> = JSON.parse(fs.readFileSync(path.join(root, 'songs', id, 'truth.json'), 'utf8'));
    for (const [name, change] of Object.entries(variants)) {
      const e = change(evidence, id);
      const { lines } = solveGuided({ evidence: e, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(e.boundary), design: NO_BEATS });
      raw[name]!.push(truth.map(([line, word, start]) => {
        const w = lines[line]!.words[word]!;
        const text = session.definition.lines[line]!.words[word]!.w;
        return [(oov.get(text)?.split(' ') ?? g2p.getPhones(text))?.[0] ?? '', w.syl![0]![0] - start];
      }));
    }
  }
  const median = (xs: number[]): number => xs.toSorted((a, b) => a - b)[xs.length >> 1]!;
  const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length;
  const byPhone = new Map<string, number[]>();
  raw.shipped!.forEach((words, i) => {
    if (i % 2 === 0) for (const [p, d] of words) byPhone.set(p, [...(byPhone.get(p) ?? []), d]);
  });
  const overall = median([...byPhone.values()].flat());
  const offset = new Map([...byPhone].map(([p, d]) => [p, d.length >= 20 ? median(d) : overall]));
  const errors = Object.fromEntries(Object.entries(raw).map(([name, songs]) => [name, songs.map((words) => words.map(([p, d]) => Math.min(1000, 1000 * Math.abs(d - (offset.get(p) ?? overall)))))]));
  const out = process.argv.indexOf('--json');
  if (out > 0) fs.writeFileSync(process.argv[out + 1]!, JSON.stringify({ ids, errors }));
  console.log('| variant | words | mean ms | held-out mean ms | mean of songs ms | within 50 ms % | within 300 ms % | mean of songs vs shipped (95%) | songs better / worse |');
  console.log('|---|---|---|---|---|---|---|---|---|');
  for (const [name, songs] of Object.entries(errors)) {
    const all = songs.flat();
    const diff = songs.map((w, i) => mean(w) - mean(errors.shipped![i]!));
    let seed = 1;
    const rand = (): number => (seed = (seed * 48271) % 2147483647) / 2147483647;
    const boot = Array.from({ length: 4000 }, () => mean(diff.map(() => diff[Math.floor(rand() * diff.length)]!))).toSorted((a, b) => a - b);
    const share = (ms: number): string => ((100 * all.filter((x) => x <= ms).length) / all.length).toFixed(1);
    console.log(`| ${name} | ${all.length} | ${mean(all).toFixed(1)} | ${mean(songs.filter((_, i) => i % 2 === 1).flat()).toFixed(1)} | ${mean(songs.map(mean)).toFixed(1)} | ${share(50)} | ${share(300)} | ` +
      `${mean(diff).toFixed(1)} (${boot[100]!.toFixed(1)} to ${boot[3899]!.toFixed(1)}) | ${diff.filter((d) => d < -0.5).length} / ${diff.filter((d) => d > 0.5).length} |`);
  }
}
