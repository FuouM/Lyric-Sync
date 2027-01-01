// Where the free solve's error sits, from saved evidence (no model runs): the share that comes from badly placed lines, and for the worst lines what
// each stage said: the two full-song alignments and the final solve. MUSDB tuning songs. Word errors are capped at 1 s.
// usage: bun research/eval/misplaced_lines.ts [<worst lines to list>]
import * as fs from 'node:fs';
import * as path from 'node:path';
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { loadEvidence } from '../../packages/lyricsync/src/evidence/index.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import type { ConsensusLine } from '../../packages/lyricsync/src/types.ts';
import { emptyAnchors } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';
import oovPhones from './musdb_oov.json' with { type: 'json' };

const root = '.cache/musdb';
const ids: string[] = JSON.parse(fs.readFileSync(path.join(root, 'songs.json'), 'utf8'));
const offsets: Record<string, number> = JSON.parse(fs.readFileSync(path.join(root, 'phone_offsets.json'), 'utf8'));
const oov = new Map(Object.entries(oovPhones));
const g2p = dictionaryG2P('en');
const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length;
interface Line { id: string; l: number; text: string; n: number; at: number; final: number; base: number; combined: number; shift: number; oracle: number }
const rows: Line[] = [];
for (const id of ids.filter((_, i) => i % 2 === 0)) {
  const ws = path.join(root, 'songs', id, 'ws');
  const session = Session.open(ws);
  const evidence = await loadEvidence(path.join(ws, 'evidence'), path.resolve(ws, session.manifest.vocal));
  const truth: Array<[number, number, number]> = JSON.parse(fs.readFileSync(path.join(root, 'songs', id, 'truth.json'), 'utf8'));
  const { lines } = solveGuided({ evidence, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(evidence.boundary), design: { beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 } });
  const byLine = Map.groupBy(truth, ([l]) => l);
  for (const [l, words] of byLine) {
    const want = words.map(([, w, t]) => {
      const text = session.definition.lines[l]!.words[w]!.w;
      const phone = (oov.get(text)?.split(' ') ?? g2p.getPhones(text))?.[0] ?? '';
      return [w, t + (offsets[phone] ?? offsets['*']!)] as const;
    });
    const error = (set: ConsensusLine[] | null): number => (set ? mean(want.map(([w, t]) => Math.min(1000, 1000 * Math.abs((set[l]!.words[w]!.syl?.[0]?.[0] ?? set[l]!.words[w]!.start) - t)))) : NaN);
    const e = [error(lines), error(evidence.fullBase), error(evidence.fullCombined)] as const;
    const signed = want.map(([w, t]) => lines[l]!.words[w]!.syl![0]![0] - t).sort((a, b) => a - b);
    rows.push({ id, l, text: session.definition.lines[l]!.text, n: want.length, at: want[0]![1], final: e[0], base: e[1], combined: e[2], shift: signed[signed.length >> 1]!, oracle: Math.min(...e) });
  }
}
const total = rows.reduce((s, r) => s + r.n * r.final, 0);
const n = rows.reduce((s, r) => s + r.n, 0);
console.log(`${rows.length} lines, ${n} words, mean ${(total / n).toFixed(1)} ms`);
for (const [lo, hi] of [[0, 50], [50, 100], [100, 300], [300, 1001]] as const) {
  const r = rows.filter((x) => x.final >= lo && x.final < hi);
  console.log(`lines off by ${lo}-${hi} ms: ${r.length} lines, ${((100 * r.reduce((s, x) => s + x.n * x.final, 0)) / total).toFixed(0)}% of all error`);
}
console.log(`if each line took the best of final / base / combined: ${(rows.reduce((s, r) => s + r.n * r.oracle, 0) / n).toFixed(1)} ms`);
console.log('| song | line | words | at s | final | base | combined | median shift s | text |\n|---|---|---|---|---|---|---|---|---|');
for (const r of rows.sort((a, b) => b.n * b.final - a.n * a.final).slice(0, Number(process.argv[2] ?? 25))) {
  console.log(`| ${r.id.slice(0, 20)} | ${r.l} | ${r.n} | ${r.at.toFixed(1)} | ${r.final.toFixed(0)} | ${r.base.toFixed(0)} | ${r.combined.toFixed(0)} | ${r.shift.toFixed(2)} | ${r.text.slice(0, 50)} |`);
}
