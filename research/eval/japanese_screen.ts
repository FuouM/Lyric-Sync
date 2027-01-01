// Free solve of the Ritsu songs under solver constants, from saved evidence (no model runs): syllable starts and line ends apart, in ms, each error
// capped at 1 s, and the uncapped mean of the starts. Line ends at a rest and ends that tile into the next line are counted together.
// COPY=<copy name>: the setting "new" solves with the phones, edges, alignment and boundary model of that copy (quick_evidence.ts with MANIFEST).
// usage: bun research/eval/japanese_screen.ts <manifest.json>[#even|#odd] <constant>=<value>,... ...
import * as fs from 'node:fs';
import * as path from 'node:path';
import { GLOBAL_ALIGN } from '../../packages/lyricsync/src/engine/global_align.ts';
import { boundaryGuide, GUIDED_DESIGN, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { loadEvidence } from '../../packages/lyricsync/src/evidence/index.ts';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
import type { ConsensusLine } from '../../packages/lyricsync/src/types.ts';
import { emptyAnchors } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';

const [spec, ...settings] = process.argv.slice(2);
if (!spec || settings.length === 0) throw new Error('usage: japanese_screen.ts <manifest.json>[#even|#odd] <constant>=<value>,... ...');
const [manifest, half] = spec.split('#') as [string, string | undefined];
const sum = (xs: number[]): number => xs.reduce((a, b) => a + b, 0);
const cap = (x: number): number => Math.min(1000, x);
const variants = ['current', ...settings];
const songs: Array<{ id: string; starts: number[][]; ends: number[][] }> = [];
for (const [i, s] of readTrainingManifest(manifest).entries()) {
  if (half !== undefined && i % 2 !== (half === 'odd' ? 1 : 0)) continue;
  const session = Session.open(s.workspace);
  const evidence = await loadEvidence(path.join(s.workspace, 'evidence'), path.resolve(s.workspace, session.manifest.vocal));
  const copy = process.env.COPY ? await loadEvidence(path.join(`${s.workspace}.${process.env.COPY}`, 'evidence'), path.resolve(s.workspace, session.manifest.vocal)) : evidence;
  const truth: { lines: ConsensusLine[] } = JSON.parse(fs.readFileSync(s.calibrated, 'utf8'));
  const song = { id: s.id, starts: [] as number[][], ends: [] as number[][] };
  for (const v of variants) {
    const used = v === 'new' ? copy : evidence;
    const constants = v === 'current' || v === 'new' ? {} : Object.fromEntries(v.split(',').map((kv) => [kv.split('=')[0]!, Number(kv.split('=')[1])]));
    for (const k of Object.keys(constants)) if (!(k in GLOBAL_ALIGN) && !(k in GUIDED_DESIGN)) throw new Error(`unknown constant ${k}`);
    const { lines } = solveGuided({ evidence: used, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(used.boundary), design: { ...constants, beatSnapSec: 0 }, align: constants });
    if (lines.length !== truth.lines.length) throw new Error(`${s.id}: ${lines.length} lines for ${truth.lines.length}`);
    song.starts.push(lines.flatMap((l, li) => l.words.flatMap((w, wi) => w.syl!.map((x, k) => 1000 * Math.abs(x[0] - truth.lines[li]!.words[wi]!.syl![k]![0])))));
    song.ends.push(lines.map((l, li) => 1000 * Math.abs(l.words.at(-1)!.syl!.at(-1)![1] - truth.lines[li]!.words.at(-1)!.syl!.at(-1)![1])));
  }
  songs.push(song);
}
console.log(`${songs.length} songs, ${songs.reduce((n, s) => n + s.starts[0]!.length, 0)} syllables`);
console.log('| setting | starts ms | uncapped | line ends ms | starts change (95%) | songs better / worse |\n|---|---|---|---|---|---|');
variants.forEach((v, k) => {
  const starts = songs.flatMap((s) => s.starts[k]!);
  const ends = songs.flatMap((s) => s.ends[k]!);
  const d = songs.map((s) => ({ sum: sum(s.starts[k]!.map(cap)) - sum(s.starts[0]!.map(cap)), n: s.starts[0]!.length }));
  const ratio = (r: typeof d): number => sum(r.map((x) => x.sum)) / sum(r.map((x) => x.n));
  let seed = 1;
  const rand = (): number => (seed = (seed * 48271) % 2147483647) / 2147483647;
  const boot = Array.from({ length: 4000 }, () => ratio(d.map(() => d[Math.floor(rand() * d.length)]!))).sort((x, y) => x - y);
  console.log(`| ${v} | ${(sum(starts.map(cap)) / starts.length).toFixed(2)} | ${(sum(starts) / starts.length).toFixed(1)} | ${(sum(ends.map(cap)) / ends.length).toFixed(1)} | ${ratio(d).toFixed(2)} (${boot[100]!.toFixed(2)} to ${boot[3899]!.toFixed(2)}) | ${d.filter((x) => x.sum / x.n < -0.1).length} / ${d.filter((x) => x.sum / x.n > 0.1).length} |`);
});
