// Free solve of the Ritsu songs under solver constants, from saved evidence (no model runs): syllable starts and line ends apart, in ms, each error
// capped at 1 s, and the uncapped mean of the starts. Line ends at a rest and ends that tile into the next line are counted together.
// Syllables that the truth marks as not calibrated are left out.
// COPY=<copy name>,...: a copy's name as a setting solves with the phones, edges, alignment and boundary model of that copy (quick_evidence.ts with MANIFEST).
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
const COPIES = process.env.COPY?.split(',') ?? [];
const songs: Array<{ id: string; signed: number[][]; starts: number[][]; ends: number[][] }> = [];
for (const [i, s] of readTrainingManifest(manifest).entries()) {
  if (half !== undefined && i % 2 !== (half === 'odd' ? 1 : 0)) continue;
  const session = Session.open(s.workspace);
  const evidence = await loadEvidence(path.join(s.workspace, 'evidence'), path.resolve(s.workspace, session.manifest.vocal));
  const copies = new Map<string, typeof evidence>();
  for (const c of COPIES) copies.set(c, await loadEvidence(path.join(`${s.workspace}.${c}`, 'evidence'), path.resolve(s.workspace, session.manifest.vocal)));
  const truth: { lines: ConsensusLine[] } = JSON.parse(fs.readFileSync(s.calibrated, 'utf8'));
  const song = { id: s.id, signed: [] as number[][], starts: [] as number[][], ends: [] as number[][] };
  for (const v of variants) {
    const used = copies.get(v) ?? evidence;
    const constants = v === 'current' || copies.has(v) ? {} : Object.fromEntries(v.split(',').map((kv) => [kv.split('=')[0]!, Number(kv.split('=')[1])]));
    for (const k of Object.keys(constants)) if (!(k in GLOBAL_ALIGN) && !(k in GUIDED_DESIGN)) throw new Error(`unknown constant ${k}`);
    const { lines } = solveGuided({ evidence: used, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(used.boundary), design: { ...constants, beatSnapSec: 0 }, align: constants });
    if (lines.length !== truth.lines.length) throw new Error(`${s.id}: ${lines.length} lines for ${truth.lines.length}`);
    const signed = lines.flatMap((l, li) => l.words.flatMap((w, wi) => w.syl!.flatMap((x, k) => {
      const t = truth.lines[li]!.words[wi]!;
      return t.sylCalibrated?.[k] === false ? [] : [1000 * (x[0] - t.syl![k]![0])];
    })));
    song.signed.push(signed);
    song.starts.push(signed.map(Math.abs));
    song.ends.push(lines.map((l, li) => 1000 * Math.abs(l.words.at(-1)!.syl!.at(-1)![1] - truth.lines[li]!.words.at(-1)!.syl!.at(-1)![1])));
  }
  songs.push(song);
}
console.log(`${songs.length} songs, ${songs.reduce((n, s) => n + s.starts[0]!.length, 0)} syllables`);
console.log('| setting | starts ms | uncapped | line ends ms | starts change (95%) | songs better / worse | median shift ms | starts ms without it | over 50 ms | over 300 ms |\n|---|---|---|---|---|---|---|---|---|---|');
variants.forEach((v, k) => {
  const starts = songs.flatMap((s) => s.starts[k]!);
  const ends = songs.flatMap((s) => s.ends[k]!);
  const signed = songs.flatMap((s) => s.signed[k]!);
  const shift = signed.toSorted((a, b) => a - b)[signed.length >> 1]!;
  const centred = signed.map((x) => cap(Math.abs(x - shift)));
  const over = (ms: number): string => `${((100 * centred.filter((x) => x > ms).length) / centred.length).toFixed(1)}%`;
  const d = songs.map((s) => ({ sum: sum(s.starts[k]!.map(cap)) - sum(s.starts[0]!.map(cap)), n: s.starts[0]!.length }));
  const ratio = (r: typeof d): number => sum(r.map((x) => x.sum)) / sum(r.map((x) => x.n));
  let seed = 1;
  const rand = (): number => (seed = (seed * 48271) % 2147483647) / 2147483647;
  const boot = Array.from({ length: 4000 }, () => ratio(d.map(() => d[Math.floor(rand() * d.length)]!))).sort((x, y) => x - y);
  console.log(`| ${v} | ${(sum(starts.map(cap)) / starts.length).toFixed(2)} | ${(sum(starts) / starts.length).toFixed(1)} | ${(sum(ends.map(cap)) / ends.length).toFixed(1)} | ${ratio(d).toFixed(2)} (${boot[100]!.toFixed(2)} to ${boot[3899]!.toFixed(2)}) | ${d.filter((x) => x.sum / x.n < -0.1).length} / ${d.filter((x) => x.sum / x.n > 0.1).length} | ${shift.toFixed(1)} | ${(sum(centred) / centred.length).toFixed(1)} | ${over(50)} | ${over(300)} |`);
});
