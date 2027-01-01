// musdb_pinned.ts from saved data alone: the pins and sliced alignments that run left in each workspace, solved again with this checkout's solver.
// No model runs. Mean error in ms of the inner word starts of the pinned lines, each capped at 1 s, for the current workspaces and a copy.
// usage: bun research/eval/pinned_saved.ts <copy name>
import * as fs from 'node:fs';
import * as path from 'node:path';
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { loadEvidence } from '../../packages/lyricsync/src/evidence/index.ts';
import { dictionaryG2P } from '../../packages/lyricsync/src/lyrics/dictionary.ts';
import type { SlicedAlignment } from '../../packages/lyricsync/src/types.ts';
import { emptyAnchors, setLineBounds } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';
import oovPhones from './musdb_oov.json' with { type: 'json' };

const name = process.argv[2];
if (!name) throw new Error('usage: pinned_saved.ts <copy name>');
const root = '.cache/musdb';
const ids: string[] = JSON.parse(fs.readFileSync(path.join(root, 'songs.json'), 'utf8'));
const offsets: Record<string, number> = JSON.parse(fs.readFileSync(path.join(root, 'phone_offsets.json'), 'utf8'));
const oov = new Map(Object.entries(oovPhones));
const g2p = dictionaryG2P('en');
const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length;

const score = async (id: string, ws: string): Promise<number[]> => {
  const session = Session.open(ws);
  const evidence = await loadEvidence(path.join(ws, 'evidence'), path.resolve(ws, session.manifest.vocal));
  const truth: Array<[number, number, number]> = JSON.parse(fs.readFileSync(path.join(root, 'songs', id, 'truth.json'), 'utf8'));
  const anchors = emptyAnchors();
  const sliced: Record<number, SlicedAlignment> = {};
  for (const f of fs.existsSync(path.join(ws, 'sliced')) ? fs.readdirSync(path.join(ws, 'sliced')) : []) {
    const s: { start: number; end: number; alignment: SlicedAlignment } = JSON.parse(fs.readFileSync(path.join(ws, 'sliced', f), 'utf8'));
    const l = Number(path.basename(f, '.json'));
    setLineBounds(anchors, session.definition, l, s.start, s.end);
    sliced[l] = s.alignment;
  }
  const { lines } = solveGuided({ evidence, anchors, sliced, guide: boundaryGuide(evidence.boundary), design: { beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 } });
  return truth.filter(([l, w]) => w > 0 && sliced[l] !== undefined).map(([l, w, t]) => {
    const text = session.definition.lines[l]!.words[w]!.w;
    const phone = (oov.get(text)?.split(' ') ?? g2p.getPhones(text))?.[0] ?? '';
    return Math.min(1000, 1000 * Math.abs(lines[l]!.words[w]!.syl![0]![0] - (t + (offsets[phone] ?? offsets['*']!))));
  });
};

const rows: Array<{ id: string; held: boolean; now: number[]; copy: number[] }> = [];
for (const [i, id] of ids.entries()) {
  const ws = path.join(root, 'songs', id, 'ws');
  rows.push({ id, held: i % 2 === 1, now: await score(id, ws), copy: await score(id, `${ws}.${name}`) });
}
console.log('| songs | words now / copy | current ms | copy ms | words without a time |\n|---|---|---|---|---|');
const line = (label: string, r: typeof rows): void => {
  const [a, b] = [r.flatMap((x) => x.now), r.flatMap((x) => x.copy)];
  console.log(`| ${label} | ${a.length} / ${b.length} | ${mean(a).toFixed(1)} | ${mean(b).toFixed(1)} | ${[...a, ...b].filter((x) => !Number.isFinite(x)).length} |`);
};
line('all', rows);
line('tuning half', rows.filter((r) => !r.held));
line('held-out half', rows.filter((r) => r.held));
line('M_E_R_C_Music_Knockout', rows.filter((r) => r.id === 'M_E_R_C_Music_Knockout'));
