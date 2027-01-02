// Step 5: does a start window per line improve the timing when a section is missing from the pasted lyrics? As `prepare` and `solve` do it: both forced
// aligners over the song with the shortened lyrics and the windows (HubertAligner.alignFullSong on the outputs saved by logits.ts), the boundary
// model's queries for the shortened lyrics, then solveGuided with the same windows. Pitch, phones, edges, breaths and boundary frames are the saved
// evidence of ws.whisper3 (they do not depend on the lyrics). No beat snap, nothing pinned.
// usage: bun solve.ts <shard> <shards> [<songs>]   (writes solve.<shard>.json; solve_report.ts sums them up)
import * as fs from 'node:fs';
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { HubertAligner } from '../../packages/lyricsync/src/evidence/hubert.ts';
import { computeQueries, loadEvidence, readBoundaryConfig } from '../../packages/lyricsync/src/evidence/index.ts';
import type { LyricLine, LyricsDefinition, SongEvidence, StartWindow } from '../../packages/lyricsync/src/types.ts';
import { emptyAnchors } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { makeCases } from './cases.ts';
import { CACHE, HERE, loadSongs } from './lib.ts';
import { matchPasted } from './matcher.ts';

const [shard = '0', shards = '1', count = '99'] = process.argv.slice(2);
const json = (f: string) => JSON.parse(fs.readFileSync(f, 'utf8'));
type Windows = Array<StartWindow | undefined>;
const songs = await loadSongs('en');
const cases = makeCases(songs);
const defOf = new Map(songs.map((s) => [s.id, json(`${CACHE}/musdb/songs/${s.id}/ws/lyrics.def.json`).lines as LyricLine[]]));
const sourceOf = new Map(songs.flatMap((s) => s.lines.map((l, i) => [l.units, defOf.get(s.id)![i]!] as const)));
const aligners = { base: new HubertAligner('base', 'cpu'), combined: new HubertAligner('combined', 'cpu') };
const out: unknown[] = [];
let left = Number(count);
for (const [k, song] of songs.entries()) {
  if (k % Number(shards) !== Number(shard) || left-- <= 0) continue;
  const t0 = performance.now();
  const dir = `${CACHE}/musdb/songs/${song.id}`;
  const ev = await loadEvidence(`${dir}/ws.whisper3/evidence`, `${dir}/vocal.wav`);
  const index = json(`${HERE}/logits/${song.id}.json`);
  for (const [name, a] of Object.entries(aligners)) {
    const bytes = fs.readFileSync(`${HERE}/logits/${song.id}.${name}.f32`);
    const all = new Float32Array(new Uint8Array(bytes).buffer);
    let at = 0;
    const take = (n: number) => all.subarray(at, (at += n));
    const chunks = index[name].map((c: { pos: number; end: number; frame: number; edge: number }) => ({ pos: c.pos, end: c.end, frame: take(c.frame), edge: take(c.edge), cvnt: null }));
    (a as unknown as { song: unknown }).song = { audio: ev.audio, chunks };
  }
  for (const c of cases.filter((x) => x.song === song && (x.kind === 'complete' || x.removed.length > 0))) {
    const lines = c.lines.map((l, index): LyricLine => { const { startsIn: _, ...line } = sourceOf.get(l.units)!; return { ...line, index }; });
    const queries = await computeQueries(readBoundaryConfig(), { language: 'en', lines });
    const solve = async (windows: Windows) => {
      const definition: LyricsDefinition = { language: 'en', lines: lines.map((l, i) => (windows[i] ? { ...l, startsIn: windows[i] } : l)) };
      const fullBase = await aligners.base.alignFullSong(ev.audio, definition), fullCombined = await aligners.combined.alignFullSong(ev.audio, definition);
      const evidence: SongEvidence = { ...ev, boundary: { ...ev.boundary, queries }, fullBase, fullCombined };
      const solved = solveGuided({ evidence, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(evidence.boundary), design: { beatSnapSec: 0, beatVote: 0, eighthVote: 0, phaseWeight: 0 }, startWindows: windows.some(Boolean) ? windows : undefined });
      return { base: fullBase.map((l) => l.start), final: solved.lines.map((l) => l.start) };
    };
    const m = matchPasted(song.heard, c.lines.map((l) => l.units), {}, song.singing);
    const windows: Windows = m.lines.map((l) => l.window ?? undefined);
    const truth = c.lines.map((l) => l.start);
    const r: Record<string, { base: number[]; final: number[] }> = { none: await solve(lines.map(() => undefined)), windows: await solve(windows) };
    if (c.kind === 'complete') r.saved = { base: ev.fullBase.map((l) => l.start), final: r.none!.final };
    else {
      r.oracle = await solve(truth.map((t) => (t === null ? undefined : [Math.max(0, t - 3), t + 3])));
      // As times on section headers would do it: one line in four, a whole second, 5 s either side (src/lyrics/parse.ts SECTION_TIME_TOLERANCE).
      r.marks = await solve(m.lines.map((l, i) => { const g = i - (i % 4); const first = m.lines.findIndex((x, j) => j >= g && j < g + 4 && x.window !== null); const at = Math.round(l.start ?? 0); return first === i ? [Math.max(0, at - 5), at + 5] : undefined; }));
    }
    out.push({ song: song.id, group: song.group, kind: c.kind, at: c.at, truth, windows: windows.map((w) => w ?? null), ...r });
  }
  fs.writeFileSync(`${HERE}/solve.${shard}.json`, JSON.stringify(out));
  console.log(`${song.id} ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}
