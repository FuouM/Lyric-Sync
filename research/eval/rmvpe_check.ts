// The pitch model now in packages/lyricsync/models/rmvpe against the pitch saved in each workspace: frames that change between voiced and unvoiced,
// the pitch difference in cents, notes gained and lost (start moved over 20 ms), and the free solve of the song with the old and the new pitch.
// usage: bun research/eval/rmvpe_check.ts [<musdb songs, default 6>] [cpu]
import * as fs from 'node:fs';
import * as path from 'node:path';
import { boundaryGuide, solveGuided } from '../../packages/lyricsync/src/engine/guided.ts';
import { loadEvidence } from '../../packages/lyricsync/src/evidence/index.ts';
import { runRmvpe } from '../../packages/lyricsync/src/evidence/pitch.ts';
import { emptyAnchors } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';

const ids: string[] = JSON.parse(fs.readFileSync('.cache/musdb/songs.json', 'utf8'));
const device = process.argv[3] === 'cpu' ? 'cpu' : 'gpu';
const songs = ['.cache/anno/breaked', '.cache/anno/breaked_retro', '.cache/anno/suika_retro', ...ids.slice(0, Number(process.argv[2] ?? 6)).map((id) => path.join('.cache/musdb/songs', id, 'ws'))];
console.log('| song | s | voicing changed | median cents | P99 cents | notes | lost | gained | syllables moved > 5 ms | > 20 ms |\n|---|---|---|---|---|---|---|---|---|---|');
for (const ws of songs) {
  const session = Session.open(ws);
  const evidence = await loadEvidence(path.join(ws, 'evidence'), path.resolve(ws, session.manifest.vocal));
  const t = performance.now();
  const now = await runRmvpe(evidence.audio, 44100, device);
  const sec = (performance.now() - t) / 1000;
  const n = Math.min(now.f0Hz.length, evidence.f0Hz.length);
  let changed = 0;
  const cents: number[] = [];
  for (let i = 0; i < n; i++) {
    const [a, b] = [evidence.f0Hz[i]!, now.f0Hz[i]!];
    if (a > 0 !== b > 0) changed++;
    else if (a > 0) cents.push(Math.abs(1200 * Math.log2(b / a)));
  }
  cents.sort((x, y) => x - y);
  const near = (list: Array<{ start: number }>, at: number): boolean => list.some((x) => Math.abs(x.start - at) <= 0.02);
  const lost = evidence.rmvpeNotes.filter((x) => !near(now.rmvpeNotes, x.start)).length;
  const gained = now.rmvpeNotes.filter((x) => !near(evidence.rmvpeNotes, x.start)).length;
  const solve = (e: typeof evidence): number[] => solveGuided({ evidence: e, anchors: emptyAnchors(), sliced: {}, guide: boundaryGuide(e.boundary) }).lines.flatMap((l) => l.words.flatMap((w) => w.syl!.map((s) => s[0])));
  const [a, b] = [solve(evidence), solve({ ...evidence, ...now })];
  const moved = (ms: number): string => `${a.filter((x, i) => Math.abs(x - b[i]!) * 1000 > ms).length} of ${a.length}`;
  console.log(`| ${ws.split(/[\\/]/).at(ws.includes('anno') ? -1 : -2)!.slice(0, 24)} | ${sec.toFixed(1)} | ${((100 * changed) / n).toFixed(2)}% | ${cents[cents.length >> 1]!.toFixed(2)} | ${cents[Math.floor(cents.length * 0.99)]!.toFixed(1)} | ${evidence.rmvpeNotes.length} | ${lost} | ${gained} | ${moved(5)} | ${moved(20)} |`);
}
