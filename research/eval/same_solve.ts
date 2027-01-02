// Two versions of the guided solver on the saved evidence of every song, free and with the saved pinned lines: whether their output is identical, and
// how long each takes. The other version is packages/lyricsync/src/engine/guided_old_tmp.ts (e.g. from `git show main:...`), deleted afterwards.
// usage: bun research/eval/same_solve.ts
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as now from '../../packages/lyricsync/src/engine/guided.ts';
import * as old from '../../packages/lyricsync/src/engine/guided_old_tmp.ts';
import { loadEvidence } from '../../packages/lyricsync/src/evidence/index.ts';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
import { emptyAnchors, setLineBounds } from '../../packages/lyricsync/src/workspace/anchors.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';

const ids: string[] = JSON.parse(fs.readFileSync('.cache/musdb/songs.json', 'utf8'));
const songs = [...['breaked', 'breaked_retro', 'suika_retro'].map((s) => `.cache/anno/${s}`), ...ids.map((id) => path.join('.cache/musdb/songs', id, 'ws')), ...readTrainingManifest('.cache/ritsu/ritsu.test.json').map((s) => s.workspace)];
const time = { old: 0, now: 0 };
let solves = 0;
let different = 0;
for (const ws of songs) {
  const session = Session.open(ws);
  const evidence = await loadEvidence(path.join(ws, 'evidence'), path.resolve(ws, session.manifest.vocal));
  const anchors = emptyAnchors();
  const sliced: Parameters<typeof now.solveGuided>[0]['sliced'] = {};
  for (const f of fs.existsSync(path.join(ws, 'sliced')) ? fs.readdirSync(path.join(ws, 'sliced')) : []) {
    const s = JSON.parse(fs.readFileSync(path.join(ws, 'sliced', f), 'utf8'));
    setLineBounds(anchors, session.definition, Number(path.basename(f, '.json')), s.start, s.end);
    sliced[Number(path.basename(f, '.json'))] = s.alignment;
  }
  // The boundary scores are cached per evidence object: each version gets its own copy, so both pay for them.
  const run = (module: typeof now | typeof old, which: 'old' | 'now'): string => {
    const e = { ...evidence, boundary: { ...evidence.boundary } };
    const t = performance.now();
    const out = [
      module.solveGuided({ evidence: e, anchors: emptyAnchors(), sliced: {}, guide: module.boundaryGuide(e.boundary) }),
      module.solveGuided({ evidence: e, anchors, sliced, guide: module.boundaryGuide(e.boundary) }),
    ];
    time[which] += performance.now() - t;
    return JSON.stringify(out);
  };
  solves += 2;
  if (run(old, 'old') !== run(now, 'now')) {
    different++;
    console.log('different:', ws);
  }
}
console.log(`${songs.length} songs, ${solves} solves, ${different} songs different; old ${(time.old / solves / 1000).toFixed(2)} s per solve, now ${(time.now / solves / 1000).toFixed(2)} s`);
