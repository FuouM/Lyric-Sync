// The model-made evidence (phones, edges, breaths, full-song alignments, boundary model) of the eight screening songs with the models now in
// packages/lyricsync/models: <workspace>.<name>/evidence, for swap_evidence.ts. Pitch tracks and beats are copied from the workspace, and the models
// are loaded once for all songs. Run this and swap_evidence.ts before preparing whole song sets with reprepare.ts.
// HELD=1: the other half of the MUSDB songs instead (22), for swap_evidence.ts with HELD=1; only once the screen is good.
// MANIFEST=<manifest.json>: the songs of a training manifest instead, for japanese_screen.ts with COPY=<copy name>.
// DEVICE=cpu: leave the GPU alone.
// usage: bun research/eval/quick_evidence.ts <copy name> [<musdb songs, default 6>]
import * as fs from 'node:fs';
import * as path from 'node:path';
import { extractBoundaryEvidence } from '../../packages/lyricsync/src/evidence/boundary.ts';
import { HubertAligner, HubertEncoder } from '../../packages/lyricsync/src/evidence/hubert.ts';
import { loadEvidence, saveEvidence } from '../../packages/lyricsync/src/evidence/index.ts';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';

const [name, count = '6'] = process.argv.slice(2);
if (!name) throw new Error('usage: quick_evidence.ts <copy name> [<musdb songs>]');
const ids: string[] = JSON.parse(fs.readFileSync('.cache/musdb/songs.json', 'utf8'));
const HELD = process.env.HELD === '1';
const workspaces = process.env.MANIFEST ? readTrainingManifest(process.env.MANIFEST).map((s) => s.workspace) : [...(HELD ? [] : ['.cache/anno/breaked', '.cache/anno/breaked_retro']), ...ids.filter((_, i) => i % 2 === (HELD ? 1 : 0)).slice(0, Number(count)).map((id) => path.join('.cache/musdb/songs', id, 'ws'))];
const device = process.env.DEVICE === 'cpu' ? 'cpu' : 'gpu';
const hubert = new HubertEncoder(device);
const base = new HubertAligner('base', device, hubert);
const combined = new HubertAligner('combined', device, hubert);
const t0 = performance.now();
for (const ws of workspaces) {
  const t = performance.now();
  const session = Session.open(ws);
  const definition = session.definition;
  const old = await loadEvidence(path.join(ws, 'evidence'), path.resolve(ws, session.manifest.vocal));
  const posteriors = await base.extractPosteriorgram(old.audio);
  posteriors.silenceId = old.posteriors.silenceId;
  const priors = await base.extractAcousticPriors(old.audio);
  const fullBase = await base.alignFullSong(old.audio, definition);
  const other = await combined.extractAcousticPriors(old.audio);
  const fullCombined = definition.language === 'en' ? await combined.alignFullSong(old.audio, definition) : null;
  const boundary = await extractBoundaryEvidence(old.audio, 44100, definition, hubert, device);
  const to = path.join(`${ws}.${name}`, 'evidence');
  fs.mkdirSync(to, { recursive: true });
  saveEvidence(to, { ...old, posteriors, edgeSets: [priors.edges, other.edges], breaths: priors.breaths, fullBase, fullCombined, boundary });
  console.log(`${ws} ${((performance.now() - t) / 1000).toFixed(1)} s for ${old.durationSec.toFixed(0)} s of song`);
}
console.log(`${workspaces.length} songs in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
