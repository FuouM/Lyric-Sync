// Prepares a second copy of every workspace of a training manifest with this checkout's code and models: <workspace>.<name>, and a manifest
// <manifest>.<name>.json that lists them. For comparing models that change the evidence; the tuner and the benchmarks read them with WS=<name>.
// usage: bun research/eval/reprepare.ts <training manifest> <name>
import * as fs from 'node:fs';
import * as path from 'node:path';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';

const [manifest, name] = process.argv.slice(2);
if (!manifest || !name) throw new Error('usage: reprepare.ts <manifest> <name>');
const listed: { songs: Array<{ id: string; workspace: string }> } = JSON.parse(fs.readFileSync(manifest, 'utf8'));
const t0 = performance.now();
for (const s of readTrainingManifest(manifest)) {
  const to = `${s.workspace}.${name}`;
  fs.mkdirSync(to, { recursive: true });
  for (const f of ['lyrics.def.json', 'anchors.json']) fs.copyFileSync(path.join(s.workspace, f), path.join(to, f));
  const config = JSON.parse(fs.readFileSync(path.join(s.workspace, 'lyricsync.json'), 'utf8'));
  if (!fs.existsSync(path.join(to, 'lyricsync.json'))) fs.writeFileSync(path.join(to, 'lyricsync.json'), JSON.stringify({ ...config, evidenceKey: null }, null, 2));
  await Session.open(to).prepare({ onProgress: () => {} });
}
const songs = listed.songs.map((s) => ({ ...s, workspace: `${s.workspace}.${name}` }));
fs.writeFileSync(manifest.replace(/\.json$/, `.${name}.json`), JSON.stringify({ ...listed, songs }, null, 1));
console.log(`${songs.length} songs in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
