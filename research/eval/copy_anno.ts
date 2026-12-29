// Copies the annotated workspaces of a training manifest to <out>/<id> (audio stays where it is), prepares the copies with the current models
// and writes <out>/manifest.json, so experiments never touch the originals.
// usage: bun research/eval/copy_anno.ts <training manifest> <out>
import * as fs from 'node:fs';
import * as path from 'node:path';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';
import { Session } from '../../packages/lyricsync/src/workspace/session.ts';

const [manifest, outArg] = process.argv.slice(2);
if (!manifest || !outArg) throw new Error('usage: copy_anno.ts <training manifest> <out>');
const out = path.resolve(outArg);
const songs = readTrainingManifest(manifest);
for (const s of songs) {
  const dir = path.join(out, s.id);
  if (!fs.existsSync(dir)) {
    fs.cpSync(s.workspace, dir, { recursive: true });
    const file = path.join(dir, 'lyricsync.json');
    const m = JSON.parse(fs.readFileSync(file, 'utf8'));
    const moved = (p: string): string => path.relative(dir, path.resolve(s.workspace, p)).replaceAll('\\', '/');
    m.vocal = moved(m.vocal);
    m.beats.path = moved(m.beats.path);
    fs.writeFileSync(file, JSON.stringify(m, null, 2));
  }
  const r = await Session.open(dir).prepare({ onProgress: () => {} });
  console.log(s.id, r.skipped ? 'up to date' : 'prepared');
}
fs.writeFileSync(path.join(out, 'manifest.json'), JSON.stringify({ songs: songs.map((s) => ({ ...s, workspace: path.join(out, s.id) })) }, null, 1));
