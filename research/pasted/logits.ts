// Stage 1 of step 5, the only model run: the shared encoder and the heads of both forced aligners over every MUSDB song, on the GPU, models loaded
// once. Saves the raw chunk outputs, so that solve.ts can align any shortened lyrics with the package's own code without the models.
// usage: bun logits.ts [<songs>]
import * as fs from 'node:fs';
import { loadAudioFile } from '../../packages/lyricsync/src/audio/audio.ts';
import { HubertAligner, HubertEncoder } from '../../packages/lyricsync/src/evidence/hubert.ts';
const CACHE = 'K:/REALAI/Lyric-Sync-exp/.cache', out = `${CACHE}/pasted/logits`;
fs.mkdirSync(out, { recursive: true });
const ids: string[] = JSON.parse(fs.readFileSync(`${CACHE}/musdb/songs.json`, 'utf8'));
const hubert = new HubertEncoder('gpu');
const aligners = { base: new HubertAligner('base', 'gpu', hubert), combined: new HubertAligner('combined', 'gpu', hubert) };
interface Chunk { pos: number; end: number; frame: Float32Array; edge: Float32Array }
let left = Number(process.argv[2] ?? 99);
for (const id of ids) {
  if (fs.existsSync(`${out}/${id}.json`) || left-- <= 0) continue;
  const t = performance.now();
  const audio = await loadAudioFile(`${CACHE}/musdb/songs/${id}/vocal.wav`, 44100);
  const index: Record<string, Array<{ pos: number; end: number; frame: number; edge: number }>> = {};
  for (const [name, a] of Object.entries(aligners)) {
    await a.init('en');
    const chunks: Chunk[] = await (a as unknown as { songChunks(x: Float32Array): Promise<Chunk[]> }).songChunks(audio);
    index[name] = chunks.map((c) => ({ pos: c.pos, end: c.end, frame: c.frame.length, edge: c.edge.length }));
    const all = new Float32Array(chunks.reduce((n, c) => n + c.frame.length + c.edge.length, 0));
    let at = 0;
    for (const c of chunks) { all.set(c.frame, at); at += c.frame.length; all.set(c.edge, at); at += c.edge.length; }
    fs.writeFileSync(`${out}/${id}.${name}.f32`, new Uint8Array(all.buffer));
  }
  fs.writeFileSync(`${out}/${id}.json`, JSON.stringify(index));
  console.log(`${id} ${((performance.now() - t) / 1000).toFixed(1)} s`);
}
