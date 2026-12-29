// Turns the pitch dumps of astraf0_dump.py into what runRmvpe gives the solver (contour + notes, same post-processing), for ablate_models.ts --alt.
// usage: bun research/eval/alt_pitch.ts <training manifest> <dump dir> <out dir> <voicing threshold>
import * as fs from 'node:fs';
import * as path from 'node:path';
import { loadAudioFile } from '../../packages/lyricsync/src/audio/audio.ts';
import { segmentNotes } from '../../packages/lyricsync/src/evidence/pitch.ts';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';

const [manifest, dumps, out, thresholdArg] = process.argv.slice(2);
if (!manifest || !dumps || !out || !thresholdArg) throw new Error('usage: alt_pitch.ts <manifest> <dump dir> <out dir> <threshold>');
const threshold = Number(thresholdArg);
const MIN_GAP = 2;
fs.mkdirSync(out, { recursive: true });
for (const s of readTrainingManifest(manifest)) {
  const raw = new Float32Array(new Uint8Array(fs.readFileSync(path.join(dumps, `${s.id}.f32`))).buffer);
  const n = raw.length / 2;
  const confidence = raw.slice(n);
  const pitchHz = Float64Array.from({ length: n }, (_, i) => (confidence[i]! > threshold && raw[i]! >= 50 && raw[i]! <= 1000 ? raw[i]! : 0));
  // As runRmvpe: voiced blips of up to two frames are dropped.
  for (let i = 0; i < n - MIN_GAP - 1; i++) if (pitchHz[i] === 0 && pitchHz[i + MIN_GAP + 1] === 0) pitchHz.fill(0, i + 1, i + 1 + MIN_GAP);
  const vocal: unknown = JSON.parse(fs.readFileSync(path.join(s.workspace, 'lyricsync.json'), 'utf8')).vocal;
  const signal = await loadAudioFile(path.resolve(s.workspace, String(vocal)), 16000);
  const loudnessDb = Float32Array.from({ length: n }, (_, i) => {
    const frame = signal.subarray(i * 160, i * 160 + 1024);
    let power = 0;
    for (const v of frame) power += v * v;
    return 20 * Math.log10(Math.max(Math.sqrt(power / Math.max(1, frame.length)), 1e-7));
  });
  const notes = segmentNotes({ timestamps: Float64Array.from({ length: n }, (_, i) => i / 100), pitchHz, confidence, loudnessDb }, { pitchHoldMs: 80 });
  fs.writeFileSync(path.join(out, `${s.id}.json`), JSON.stringify({ f0Hz: Array.from(pitchHz), notes }));
  console.log(s.id, notes.length, 'notes');
}
