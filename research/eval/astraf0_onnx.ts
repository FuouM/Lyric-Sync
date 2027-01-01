// As astraf0_dump.py, with AstraF0's ONNX file and Kobushi's pre- and post-processing instead of the Python package: pitch and confidence
// (10 ms frames) of every song of a training manifest, float32 [hz..., confidence...], for alt_pitch.ts.
// usage: bun research/eval/astraf0_onnx.ts <training manifest> <out dir> <Kobushi checkout> <astraf0.onnx>
import * as fs from 'node:fs';
import * as path from 'node:path';
import * as ort from '../../packages/lyricsync/node_modules/onnxruntime-node/dist/index.js';
import { loadAudioFile } from '../../packages/lyricsync/src/audio/audio.ts';
import { readTrainingManifest } from '../../packages/lyricsync/src/train/songs.ts';

const [manifest, out, kobushi, model] = process.argv.slice(2);
if (!manifest || !out || !kobushi || !model) throw new Error('usage: astraf0_onnx.ts <manifest> <out dir> <Kobushi checkout> <astraf0.onnx>');
const { astraF0 } = await import(path.resolve(kobushi, 'src/astraf0.ts'));
const { ortRunner } = await import(path.resolve(kobushi, 'src/neural.ts'));
const session = await ort.InferenceSession.create(model, { executionProviders: ['cpu'] });
fs.mkdirSync(out, { recursive: true });
let seconds = 0;
let spent = 0;
for (const s of readTrainingManifest(manifest)) {
  const vocal: unknown = JSON.parse(fs.readFileSync(path.join(s.workspace, 'lyricsync.json'), 'utf8')).vocal;
  const audio = await loadAudioFile(path.resolve(s.workspace, String(vocal)), 16000);
  const t = performance.now();
  const { f0, confidence } = await astraF0(audio, 16000, ortRunner(ort, session));
  spent += (performance.now() - t) / 1000;
  seconds += audio.length / 16000;
  const both = new Float32Array(f0.length * 2);
  both.set(f0);
  both.set(confidence, f0.length);
  fs.writeFileSync(path.join(out, `${s.id}.f32`), both);
}
console.log(`${seconds.toFixed(0)} s of audio in ${spent.toFixed(1)} s on the CPU`);
