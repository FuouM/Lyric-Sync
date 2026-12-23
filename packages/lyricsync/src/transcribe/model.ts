// src/transcribe/model.ts
// The two ONNX files of a note model: score.onnx (audio window -> interval scores and features) and attributes.onnx (the features of the
// two end frames of each note -> what the model says about the note). scripts/transcribe/ exports them.
import * as ort from 'onnxruntime-node';
import { executionProviders, type InferenceDevice } from 'beatsync';
import { modelFile } from '../paths.ts';
import { decodeIntervals, endFeatures, type Interval } from './semi-crf.ts';

export interface WindowNotes {
  /** The intervals of each track. */
  intervals: Interval[][];
  /** The outputs of attributes.onnx, one row per interval in track order. */
  attributes: Record<string, Float32Array>;
}

export interface NoteModel {
  /** Runs one window of stereo audio (both sides one after the other). `length`: frames that hold audio, when the window is padded. */
  run(window: Float32Array, starts: ArrayLike<number>, length?: number): Promise<WindowNotes>;
  release(): Promise<void>;
}

const floats = (t: ort.Tensor | undefined, what: string): Float32Array => {
  if (!t || !(t.data instanceof Float32Array)) throw new Error(`Note model output missing: ${what}.`);
  return t.data;
};

export async function openNoteModel(dir: string, device: InferenceDevice): Promise<NoteModel> {
  const scorer = await ort.InferenceSession.create(modelFile(dir, 'score.onnx'), { executionProviders: executionProviders(device), graphOptimizationLevel: 'all' });
  const attributes = await ort.InferenceSession.create(modelFile(dir, 'attributes.onnx'), { executionProviders: ['cpu'], graphOptimizationLevel: 'all' });
  return {
    async run(window, starts, length) {
      const out = await scorer.run({ waveform: new ort.Tensor('float32', window, [2, window.length / 2]) });
      const score = floats(out.score, 'score');
      const features = floats(out.features, 'features');
      const [tracks = 0, frames = 0, dim = 0] = out.features!.dims;
      const intervals = decodeIntervals(score, tracks, frames, starts, length ?? frames);
      const ends = endFeatures(features, frames, dim, intervals);
      for (const t of Object.values(out)) t.dispose();
      if (ends.count === 0) return { intervals, attributes: {} };
      const rows = await attributes.run({ begin: new ort.Tensor('float32', ends.begin, [ends.count, dim]), end: new ort.Tensor('float32', ends.end, [ends.count, dim]) });
      return { intervals, attributes: Object.fromEntries(Object.entries(rows).map(([k, t]) => [k, floats(t, k)])) };
    },
    async release() {
      await scorer.release();
      await attributes.release();
    },
  };
}
