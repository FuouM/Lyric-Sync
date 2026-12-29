// packages/lyricsync/src/evidence/models.ts
// The bundled HuBERT forced-aligner models: one encoder, and per flavor a directory with its heads.onnx, vocab.json, config.json and
// dictionaries.

import * as path from 'node:path';
import { modelFile } from '../paths.ts';

export function getHubertDir(flavor: 'base' | 'combined'): string {
  return path.dirname(modelFile(flavor === 'base' ? 'hubert-base' : 'hubert-combined', 'heads.onnx'));
}

/** The encoder both flavors read. */
export function hubertEncoderFile(): string {
  return modelFile('hubert-base', 'encoder.onnx');
}
