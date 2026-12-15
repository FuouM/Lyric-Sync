// src/lyrics/kana-node.ts
// Loads Mecari (kana.ts) in Bun or Node from <package root>/models/mecari/: the Emscripten glue, the .wasm and the `prons`
// model, all fetched by `bun run fetch-models` (models.json). The glue is CommonJS, hence the .cjs name in this "type": "module" package.

import * as fs from 'node:fs';
import { createRequire } from 'node:module';
import { modelFile } from '../paths.ts';
import { dictionaryG2P } from './dictionary.ts';
import { convertJapaneseLyrics, MecariReader, type KanaConversion, type MecariWasmFactory } from './kana.ts';

/** The files under models/mecari/. */
export const MECARI_FILES = {
  glue: 'mecari_wasm_wrapper.cjs',
  wasm: 'mecari_wasm_wrapper.wasm',
  model: 'mecari_prons.bin.xz',
} as const;

let loading: Promise<MecariReader> | null = null;

function factoryFrom(mod: unknown): MecariWasmFactory {
  if (typeof mod === 'function') return mod as MecariWasmFactory;
  if (typeof mod === 'object' && mod !== null && 'default' in mod && typeof mod.default === 'function') return mod.default as MecariWasmFactory;
  throw new Error(`${MECARI_FILES.glue} does not export the Mecari module factory (loadMecariWasm).`);
}

/** Mecari with its `prons` model, loaded once per process. Throws naming the missing file when the models were not fetched. */
export function loadMecariReader(): Promise<MecariReader> {
  if (!loading) {
    loading = (async () => {
      const glue = modelFile('mecari', MECARI_FILES.glue);
      const wasm = modelFile('mecari', MECARI_FILES.wasm);
      const model = modelFile('mecari', MECARI_FILES.model);
      const factory = factoryFrom(createRequire(import.meta.url)(glue));
      return MecariReader.create(factory, new Uint8Array(fs.readFileSync(wasm)), new Uint8Array(fs.readFileSync(model)));
    })();
    loading.catch(() => {
      loading = null;
    });
  }
  return loading;
}

/** Converts the Japanese-script lines of a lyrics text to romaji lyrics words (see convertJapaneseLyrics). */
export async function japaneseLyricsToRomaji(text: string): Promise<KanaConversion> {
  return convertJapaneseLyrics(text, await loadMecariReader(), dictionaryG2P('ja'));
}
