# Mecari

[Mecari](https://github.com/google/mecari) (Google, Apache-2.0, [LICENSE](LICENSE)) reads Japanese text written in kanji and
kana. The lyrics wizard's "Convert from Japanese text" uses it to turn such lyrics into romaji (`src/lyrics/kana.ts`).

`bun run fetch-models` puts these files here (models.json):

- `mecari_wasm_wrapper.cjs`, `mecari_wasm_wrapper.wasm`: Mecari built to WebAssembly from commit
  `8c688b865ea15adec1c7d8a7454d5dee6aa8ea95`, unmodified, by `scripts/mecari/build-wasm.sh` in the
  `Mecari WebAssembly` GitHub Actions workflow.
- `mecari_prons.bin.xz`: Mecari's spoken-pronunciation model, downloaded from Mecari's own release `models-20261212`.

Mecari ships no NOTICE file; its copyright notices are in the files themselves and its licence is in [LICENSE](LICENSE).
