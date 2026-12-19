#!/usr/bin/env bash
# Builds Mecari's WebAssembly module (//mecari/web_demo:mecari_wasm, Emscripten + embind) at a pinned Mecari commit and copies
# it to <out dir> as the files lyricsync loads (src/lyrics/kana-node.ts):
#   mecari_wasm_wrapper.cjs    the Emscripten glue (CommonJS; .cjs because packages/lyricsync is "type": "module")
#   mecari_wasm_wrapper.wasm   the module
# Needs Bazel (bazelisk) and clang, and network access to the Bazel Central Registry. CI runs it in Mecari's own CI image
# (.github/workflows/mecari-wasm.yml) and publishes the result as release assets, so users never build it: `bun run fetch-models`
# downloads it. To build it yourself without installing Bazel, run it in that image, for example:
#   docker run --rm -v "$PWD":/src -w /src gcr.io/google.com/absl-177019/oss-linux-latest@sha256:fd9e2ce179533e027466d47157a7581aec99de5a72b46ac43165a5d58855d3ba \
#     bash -c 'curl -fsSLo /usr/local/bin/bazel https://github.com/bazelbuild/bazelisk/releases/download/v1.27.0/bazelisk-linux-amd64 && chmod +x /usr/local/bin/bazel && scripts/mecari/build-wasm.sh release/mecari'
#
# usage: scripts/mecari/build-wasm.sh <out dir> [<work dir, default .cache/mecari-src>]
set -euo pipefail

MECARI_REPO=https://github.com/google/mecari
MECARI_COMMIT=8c688b865ea15adec1c7d8a7454d5dee6aa8ea95 # main, 2026-12-14
BAZEL_VERSION=9.3.3                                    # Mecari's CI uses 9.x

out="$(realpath -m "${1:?usage: build-wasm.sh <out dir> [<work dir>]}")"
work="$(realpath -m "${2:-.cache/mecari-src}")"

if [[ ! -d "${work}/.git" ]]; then
  mkdir -p "${work}"
  git -C "${work}" init -q
  git -C "${work}" remote add origin "${MECARI_REPO}"
fi
git -C "${work}" fetch -q --depth 1 origin "${MECARI_COMMIT}"
git -C "${work}" checkout -q --force FETCH_HEAD
echo "${BAZEL_VERSION}" > "${work}/.bazelversion"

(cd "${work}" && USE_BAZEL_VERSION="${BAZEL_VERSION}" "${BAZEL:-bazel}" build --config=opt //mecari/web_demo:mecari_wasm)

bin="${work}/bazel-bin/mecari/web_demo/mecari_wasm"
mkdir -p "${out}"
cp -f "${bin}/mecari_wasm_wrapper.js" "${out}/mecari_wasm_wrapper.cjs"
cp -f "${bin}/mecari_wasm_wrapper.wasm" "${out}/mecari_wasm_wrapper.wasm"
chmod 0644 "${out}/mecari_wasm_wrapper.cjs" "${out}/mecari_wasm_wrapper.wasm"
echo "Mecari ${MECARI_COMMIT} -> ${out}"
(cd "${out}" && ls -l mecari_wasm_wrapper.* && sha256sum mecari_wasm_wrapper.*)
