# usage: bash held.sh <name>   the 22 held-out MUSDB songs with .cache/encoder/<name>.onnx in the app, after a good screen
set -eo pipefail
cd K:/REALAI/Lyric-Sync-exp; APP=K:/REALAI/Lyric-Sync; M=$APP/packages/lyricsync/models/hubert-base/encoder.onnx; E=.cache/encoder
SAVED=$(mktemp); cp "$M" "$SAVED"; trap 'cp "$SAVED" "$M"; rm "$SAVED"' EXIT   # the app gets its own encoder back
cp .cache/encoder/$1.onnx $M
HELD=1 bun $APP/research/eval/quick_evidence.ts $1 99 2>&1 | grep -E "songs in|rror"
HELD=1 bun $APP/research/eval/swap_evidence.ts $1 99 2>&1 | grep -E "^\||rror"
