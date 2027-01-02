# usage: bash tuning.sh <encoder name> <copy name>   all 23 tuning songs and the two annotated ones with .cache/encoder/<encoder name>.onnx in the app
set -eo pipefail
cd K:/REALAI/Lyric-Sync-exp; APP=K:/REALAI/Lyric-Sync; M=$APP/packages/lyricsync/models/hubert-base/encoder.onnx; E=.cache/encoder
SAVED=$(mktemp); cp "$M" "$SAVED"; trap 'cp "$SAVED" "$M"; rm "$SAVED"' EXIT   # the app gets its own encoder back
cp .cache/encoder/$1.onnx $M
bun $APP/research/eval/quick_evidence.ts $2 99 2>&1 | grep -E "songs in|rror"
bun $APP/research/eval/swap_evidence.ts $2 99 "all new but full-song alignment" "all new but boundary model" "all new but phones" 2>&1 | grep -E "^\||rror"
