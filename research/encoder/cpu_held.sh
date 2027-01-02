# Scores an encoder on the 22 held-out MUSDB songs on the CPU. The shipped encoder is put back.
# usage: bash cpu_held.sh <encoder name in .cache/encoder>
set -eo pipefail
cd K:/REALAI/Lyric-Sync-exp; APP=K:/REALAI/Lyric-Sync; M=$APP/packages/lyricsync/models/hubert-base/encoder.onnx; E=.cache/encoder
SAVED=$(mktemp); cp "$M" "$SAVED"; trap 'cp "$SAVED" "$M"; rm "$SAVED"' EXIT   # the app gets its own encoder back
cp $E/$1.onnx $M
export HELD=1 DEVICE=${DEVICE:-cpu}
nice -n 15 bun $APP/research/eval/quick_evidence.ts $1 99 2>&1 | tail -1
cp "$SAVED" "$M"
nice -n 15 bun $APP/research/eval/swap_evidence.ts $1 99 "all new but full-song alignment" "all new but phones" 2>&1
