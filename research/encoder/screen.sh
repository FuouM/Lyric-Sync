# usage: bash screen.sh <checkpoint> <name>   exports it and runs the 8-song screen of the app with it (about 3 minutes)
set -eo pipefail
cd K:/REALAI/Lyric-Sync-exp; export PYTHONIOENCODING=utf-8 TMP=$PWD/.cache/tmp TEMP=$PWD/.cache/tmp; APP=K:/REALAI/Lyric-Sync; M=$APP/packages/lyricsync/models/hubert-base/encoder.onnx
J:/CondaENV/chanenv/python.exe -W ignore $APP/research/encoder/distill_encoder.py export $1 .cache/encoder/$2.onnx --encoder .cache/tiny_test/now/hubert-base/encoder.onnx --models $APP/packages/lyricsync/models --weights int8 2>&1 | grep MB
SAVED=$(mktemp); cp "$M" "$SAVED"; trap 'cp "$SAVED" "$M"; rm "$SAVED"' EXIT   # the app gets its own encoder back
cp .cache/encoder/$2.onnx $M
bun $APP/research/eval/quick_evidence.ts $2 2>&1 | grep -E "songs in|rror"
bun $APP/research/eval/swap_evidence.ts $2 6 2>&1 | grep -E "^\||rror"
