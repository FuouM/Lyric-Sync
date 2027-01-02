# Scores an encoder on the CPU: 2 annotated and 23 MUSDB tuning songs, meltdown, suika_retro and the 10 Ritsu songs. The shipped encoder is put back.
# usage: bash cpu_screen.sh <encoder name in .cache/encoder>
set -eo pipefail
cd K:/REALAI/Lyric-Sync-exp; APP=K:/REALAI/Lyric-Sync; M=$APP/packages/lyricsync/models/hubert-base/encoder.onnx; E=.cache/encoder
SAVED=$(mktemp); cp "$M" "$SAVED"; trap 'cp "$SAVED" "$M"; rm "$SAVED"' EXIT   # the app gets its own encoder back
cp $E/$1.onnx $M
export DEVICE=${DEVICE:-cpu}
nice -n 15 bun $APP/research/eval/quick_evidence.ts $1 99 2>&1 | tail -1
for m in .cache/anno/meltdown.json .cache/anno/suika_only.json .cache/ritsu/ritsu.test.json; do MANIFEST=$m nice -n 15 bun $APP/research/eval/quick_evidence.ts $1 2>&1 | tail -1; done
cp "$SAVED" "$M"
nice -n 15 bun $APP/research/eval/swap_evidence.ts $1 99 "all new but full-song alignment" "all new but boundary model" "all new but phones" 2>&1
for m in .cache/anno/meltdown.json .cache/anno/suika_only.json .cache/ritsu/ritsu.test.json; do COPY=$1 nice -n 15 bun $APP/research/eval/japanese_screen.ts $m $1 2>&1 | tail -4; done
