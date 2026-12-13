#!/usr/bin/env bash
set -uo pipefail

DATA="${DATA:-data/rest2art}"
OUT="${OUT:-outputs}"
export VIDEO_DIR="${VIDEO_DIR:-$DATA/videos}"
mkdir -p "$OUT"

if [ "${FULL:-0}" = "1" ]; then
    CONFIG=pipeline.yaml
    objects=$(ls -d "$DATA"/hssd-data/*/ "$DATA"/abo-data/*/ | xargs -n1 basename)
else
    CONFIG=wo_video.yaml
    objects=$(ls -d "$VIDEO_DIR"/*/ | xargs -n1 basename)
fi

for obj in $objects; do
    src=$(ls -d "$DATA"/{hssd,abo}-data/"$obj"/render/rest 2>/dev/null | head -1)
    if [ -z "$src" ]; then
        echo "no renders for $obj" >&2
        continue
    fi
    echo ">> $obj"
    python -m rest2art.main --config "$CONFIG" --source "$src" --out "$OUT/$obj" --env .env \
        > "$OUT/$obj.log" 2>&1 || echo "failed: $obj (see $OUT/$obj.log)" >&2
done
