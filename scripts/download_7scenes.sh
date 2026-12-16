#!/usr/bin/env bash
# Download sequence 01 of every 7-Scenes scene: scripts/download_7scenes.sh <destination>
set -euo pipefail
DEST="${1:?usage: $0 <destination directory>}"
URL="https://download.microsoft.com/download/2/8/5/28564B23-0828-408F-8631-23B1EFF1DAC8"
mkdir -p "$DEST"

for scene in chess fire heads office pumpkin redkitchen stairs; do
    if compgen -G "$DEST/$scene/seq-01/*.color.png" > /dev/null; then
        echo "$scene: already there"
        continue
    fi
    echo "$scene: downloading"
    curl -fSL -C - --retry 5 "$URL/$scene.zip" -o "$DEST/$scene.zip"
    unzip -q -o "$DEST/$scene.zip" "$scene/seq-01.zip" -d "$DEST"
    unzip -q -o "$DEST/$scene/seq-01.zip" -d "$DEST/$scene"
    rm -f "$DEST/$scene.zip" "$DEST/$scene/seq-01.zip"
done
