#!/usr/bin/env bash
# Download + extract one LibriSpeech subset (creates the destination; resumable; idempotent).
#   scripts/get_librispeech.sh <subset> [dest=data]      e.g. dev-clean | test-clean | train-clean-100
# Result: <dest>/LibriSpeech/<subset>/...   Override the mirror with LIBRISPEECH_URL_BASE (file:// works too).
# Keep the tarball with KEEP_TARBALL=1.
set -euo pipefail
SUBSET=${1:?usage: get_librispeech.sh <subset> [dest]   (dev-clean | test-clean | train-clean-100 | ...)}
DEST=${2:-data}
BASE=${LIBRISPEECH_URL_BASE:-https://www.openslr.org/resources/12}
TARGET="$DEST/LibriSpeech/$SUBSET"

mkdir -p "$DEST"            # <- the old runbook one-liner `tar -C data/` failed when data/ did not exist
if [ -d "$TARGET" ] && [ -n "$(find "$TARGET" -name '*.trans.txt' -print -quit 2>/dev/null)" ]; then
  echo "already present: $TARGET"; exit 0
fi
TARBALL="$DEST/$SUBSET.tar.gz"
RESUME="-C -"; case "$BASE" in file://*) RESUME="";; esac
# shellcheck disable=SC2086
curl -fL --retry 3 $RESUME -o "$TARBALL" "$BASE/$SUBSET.tar.gz"
tar -xzf "$TARBALL" -C "$DEST"
[ -d "$TARGET" ] || { echo "extraction finished but $TARGET is missing (wrong subset name?)" >&2; exit 1; }
[ "${KEEP_TARBALL:-0}" = "1" ] || rm -f "$TARBALL"
echo "ok: $TARGET"
