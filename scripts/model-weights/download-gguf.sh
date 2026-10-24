#!/usr/bin/env bash
# Download a GGUF file into $INSTINCT_HOME/models/<org>/<repo>/<file>.
# Usage: download-gguf.sh [ORG/NAME] [FILE.gguf]
# Env:   INSTINCT_HOME (default <repo>/var), HF_ENDPOINT (default hf-mirror.com),
#        MODEL_SHA256 (optional; fail if the downloaded file does not match)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
INSTINCT_HOME=${INSTINCT_HOME:-$ROOT/var}
HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
REPO=${1:-unsloth/Qwen3.8-27B-GGUF}
FILE=${2:-Qwen3.8-27B-Q4_0.gguf}

case "$REPO" in
  */*) ;;
  *) echo "repo must be ORG/NAME: $REPO" >&2; exit 2 ;;
esac
case "$REPO$FILE" in
  *..*|/*) echo "refusing path component in '$REPO' / '$FILE'" >&2; exit 2 ;;
esac

command -v hf >/dev/null 2>&1 || {
  echo "hf CLI not found; install huggingface_hub[cli]" >&2
  exit 1
}

DEST="$INSTINCT_HOME/models/$REPO"
TARGET="$DEST/$FILE"
mkdir -p "$DEST"

if [ -s "$TARGET" ]; then
  echo "already present: $TARGET"
else
  echo "downloading $REPO/$FILE via $HF_ENDPOINT"
  HF_ENDPOINT="$HF_ENDPOINT" hf download "$REPO" "$FILE" \
    --local-dir "$DEST" --max-workers 8 >/dev/null
fi

[ -s "$TARGET" ] || { echo "download did not produce a non-empty $TARGET" >&2; exit 1; }

SHA=$(sha256sum "$TARGET" | cut -d' ' -f1)
if [ -n "${MODEL_SHA256:-}" ] && [ "$SHA" != "$MODEL_SHA256" ]; then
  echo "checksum mismatch: expected $MODEL_SHA256, got $SHA" >&2
  exit 1
fi
echo "path:   $TARGET"
echo "bytes:  $(stat -c %s "$TARGET")"
echo "sha256: $SHA"
