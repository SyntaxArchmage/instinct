#!/usr/bin/env bash
# Download a GGUF file into $INSTINCT_HOME/models/<org>/<repo>/<file>.
# Usage: download-gguf.sh [ORG/NAME] [FILE.gguf]
# Env:   INSTINCT_HOME (default <repo>/var), MODELSCOPE_DOMAIN (default www.modelscope.cn)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
INSTINCT_HOME=${INSTINCT_HOME:-$ROOT/var}
DOMAIN=${MODELSCOPE_DOMAIN:-www.modelscope.cn}
REPO=${1:-unsloth/Qwen3.8-27B-GGUF}
FILE=${2:-Qwen3.8-27B-Q4_0.gguf}

case "$REPO" in
  */*) ;;
  *) echo "repo must be ORG/NAME: $REPO" >&2; exit 2 ;;
esac
case "$REPO$FILE" in
  *..*|/*) echo "refusing path component in '$REPO' / '$FILE'" >&2; exit 2 ;;
esac

command -v modelscope >/dev/null 2>&1 || {
  echo "modelscope CLI not found; pip install modelscope" >&2
  exit 1
}

DEST="$INSTINCT_HOME/models/$REPO"
TARGET="$DEST/$FILE"
mkdir -p "$DEST"

if [ -s "$TARGET" ]; then
  echo "already present: $TARGET"
else
  echo "downloading $REPO/$FILE from $DOMAIN"
  MODELSCOPE_DOMAIN="$DOMAIN" modelscope download --model "$REPO" "$FILE" \
    --local_dir "$DEST" >/dev/null
fi

[ -s "$TARGET" ] || { echo "download did not produce a non-empty $TARGET" >&2; exit 1; }

# Verify against the publisher's digest, not trust-on-first-use.
FILES_URL="https://$DOMAIN/api/v1/models/$REPO/repo/files?Revision=master&Recursive=true"
EXPECTED=$(curl -fsS "$FILES_URL" | python3 -c \
  'import json,sys; print(next((f["Sha256"] for f in json.load(sys.stdin)["Data"]["Files"] if f["Path"]==sys.argv[1]), ""))' \
  "$FILE")
ACTUAL=$(sha256sum "$TARGET" | cut -d' ' -f1)
if [ -z "$EXPECTED" ]; then
  echo "warning: no publisher digest for $FILE" >&2
elif [ "$EXPECTED" != "$ACTUAL" ]; then
  echo "checksum mismatch for $FILE: expected $EXPECTED, got $ACTUAL" >&2
  exit 1
fi

echo "path:   $TARGET"
echo "bytes:  $(stat -c %s "$TARGET")"
echo "sha256: $ACTUAL"
