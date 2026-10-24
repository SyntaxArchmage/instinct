# scripts/model-weights/

Fetches model weights into `$INSTINCT_HOME/models/<org>/<repo>/`. Path convention,
`INSTINCT_HOME` default and gitignore rule are owned by
[`docs/design/07-repo-layout.md`](../../docs/design/07-repo-layout.md); this directory
only holds the scripts.

```bash
scripts/model-weights/download-gguf.sh                  # Qwen3.8-27B Q4_0
scripts/model-weights/download-gguf.sh unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-Q8_0.gguf
MODEL_SHA256=<digest> scripts/model-weights/download-gguf.sh   # fail on mismatch
```

Defaults: `HF_ENDPOINT=https://hf-mirror.com` (direct Hugging Face is unreachable here).
Prints the destination path, byte size and sha256. Re-running skips a non-empty existing
file; delete it to fetch a different revision.

The mirror is not the canonical upstream, so the printed sha256 is a trust-on-first-use
record, not a verification. Pin it with `MODEL_SHA256` once a digest is known good.
