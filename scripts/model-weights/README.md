# scripts/model-weights/

Fetches model weights into `$INSTINCT_HOME/models/<org>/<repo>/`. Path convention,
`INSTINCT_HOME` default and gitignore rule are owned by
[`docs/design/07-repo-layout.md`](../../docs/design/07-repo-layout.md); this directory
only holds the scripts.

```bash
scripts/model-weights/download-gguf.sh                  # Qwen3.8-27B Q4_0
scripts/model-weights/download-gguf.sh unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-Q8_0.gguf
```

Source is **ModelScope** (`MODELSCOPE_DOMAIN`, default `www.modelscope.cn`). Direct
Hugging Face is unreachable from this machine, and ModelScope mirrors the same repos
while publishing a per-file sha256, so the download is verified against the publisher's
digest rather than being trust-on-first-use.

Prints the destination path, byte size and sha256. Re-running skips a non-empty existing
file; delete it to fetch a different revision.
