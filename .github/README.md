# CI runners

`.github/workflows/ci.yml` has two jobs:

| Job | Runner | Runs |
|---|---|---|
| `cpu` | `ubuntu-latest` (GitHub-hosted) | configure, build, `ctest` |
| `gpu` | `[self-hosted, linux, gpu]` | `nvidia-smi` probe, Release build, `ctest --timeout 600` |

The GPU runner is this H800 machine. It must be registered by hand; the
registration token is never written to the repo or to the transcript.

## Registering the GPU runner

The runner is unpacked at `~/actions-runner` (v2.338.1). Configure it:

```bash
cd ~/actions-runner
./config.sh --url https://github.com/SyntaxArchmage/instinct \
  --name h800-$(hostname -s) \
  --labels self-hosted,linux,gpu \
  --unattended
```

`config.sh` prompts for the registration token, from
`Settings > Actions > Runners > New self-hosted runner`. Run it interactively so
the token is typed directly and never captured by a command line.

Then start it:

```bash
./run.sh                    # foreground, for the first check
sudo ./svc.sh install "$USER" && sudo ./svc.sh start   # as a service
```

`svc.sh` needs sudo; the installer asks for a password.

## Notes

- The `cpu` job stays on GitHub-hosted runners; only the slow/GPU work moves here.
- Add the `cpu` label to this runner only if the GitHub-hosted path is unavailable.
- The GPU job currently builds the same CPU-only tree; it exists to hold slow and
  GPU-dependent steps as they land.