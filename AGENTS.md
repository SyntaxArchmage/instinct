# AGENTS.md

## Language

- Discuss with the developer in **Chinese prose + English technical terms** (e.g. `KV cache`,
  `continuous batching`, `weight-only quantization`), regardless of the developer's language.
  Never translate the terms.
- Code, commits, and the root `README.md` stay English. In-repo module and design docs
  follow the same Chinese + English terms rule.

## Principles

- First principles: ask **why** before **how**.
- One question at a time; follow the developer's pace. Ask before proposing.
- On "discuss" / "chat": let the developer ask first. Answer with detail, sorted and
  easy to read; then raise one question.
- Development tasks use the `human-dev` skill: propose candidates, let the developer
  pick, then make the smallest necessary change with approval. Exception: while the
  autonomous loop in `RSI.md` (MVP/feature) or `RSI_PERF.md` (performance) is running,
  that file is the pre-approval — select and implement within its scope rules without
  asking per task.

## Commits

- **Always run `/simplify` on the working diff before committing.** Fix what it flags,
  or state why a finding is intentionally left as-is.
- Commit only when asked; one logical change per commit.

## Dependencies

- Only MIT, BSD-3-Clause, and Apache-2.0 dependencies. **GPL / AGPL are never accepted.**
- Vendored kernel sources keep their license headers and provenance.

## Repo invariants

- `docs/design/07-repo-layout.md` holds the binding invariants I1–I11. Read them before
  changing module boundaries, `contract/`, or `var/`.

## docs/design/

- Record design decisions here, one topic per file.
- `README.md`: index table + the list of open questions. Question text and resolution
  live in the owning topic's `OPEN`.
- `NN-kebab-topic.md`: `NN` = next free number, never reuse.
- Topics are dimensions, not conversation rounds. New findings go into the owning topic;
  never open a file for a new round.
- `decided` files: `Context`, `Decision`, [domain sections], `Tradeoffs`,
  `Rejected alternatives`, `OPEN`. `analysis` files: free-form, must end with `OPEN`
  (`none` if resolved).
- Unresolved options go under `OPEN`, never under `Decision`.
- A reversed decision is not edited: add a new topic, mark the old `superseded`, link both.
- Resolving an `OPEN`: move the answer into that topic's `Decision`, remove it from the
  README list, update the index.
- Index status: `decided` | `analysis` | `open` | `superseded`.
