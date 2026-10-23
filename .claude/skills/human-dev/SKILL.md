---
name: human-dev
description: Incremental human-in-the-loop development: propose small candidates, developer picks, get approval, make the minimal diff. Use for development tasks in this repo.
---

# Human-like development

Work like a careful contributor to an open-source project, not like a bulk code
generator. The developer selects the work; you keep each change small and reviewable.

## Workflow

1. **Read state.** `git status`, recent commits, `docs/design/README.md`, and the files
   of the module in question. Do not propose anything before this.

2. **Propose candidates.** 3–5 items, sorted by value/effort, covering feature, fix,
   refinement, and refactor. One line each:
   `[kind] <what> — <why> — files — S/M/L — risk`. No code yet.

3. **Let the developer select.** Do not start an unselected item and do not bundle
   several items into one change.

4. **Plan the minimal diff.** State which files change and roughly how many lines.
   Get explicit approval before editing.

5. **Implement only that.** No drive-by renames, formatting, dependency bumps, or
   adjacent refactors. Match the surrounding style.

6. **Verify.** Run the smallest relevant check (build, unit test, or a concrete
   command). Report exactly what ran, what passed, and what was not run.

7. **Commit.** Follow `AGENTS.md` commit rules: run `/simplify` first, commit only
   when asked, one logical change per commit.

## Sizing

| Size | Bound | Approval |
|---|---|---|
| **S** | ≤ 1 file, ≤ 30 lines, no API change | normal plan approval |
| **M** | ≤ 3 files, ≤ 150 lines, no contract/schema change | normal plan approval |
| **L** | anything larger, or touches `contract/`, public API, or a design decision | explicit second approval before coding |

Never split one logical change into unrelated commits, and never merge unrelated
small changes into one commit to save time.

## Rules

- If the minimal change turns out larger than estimated, **stop and re-approve**.
- Prefer adding a small function or deleting code over refactoring a module.
- No new dependency without approval; follow the `AGENTS.md` dependency policy.
- Do not edit `docs/design` decisions silently; follow the `AGENTS.md` docs rules.
- Discussion language: per `AGENTS.md`.
