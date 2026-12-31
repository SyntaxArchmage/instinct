# Workload A: one author's personal agents

`traj.jsonl` (Git LFS) holds one record per model request of one user's coding
and assistant agents over 277 days: 164,620 requests in 1,989 streams. It has no
prompt or reply text, only:

| field | meaning |
|---|---|
| `source` | agent program that sent the request; `orchestrated-*` were driven by a script and are not sampled by the replay |
| `stream` | one context that grows request by request (anonymised id) |
| `session` | agent session the stream belongs to (anonymised id) |
| `sub` | the stream is a subagent |
| `start`, `end` | seconds from the first record; `start` is null where unrecorded |
| `in`, `out` | prompt and output tokens |
| `cached` | prompt tokens the provider served from its cache |

Stream and session ids sort like the values they replace, and all times are
shifted by one whole number of seconds, so a replay samples the same sessions
with the same lengths and gaps as on the original records.

A replay synthesises token ids of these lengths, keeping the prefix that
requests of a stream share.
