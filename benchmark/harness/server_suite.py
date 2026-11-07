#!/usr/bin/env python3
"""Typed model for the versioned serving scenario catalog.

The catalog is inert data: scenarios name a request shape, tiers name the
complete measurement recipe and the ordered scenarios to run. Shape is closed
by `contract/schema/server-suite.v1.json`; the cross-field semantics that a
JSON schema subset cannot express (mode-specific fields, speculative budget,
burst within queue depth, pattern-specific knobs) live here, in one place, and
are shared with `server_bench.py`'s CLI validation.

Importing this module has no side effects; it does not read the catalog.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import bench

ROOT = bench.ROOT
SUITE_SCHEMAS = {
    "server-suite.v1": ROOT / "contract" / "schema" / "server-suite.v1.json",
}
PATTERNS = ("repeat", "alternate", "growth", "cycle")


@dataclasses.dataclass(frozen=True)
class GenerateScenario:
    stream: bool
    n: int
    speculative: bool
    burst_concurrency: int


@dataclasses.dataclass(frozen=True)
class ScoreScenario:
    continuations: int
    continuation_tokens: int
    burst_concurrency: int


@dataclasses.dataclass(frozen=True)
class Workload:
    prompt_tokens: int
    max_new_tokens: int
    requests: int
    cache_budgets: tuple[int, ...]
    cache_entries: tuple[int, ...]
    max_concurrency: int
    max_queued: int
    prefill_chunk: int
    pattern: str
    hot_prompts: int | None = None
    suffix_tokens: int | None = None


@dataclasses.dataclass(frozen=True)
class Tier:
    workload: Workload
    scenarios: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Suite:
    schema: str
    id: str
    version: int
    default_tier: str
    scenarios: dict[str, GenerateScenario | ScoreScenario]
    tiers: dict[str, Tier]
    file_sha256: str


def fail(message: str) -> None:
    bench.fail(f"server suite: {message}")


def request_shape_errors(*, mode: str, stream: bool, n: int,
                         speculative: bool, continuations: int | None,
                         continuation_tokens: int | None,
                         max_new_tokens: int | None,
                         burst_concurrency: int) -> list[str]:
    """The cross-field request rules shared by the CLI and the catalog.

    A value of None means "not part of this mode"; the caller resolves its own
    defaults first, so the CLI and the catalog answer with the same contract.
    """
    errors: list[str] = []
    if burst_concurrency < 0:
        errors.append("burst_concurrency must be non-negative")
    if mode == "score":
        if stream:
            errors.append("score has no stream")
        if n != 1:
            errors.append("score has no groups (n > 1)")
        if speculative:
            errors.append("score has no speculative drafting")
        if continuations is None:
            errors.append("score needs continuations")
        if continuation_tokens is None:
            errors.append("score needs continuation_tokens")
    elif mode == "generate":
        if continuations is not None or continuation_tokens is not None:
            errors.append("continuations are score-only")
        if stream and n != 1:
            errors.append("stream does not support n > 1")
        if speculative and n != 1:
            errors.append("speculative requires n = 1")
        if speculative and burst_concurrency:
            errors.append("speculative does not drive a burst")
        if (speculative and max_new_tokens is not None
                and max_new_tokens < 2):
            errors.append("speculative needs max_new_tokens >= 2")
    else:
        errors.append(f"unknown mode {mode!r}")
    return errors


def _scenario(name: str, raw: dict) -> GenerateScenario | ScoreScenario:
    mode = raw["mode"]
    if mode == "generate":
        missing = {"stream", "n", "speculative", "burst_concurrency"} - set(raw)
        if missing:
            fail(f"scenario {name}: generate needs {sorted(missing)}")
        scenario = GenerateScenario(
            stream=raw["stream"], n=raw["n"],
            speculative=raw["speculative"],
            burst_concurrency=raw["burst_concurrency"])
        errors = request_shape_errors(
            mode=mode, stream=scenario.stream, n=scenario.n,
            speculative=scenario.speculative, continuations=None,
            continuation_tokens=None, max_new_tokens=None,
            burst_concurrency=scenario.burst_concurrency)
    else:
        extra = {"stream", "n", "speculative"} & set(raw)
        if extra:
            fail(f"scenario {name}: score has no {sorted(extra)}")
        missing = {"continuations", "continuation_tokens",
                   "burst_concurrency"} - set(raw)
        if missing:
            fail(f"scenario {name}: score needs {sorted(missing)}")
        scenario = ScoreScenario(
            continuations=raw["continuations"],
            continuation_tokens=raw["continuation_tokens"],
            burst_concurrency=raw["burst_concurrency"])
        errors = request_shape_errors(
            mode=mode, stream=False, n=1, speculative=False,
            continuations=scenario.continuations,
            continuation_tokens=scenario.continuation_tokens,
            max_new_tokens=None,
            burst_concurrency=scenario.burst_concurrency)
    if errors:
        fail(f"scenario {name}: " + "; ".join(errors))
    return scenario


def _workload(tier: str, raw: dict) -> Workload:
    pattern = raw["pattern"]
    hot_prompts = raw.get("hot_prompts")
    suffix_tokens = raw.get("suffix_tokens")
    if pattern == "cycle":
        if hot_prompts is None:
            fail(f"tier {tier}: pattern cycle needs hot_prompts")
        if suffix_tokens is not None:
            fail(f"tier {tier}: suffix_tokens is growth-only")
    elif pattern == "growth":
        if suffix_tokens is None:
            fail(f"tier {tier}: pattern growth needs suffix_tokens")
        if hot_prompts is not None:
            fail(f"tier {tier}: hot_prompts is cycle-only")
    elif hot_prompts is not None or suffix_tokens is not None:
        fail(f"tier {tier}: pattern {pattern} takes no pattern knobs")
    return Workload(
        prompt_tokens=raw["prompt_tokens"],
        max_new_tokens=raw["max_new_tokens"],
        requests=raw["requests"],
        cache_budgets=tuple(raw["cache_budgets"]),
        cache_entries=tuple(raw["cache_entries"]),
        max_concurrency=raw["max_concurrency"],
        max_queued=raw["max_queued"],
        prefill_chunk=raw["prefill_chunk"],
        pattern=pattern,
        hot_prompts=hot_prompts,
        suffix_tokens=suffix_tokens)


def _tier(name: str, raw: dict,
          scenarios: dict[str, GenerateScenario | ScoreScenario]) -> Tier:
    workload = _workload(name, raw["workload"])
    names = tuple(raw["scenarios"])
    for scenario_name in names:
        scenario = scenarios.get(scenario_name)
        if scenario is None:
            fail(f"tier {name} names unknown scenario {scenario_name!r}")
        if isinstance(scenario, GenerateScenario):
            errors = request_shape_errors(
                mode="generate", stream=scenario.stream, n=scenario.n,
                speculative=scenario.speculative, continuations=None,
                continuation_tokens=None,
                max_new_tokens=workload.max_new_tokens,
                burst_concurrency=scenario.burst_concurrency)
        else:
            errors = request_shape_errors(
                mode="score", stream=False, n=1, speculative=False,
                continuations=scenario.continuations,
                continuation_tokens=scenario.continuation_tokens,
                max_new_tokens=None,
                burst_concurrency=scenario.burst_concurrency)
        if errors:
            fail(f"tier {name}, scenario {scenario_name}: " +
                 "; ".join(errors))
        if scenario.burst_concurrency > workload.max_queued:
            fail(f"tier {name}, scenario {scenario_name}: burst "
                 f"{scenario.burst_concurrency} exceeds max_queued "
                 f"{workload.max_queued}")
    return Tier(workload=workload, scenarios=names)


def load_suite(path: Path) -> Suite:
    raw, data = bench.read_json_bytes(path)
    schema = raw.get("schema")
    schema_path = SUITE_SCHEMAS.get(schema)
    if schema_path is None:
        fail(f"unsupported schema: {schema!r}")
    errors = bench.schema_errors(raw, schema_path, "server suite")
    if errors:
        fail("; ".join(errors[:5]))
    scenarios = {name: _scenario(name, spec)
                 for name, spec in raw["scenarios"].items()}
    tiers = {name: _tier(name, spec, scenarios)
             for name, spec in raw["tiers"].items()}
    if raw["default_tier"] not in tiers:
        fail(f"default_tier {raw['default_tier']!r} is not a tier")
    return Suite(schema=schema, id=raw["id"], version=raw["version"],
                 default_tier=raw["default_tier"], scenarios=scenarios,
                 tiers=tiers, file_sha256=bench.sha256_bytes(data))


def _scenario_dict(scenario: GenerateScenario | ScoreScenario) -> dict:
    mode = "generate" if isinstance(scenario, GenerateScenario) else "score"
    return {"mode": mode, **dataclasses.asdict(scenario)}


def recipe_digest(suite: Suite, tier_name: str) -> str:
    """Canonical digest of what one tier actually measures."""
    tier = suite.tiers[tier_name]
    payload = {
        "workload": dataclasses.asdict(tier.workload),
        "scenarios": [_scenario_dict(suite.scenarios[name])
                      for name in tier.scenarios],
    }
    return bench.sha256_bytes(bench.canonical_json(payload))


def scenario_digest(suite: Suite, tier_name: str, scenario_name: str) -> str:
    """Canonical digest of one resolved (workload, scenario) pair."""
    payload = {
        "workload": dataclasses.asdict(suite.tiers[tier_name].workload),
        "scenario": _scenario_dict(suite.scenarios[scenario_name]),
    }
    return bench.sha256_bytes(bench.canonical_json(payload))
