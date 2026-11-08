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
class GenerateClass:
    """One generate traffic class inside a mixed burst."""
    name: str
    share: int
    stream: bool
    prompt_start: int


@dataclasses.dataclass(frozen=True)
class ScoreClass:
    """One score traffic class inside a mixed burst."""
    name: str
    share: int
    continuations: int
    continuation_tokens: int
    prompt_start: int


BurstClass = GenerateClass | ScoreClass


def dispatch_order(classes: tuple[BurstClass, ...],
                   concurrency: int) -> tuple[str, ...]:
    """Class names in send order: smooth weighted round-robin by share.

    Equal shares alternate (G, S, G, S, ...); a 2:1 share produces G, S, G, G.
    The order is deterministic and part of the artifact, so a readout can be
    replayed and the queueing it measured stays attributable to an arrival
    order rather than to an implicit scheduler.
    """
    total = sum(cls.share for cls in classes)
    current = [0] * len(classes)
    order: list[str] = []
    for _ in range(concurrency):
        for index, cls in enumerate(classes):
            current[index] += cls.share
        best = max(range(len(classes)), key=lambda index: (current[index],
                                                           -index))
        order.append(classes[best].name)
        current[best] -= total
    return tuple(order)


@dataclasses.dataclass(frozen=True)
class MixedScenario:
    """One closed-loop burst whose requests belong to declared traffic classes.

    Each class owns its endpoint shape and a prompt range; classes repeat one
    prompt each, so the server's prefix cache must stay disabled (the loader
    enforces `cache_tokens = 0`): with it on, the first request in a class would
    warm every later request in the same class and the burst would no longer
    measure independent requests queueing against each other.
    """
    sequence: str
    burst_concurrency: int
    cache_tokens: int
    classes: tuple[BurstClass, ...]


Scenario = GenerateScenario | ScoreScenario | MixedScenario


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
    # The concurrent leg's first prompt token; None keeps the harness default
    # (BURST_PROMPT_START). A tier deep enough that its burst prompts no longer
    # fit the model vocabulary above that default names its own window.
    burst_prompt_start: int | None = None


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
    scenarios: dict[str, Scenario]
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


def mixed_errors(*, sequence: str, burst_concurrency: int, cache_tokens: int,
                 classes: tuple[BurstClass, ...],
                 prompt_tokens: int | None = None,
                 max_new_tokens: int | None = None) -> list[str]:
    """Cross-field rules for a mixed-class burst."""
    errors: list[str] = []
    if sequence != "weighted":
        errors.append(f"unsupported mixed sequence {sequence!r}")
    if burst_concurrency < 2:
        errors.append("mixed burst needs at least two requests")
    if len(classes) < 2:
        errors.append("mixed burst needs at least two traffic classes")
    names = [cls.name for cls in classes]
    if len(set(names)) != len(names):
        errors.append(f"mixed class names are not unique: {names}")
    if cache_tokens != 0:
        errors.append("mixed classes repeat one prompt each; the prefix cache "
                      "must stay disabled (cache_tokens 0)")
    for cls in classes:
        if isinstance(cls, GenerateClass):
            errors += [f"class {cls.name}: {error}" for error in
                       request_shape_errors(
                           mode="generate", stream=cls.stream, n=1,
                           speculative=False, continuations=None,
                           continuation_tokens=None,
                           max_new_tokens=max_new_tokens,
                           burst_concurrency=0)]
        else:
            errors += [f"class {cls.name}: {error}" for error in
                       request_shape_errors(
                           mode="score", stream=False, n=1, speculative=False,
                           continuations=cls.continuations,
                           continuation_tokens=cls.continuation_tokens,
                           max_new_tokens=None, burst_concurrency=0)]
    if prompt_tokens is not None:
        for index, first in enumerate(classes):
            for second in classes[index + 1:]:
                first_end = first.prompt_start + prompt_tokens
                second_end = second.prompt_start + prompt_tokens
                if (first.prompt_start < second_end
                        and second.prompt_start < first_end):
                    errors.append(
                        f"classes {first.name!r} and {second.name!r} need "
                        "disjoint prompt ranges")
    return errors


def _burst_class(scenario: str, raw: dict) -> BurstClass:
    """Parse one traffic class; the schema owns types, this owns kind shape."""
    kind = raw["kind"]
    if kind == "generate":
        missing = {"stream"} - set(raw)
        if missing:
            fail(f"scenario {scenario}: generate class needs {sorted(missing)}")
        extra = {"continuations", "continuation_tokens"} & set(raw)
        if extra:
            fail(f"scenario {scenario}: generate class has no {sorted(extra)}")
        return GenerateClass(name=raw["name"], share=raw["share"],
                             stream=raw["stream"],
                             prompt_start=raw["prompt_start"])
    extra = {"stream"} & set(raw)
    if extra:
        fail(f"scenario {scenario}: score class has no {sorted(extra)}")
    missing = {"continuations", "continuation_tokens"} - set(raw)
    if missing:
        fail(f"scenario {scenario}: score class needs {sorted(missing)}")
    return ScoreClass(name=raw["name"], share=raw["share"],
                      continuations=raw["continuations"],
                      continuation_tokens=raw["continuation_tokens"],
                      prompt_start=raw["prompt_start"])


def _scenario(name: str, raw: dict) -> Scenario:
    mode = raw["mode"]
    if mode == "mixed":
        extra = {"stream", "n", "speculative", "continuations",
                 "continuation_tokens"} & set(raw)
        if extra:
            fail(f"scenario {name}: mixed has no {sorted(extra)}")
        missing = {"sequence", "burst_concurrency", "cache_tokens",
                   "classes"} - set(raw)
        if missing:
            fail(f"scenario {name}: mixed needs {sorted(missing)}")
        return MixedScenario(
            sequence=raw["sequence"],
            burst_concurrency=raw["burst_concurrency"],
            cache_tokens=raw["cache_tokens"],
            classes=tuple(_burst_class(name, spec)
                          for spec in raw["classes"]))
    if mode == "generate":
        extra = {"sequence", "classes", "cache_tokens"} & set(raw)
        if extra:
            fail(f"scenario {name}: generate has no {sorted(extra)}")
        missing = {"stream", "n", "speculative",
                   "burst_concurrency"} - set(raw)
        if missing:
            fail(f"scenario {name}: generate needs {sorted(missing)}")
        return GenerateScenario(
            stream=raw["stream"], n=raw["n"],
            speculative=raw["speculative"],
            burst_concurrency=raw["burst_concurrency"])
    extra = {"stream", "n", "speculative", "sequence", "classes",
             "cache_tokens"} & set(raw)
    if extra:
        fail(f"scenario {name}: score has no {sorted(extra)}")
    missing = {"continuations", "continuation_tokens",
               "burst_concurrency"} - set(raw)
    if missing:
        fail(f"scenario {name}: score needs {sorted(missing)}")
    return ScoreScenario(
        continuations=raw["continuations"],
        continuation_tokens=raw["continuation_tokens"],
        burst_concurrency=raw["burst_concurrency"])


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
        suffix_tokens=suffix_tokens,
        burst_prompt_start=raw.get("burst_prompt_start"))


def _draws_burst_prompts(scenario: Scenario) -> bool:
    """Whether `scenario` places concurrent-leg prompts from the burst range.

    A mixed burst draws every class's prompts from that class's own
    `prompt_start`, so the workload's burst range is not its to consume.
    """
    return (not isinstance(scenario, MixedScenario)
            and scenario.burst_concurrency > 0)


def _tier(name: str, raw: dict, scenarios: dict[str, Scenario]) -> Tier:
    workload = _workload(name, raw["workload"])
    names = tuple(raw["scenarios"])
    for scenario_name in names:
        scenario = scenarios.get(scenario_name)
        if scenario is None:
            fail(f"tier {name} names unknown scenario {scenario_name!r}")
        # The one semantic validation point: the catalog loader and the CLI
        # share these functions, and a scenario is judged against the workload
        # it will actually run with.
        if isinstance(scenario, MixedScenario):
            errors = mixed_errors(
                sequence=scenario.sequence,
                burst_concurrency=scenario.burst_concurrency,
                cache_tokens=scenario.cache_tokens,
                classes=scenario.classes,
                prompt_tokens=workload.prompt_tokens,
                max_new_tokens=workload.max_new_tokens)
        elif isinstance(scenario, GenerateScenario):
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
    if (workload.burst_prompt_start is not None
            and not any(_draws_burst_prompts(scenarios[scenario_name])
                        for scenario_name in names)):
        fail(f"tier {name}: burst_prompt_start needs a scenario that runs a "
             f"burst")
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


def _class_dict(cls: BurstClass) -> dict:
    kind = "generate" if isinstance(cls, GenerateClass) else "score"
    return {"kind": kind, **dataclasses.asdict(cls)}


def _scenario_dict(scenario: Scenario) -> dict:
    if isinstance(scenario, MixedScenario):
        return {"mode": "mixed",
                "sequence": scenario.sequence,
                "burst_concurrency": scenario.burst_concurrency,
                "cache_tokens": scenario.cache_tokens,
                "classes": [_class_dict(cls) for cls in scenario.classes]}
    mode = "generate" if isinstance(scenario, GenerateScenario) else "score"
    return {"mode": mode, **dataclasses.asdict(scenario)}


def consumed_workload(scenario: Scenario, workload: Workload) -> dict:
    """Only the workload fields a scenario actually executes.

    A mixed burst does not run the sequential leg, so its `requests`, cache
    sweep, and pattern knobs cannot change the measurement; including them in
    its digest would make the artifact claim a recipe it did not run.
    """
    payload = dataclasses.asdict(workload)
    # An unset optional knob is not part of the recipe: a null in the payload
    # would move the digest of every tier that never set it.
    if payload["burst_prompt_start"] is None:
        payload.pop("burst_prompt_start")
    if isinstance(scenario, MixedScenario):
        for key in ("requests", "cache_budgets", "cache_entries", "pattern",
                    "hot_prompts", "suffix_tokens", "burst_prompt_start"):
            payload.pop(key, None)
    return payload


def scenario_digest(suite: Suite, tier_name: str, scenario_name: str) -> str:
    """Canonical digest of one resolved (consumed workload, scenario) pair."""
    payload = {
        "workload": consumed_workload(suite.scenarios[scenario_name],
                                      suite.tiers[tier_name].workload),
        "scenario": _scenario_dict(suite.scenarios[scenario_name]),
    }
    return bench.sha256_bytes(bench.canonical_json(payload))


def recipe_digest(suite: Suite, tier_name: str) -> str:
    """Canonical digest of what one tier actually measures.

    Built from the ordered scenario digests rather than the raw tier block: a
    knob no scenario consumes cannot change the digest, so two tiers that run
    the same measurements compare as one recipe.
    """
    tier = suite.tiers[tier_name]
    payload = {"scenarios": [
        {"name": name, "digest": scenario_digest(suite, tier_name, name)}
        for name in tier.scenarios]}
    return bench.sha256_bytes(bench.canonical_json(payload))
