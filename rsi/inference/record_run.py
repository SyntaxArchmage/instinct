#!/usr/bin/env python3
"""Record a measured run and its gate verdict as an eval-result.

This is the RSI-side store step: it verifies the run/manifest pairing, copies
the measured artifacts under var/rsi/runs/<run-id>/, and writes a versioned
eval-result.v1. It does not build, measure, or mutate engine configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "contract" / "python"))
from instinct_contract.validator import validate_document  # noqa: E402

DEFAULT_ROOT = Path(os.environ.get("INSTINCT_HOME", ROOT / "var")) / "rsi" / "runs"
SCHEMA_DIR = ROOT / "contract" / "schema"
EVAL_SCHEMA = "eval-result.v1"
RUN_SCHEMA = "readout-run.v1"
GATE_SCHEMA = "readout-gate.v1"
PARITY_SCHEMA = "readout-parity.v1"
BASELINE_SCHEMA = "readout-baseline.v1"
SERVER_PARITY_SCHEMA = "instinct-server-parity.v1"
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_STALE = 4


class RecordError(Exception):
    def __init__(self, message: str, code: int = EXIT_USAGE):
        super().__init__(message)
        self.code = code


def fail(message: str, code: int = EXIT_USAGE) -> None:
    raise RecordError(message, code)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        fail(f"cannot read JSON {path}: {error}", EXIT_STALE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(16 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


_SCHEMAS = {}


def validate_contract(payload: dict, name: str) -> None:
    schema = _SCHEMAS.get(name)
    if schema is None:
        schema = read_json(SCHEMA_DIR / f"{name}.json")
        _SCHEMAS[name] = schema
    errors: list[str] = []
    validate_document(payload, schema, name, errors)
    if errors:
        fail(f"{name} schema errors: " + "; ".join(errors[:5]), EXIT_STALE)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


VERDICT_STATUSES = {"pass", "unstable", "regressed", "parity-failed"}


def decision_for(gate: dict) -> tuple[str, list[str]]:
    status = gate.get("status")
    if status not in VERDICT_STATUSES:
        fail(f"gate status is not a final verdict: {status}", EXIT_STALE)
    reasons = []
    if gate.get("reason"):
        reasons.append(gate["reason"])
    if status == "pass" and gate.get("promotable"):
        return "promote", reasons + ["gate promotable"]
    if status in ("regressed", "parity-failed"):
        value = "reject"
    else:
        value = "hold"
    reasons.append(f"gate status: {status}")
    if gate.get("parity") != "ok":
        reasons.append(f"parity: {gate.get('parity')}")
    if gate.get("missing_required"):
        reasons.append("missing required metrics: " +
                       ", ".join(gate["missing_required"]))
    if status == "pass" and not gate.get("promotable"):
        reasons.append("gate not promotable")
    for regression in gate.get("regressions", []):
        reasons.append(f"regression: {regression}")
    return value, reasons


def record(run_path: Path, gate_path: Path, parity_path: Path | None,
           baseline_path: Path | None, root: Path,
           force: bool = False) -> Path:
    run = read_json(run_path)
    gate = read_json(gate_path)
    validate_contract(run, RUN_SCHEMA)
    validate_contract(gate, GATE_SCHEMA)
    run_id = run.get("run_id")
    if not isinstance(run_id, str) or not run_id or "/" in run_id or ".." in run_id:
        fail("invalid run_id", EXIT_STALE)
    if gate.get("run_id") != run_id:
        fail("gate and run ids differ", EXIT_STALE)
    if run.get("status") != "ok":
        fail("run status is not ok", EXIT_STALE)
    if run.get("code", {}).get("dirty"):
        fail("dirty runs cannot be recorded as candidates", EXIT_STALE)
    manifest_path = run_path.parent / "manifest.json"
    if not manifest_path.is_file():
        fail("manifest.json is missing next to run.json", EXIT_STALE)
    manifest_sha = sha256_file(manifest_path)
    if run.get("manifest_sha256") != manifest_sha:
        fail("manifest hash does not match run.json", EXIT_STALE)
    parity = None
    parity_sha = None
    if parity_path is not None:
        parity = read_json(parity_path)
        validate_contract(parity, PARITY_SCHEMA)
        # The server entry embeds a versioned readout of its own; a stored
        # candidate must not carry a shape the contract does not describe.
        for entry in parity.get("entries", []):
            artifact = entry.get("artifact")
            if artifact is None:
                continue
            validate_contract(artifact, SERVER_PARITY_SCHEMA)
            if artifact.get("status") != entry.get("status"):
                fail(f"parity {entry.get('id')} artifact status differs from the "
                     "entry", EXIT_STALE)
        if gate.get("parity") == "ok" and parity.get("status") != "ok":
            fail("gate says parity is ok but the artifact failed", EXIT_STALE)
        if parity.get("model_sha256") != run.get("model", {}).get("sha256"):
            fail("parity model does not match the run", EXIT_STALE)
        if parity.get("code", {}).get("commit") != run.get("code", {}).get("commit"):
            fail("parity commit does not match the run", EXIT_STALE)
        if parity.get("backend") != run.get("backend"):
            fail("parity backend does not match the run", EXIT_STALE)
        parity_sha = sha256_file(parity_path)
        expected = gate.get("parity_artifact_sha256")
        if expected is not None and parity_sha != expected:
            fail("parity artifact hash does not match gate", EXIT_STALE)
    if gate.get("parity") == "ok" and parity_path is None:
        fail("gate requires the parity artifact", EXIT_STALE)
    baseline_data = None
    if baseline_path is not None:
        try:
            baseline_data = baseline_path.read_bytes()
        except OSError as error:
            fail(f"cannot read baseline {baseline_path}: {error}", EXIT_STALE)
        try:
            baseline = json.loads(baseline_data)
        except json.JSONDecodeError as error:
            fail(f"invalid baseline JSON: {error}", EXIT_STALE)
        validate_contract(baseline, BASELINE_SCHEMA)
        if baseline.get("baseline_id") != gate.get("baseline_id"):
            fail("baseline id does not match the gate", EXIT_STALE)
        if baseline.get("model_sha256") != run.get("model", {}).get("sha256"):
            fail("baseline model does not match the run", EXIT_STALE)
        if baseline.get("backend") != run.get("backend"):
            fail("baseline backend does not match the run", EXIT_STALE)
    if gate.get("promotable") and (
            gate.get("parity") != "ok" or gate.get("regressions") or
            gate.get("missing_required")):
        fail("gate is not internally promotable", EXIT_STALE)
    value, reasons = decision_for(gate)
    store = root / run_id
    if (store / "eval-result.json").exists() and not force:
        fail(f"eval-result already exists for {run_id}; pass --force to replace",
             EXIT_STALE)
    store.mkdir(parents=True, exist_ok=True)
    copies = {
        "manifest_sha256": (manifest_path, store / "manifest.json"),
        "run_sha256": (run_path, store / "run.json"),
        "gate_sha256": (gate_path, store / "gate.json"),
    }
    artifacts = {}
    for key, (source, destination) in copies.items():
        shutil.copy2(source, destination)
        artifacts[key] = sha256_file(destination)
    artifacts["parity_sha256"] = parity_sha
    if parity_path is not None:
        shutil.copy2(parity_path, store / "parity.json")
    artifacts["baseline_sha256"] = None
    if baseline_data is not None:
        destination = store / "baseline.json"
        destination.write_bytes(baseline_data)
        shutil.copystat(baseline_path, destination)
        artifacts["baseline_sha256"] = hashlib.sha256(baseline_data).hexdigest()
    suite = run.get("suite", {})
    result = {
        "schema_version": EVAL_SCHEMA,
        "run_id": run_id,
        "created_at": utc_now(),
        "candidate": run.get("code", {}),
        "baseline_id": gate.get("baseline_id"),
        "suite": {key: suite.get(key) for key in
                  ("id", "version", "tier", "sha256")},
        "model_sha256": run.get("model", {}).get("sha256"),
        "gate": {
            "status": gate.get("status"),
            "score": gate.get("score"),
            "promotable": bool(gate.get("promotable")),
            "parity": gate.get("parity"),
        },
        "decision": {"value": value, "reasons": reasons},
        "artifacts": artifacts,
    }
    write_json_atomic(store / "eval-result.json", result)
    return store / "eval-result.json"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--parity", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args(argv)
    try:
        out = record(args.run, args.gate, args.parity, args.baseline, args.root,
                     args.force)
    except RecordError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.code
    print(f"eval-result: {out}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
