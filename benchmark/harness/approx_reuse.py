"""Offline single-edit KV + GDN reuse pilot, not an M3 acceptance test."""

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import bench


REVISION = "556f8670445ba784fe9920747c356bd7a8334479"
PREFIXES = (128, 512)
TAIL = 32
CONTINUATION = 128
FILES = 8
PILOT_SPAN = max(PREFIXES) + TAIL + CONTINUATION


def source(*args):
    return subprocess.check_output(["git", *args], cwd=bench.ROOT, text=True)


def window(header, donor, body, start, length):
    split = start + length - len(header)
    common = body[start:split]
    tail = body[split:split + TAIL]
    expected = body[split + TAIL:split + TAIL + CONTINUATION]
    return header + common, donor + common, tail, expected


def cases(encode, holdout=False):
    header = encode("Session: 4\n")
    donor = encode("Session: 5\n")
    if len(header) != len(donor):
        raise ValueError("session headers must have the same token length")
    paths = source("ls-tree", "-r", "--name-only", REVISION).splitlines()
    if holdout:
        yield from holdout_cases(encode, paths, header, donor)
        return
    listing = encode("\n".join(paths))
    for task, pattern in (("prose", "docs/design/*.md"), ("code", "inference/src/*/*.cpp")):
        selected = 0
        for path in paths:
            if not Path(path).match(pattern):
                continue
            body = encode(source("show", f"{REVISION}:{path}"))
            if len(body) < PILOT_SPAN:
                continue
            for length in PREFIXES:
                if selected == 0:
                    yield "control", path, *window(header, header, body, 0, length)
                yield task, path, *window(header, donor, body, 0, length)
                if task == "code":
                    yield from tool_cases(encode, listing, path, length, selected + 1)
            selected += 1
            if selected == FILES:
                break
        if selected != FILES:
            raise ValueError(f"not enough {task} fixtures at {REVISION}")


def holdout_cases(encode, paths, header, donor):
    for task, directory, suffixes, count in (
            ("prose", "docs/design/", (".md",), 256),
            ("code", "inference/", (".cpp", ".h", ".cu"), 768)):
        selected = 0
        for path in paths:
            if not path.startswith(directory) or not path.endswith(suffixes):
                continue
            body = encode(source("show", f"{REVISION}:{path}"))
            start = PILOT_SPAN
            while selected < count:
                length = PREFIXES[selected % len(PREFIXES)]
                sample = window(header, donor, body, start, length)
                if len(sample[-1]) != CONTINUATION:
                    break
                if selected < len(PREFIXES):
                    yield "control", path, *window(header, header, body, start, length)
                yield task, path, *sample
                start += length - len(header) + TAIL + CONTINUATION
                selected += 1
            if selected == count:
                break
        if selected != count:
            raise ValueError(f"only {selected} {task} holdout windows")


def tool_cases(encode, listing, path, length, limit):
    def prompt(session, count):
        start = encode(f"Session: {session}\nLine limit: {count}\nRepository files:\n")
        end = encode(f'\nRead {path} from line one using the line limit above. '
                     'Reply only with JSON: {"name":"read_file","arguments":'
                     '{"path":"...","limit":number}}\n')
        return start + listing[:length + TAIL - len(start) - len(end)] + end

    target = prompt(4, limit)
    expected = encode(json.dumps({"name": "read_file", "arguments": {
        "path": path, "limit": limit}}, separators=(",", ":")))
    for task, donor in (("tool_session", prompt(5, limit)),
                        ("tool_limit", prompt(4, limit + 1))):
        if len(target) != length + TAIL or target[length:] != donor[length:]:
            raise ValueError("tool prompt does not fit")
        yield task, path, target[:length], donor[:length], target[length:], expected


def fixtures(server, model, holdout):
    port = bench.free_port()
    command = [str(server), "-m", str(model), "--port", str(port), "-ngl", "0",
               "--no-warmup", "-c", "2048", "-np", "1"]
    process, _ = bench.start_server(command, port, 120, "approx-tokenize-")
    try:
        def encode(text):
            body = bench.canonical_json({"content": text, "add_special": False,
                                         "parse_special": False})
            return bench.http_json(f"http://127.0.0.1:{port}/tokenize", 30, body,
                                   {"Content-Type": "application/json"})[1]["tokens"]

        return list(cases(encode, holdout))
    finally:
        bench.stop_server(process)


def probe_input(samples):
    lines = []
    for task, path, target, donor, tail, expected in samples:
        edits = sum(left != right for left, right in zip(target, donor, strict=True))
        if (len(target) not in PREFIXES or edits != int(task != "control") or
                len(tail) != TAIL or not expected):
            raise ValueError(f"bad {task} fixture: {path}")
        lines.append(" ".join(map(bench.token_csv, (target, donor, tail, expected))))
    return "\n".join(lines) + "\n"


def summarize(samples, output):
    buckets = {}
    for sample, line in zip(samples, output.splitlines(), strict=True):
        task, path, target, _, _, expected = sample
        exact, reused, *tokens = line.split()
        predictions = list(map(int, tokens))
        delta = float(reused) - float(exact)
        if not math.isfinite(delta) or len(predictions) != 2 * len(expected):
            raise ValueError(f"invalid score for {path}")
        mismatches = sum(left != right for left, right in
                         zip(predictions[::2], predictions[1::2]))
        if task == "control" and (delta or mismatches):
            raise ValueError(f"exact clone parity failed for {path}")
        stats = buckets.setdefault(f"{task}/{len(target)}", {
            "requests": 0, "tokens": 0, "mismatches": 0, "delta_nll": 0.0})
        stats["requests"] += 1
        stats["tokens"] += len(expected)
        stats["mismatches"] += mismatches
        stats["delta_nll"] += delta
    for stats in buckets.values():
        stats["delta_nll_per_token"] = stats.pop("delta_nll") / stats["tokens"]
        stats["top1_agreement"] = 1 - stats["mismatches"] / stats["tokens"]
    return buckets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--holdout", action="store_true",
                        help="score disjoint prose and code windows")
    parser.add_argument("--tokenizer", type=Path,
                        default=Path("var/llama-build/bin/llama-server"))
    parser.add_argument("--probe", type=Path,
                        default=Path("build-cuda-release/inference/approx-reuse-probe"))
    parser.add_argument("--output", type=Path, default=Path("benchmark/results/approx-reuse"))
    args = parser.parse_args()
    samples = fixtures(args.tokenizer, args.model, args.holdout)
    payload = probe_input(samples)
    config = {"source": REVISION, "holdout": args.holdout, "prefill_chunk": 128,
              "probe_sha256": bench.sha256_file(args.probe),
              "tokenizer_sha256": bench.sha256_file(args.tokenizer),
              "fixture_sha256": bench.sha256_bytes(payload.encode())}
    code = bench.git_info()
    output = args.output / bench.make_run_id(code["commit"])
    manifest = {"config": config, "git": code, "model_sha256": bench.model_sha256(args.model),
                "config_sha256": bench.sha256_bytes(bench.canonical_json(config)),
                "seed": None, "kernel_tier": "A", "hardware": bench.probe_hardware("cuda")}
    bench.write_json(output / "manifest.json", manifest)
    (output / "cases.txt").write_text(payload)
    print(f"Scoring {len(samples)} pairs in {output}", flush=True)
    scores = subprocess.check_output([args.probe, args.model], input=payload, text=True,
                                     env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    (output / "scores.txt").write_text(scores)
    report = summarize(samples, scores)
    bench.write_json(output / "pilot.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
