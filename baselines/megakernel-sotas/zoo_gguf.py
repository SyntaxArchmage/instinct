#!/usr/bin/env python3
"""Run the pinned zoo BF16 engine using dequantized weights from our GGUF.

This preserves checkpoint identity, but uses BF16 activations instead of Instinct
q8 rounding. Results are same-model-different-math, never an exact-case baseline.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time

import gguf
import numpy as np
import torch

from baseline import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class GgufWeights:
    def __init__(self, model_path):
        self.reader = gguf.GGUFReader(model_path)
        self.tensors = {tensor.name: tensor for tensor in self.reader.tensors}
        self.maps = {}

    def get(self, name):
        prefix = "model.language_model."
        centered = False
        negative_a = False
        if name == "lm_head.weight":
            key = "output.weight"
        elif name == prefix + "embed_tokens.weight":
            key = "token_embd.weight"
        elif name == prefix + "norm.weight":
            key, centered = "output_norm.weight", True
        else:
            parts = name.removeprefix(prefix + "layers.").split(".", 1)
            layer, suffix = parts
            mapping = {
                "input_layernorm.weight": "attn_norm.weight",
                "post_attention_layernorm.weight": "post_attention_norm.weight",
                "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
                "mlp.down_proj.weight": "ffn_down.weight",
                "self_attn.q_proj.weight": "attn_q.weight", "self_attn.k_proj.weight": "attn_k.weight",
                "self_attn.v_proj.weight": "attn_v.weight", "self_attn.o_proj.weight": "attn_output.weight",
                "self_attn.q_norm.weight": "attn_q_norm.weight", "self_attn.k_norm.weight": "attn_k_norm.weight",
                "linear_attn.in_proj_qkv.weight": "attn_qkv.weight",
                "linear_attn.in_proj_z.weight": "attn_gate.weight",
                "linear_attn.in_proj_b.weight": "ssm_beta.weight",
                "linear_attn.in_proj_a.weight": "ssm_alpha.weight",
                "linear_attn.out_proj.weight": "ssm_out.weight",
                "linear_attn.conv1d.weight": "ssm_conv1d.weight",
                "linear_attn.A_log": "ssm_a", "linear_attn.dt_bias": "ssm_dt.bias",
                "linear_attn.norm.weight": "ssm_norm.weight",
            }
            key = f"blk.{int(layer)}.{mapping[suffix]}"
            centered = suffix in ("input_layernorm.weight", "post_attention_layernorm.weight",
                                 "self_attn.q_norm.weight", "self_attn.k_norm.weight")
            negative_a = suffix == "linear_attn.A_log"
        tensor = self.tensors[key]
        values = gguf.quants.dequantize(tensor.data, tensor.tensor_type).reshape(tuple(reversed(tensor.shape)))
        result = torch.from_numpy(np.array(values, dtype=np.float32, copy=True))
        # GGUF stores RMS gains and negative exp(A_log), unlike the HF loader.
        if centered:
            result = result - 1.0
        if negative_a:
            if not bool((result < 0).all()):
                raise ValueError("GGUF ssm_a must contain negative decay rates")
            result = (-result).log()
        if result.ndim > 1:
            result = result.to(torch.bfloat16)
        return result.cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", default="1,4,8")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    batches = [int(value) for value in args.batches.split(",")]
    if any(batch not in (1, 2, 4, 8) for batch in batches):
        parser.error("native validated batch range is 1,2,4,8")
    torch.set_num_threads(8)
    binary_sha256 = digest(args.binary)
    os.environ.update(MK_LIB=str(args.binary.resolve()), MK_TRACK="A", MK_W12="0")
    api = HERE / "sources/zoo/engines/qwen3.8-27b_b200/offline-a/engine/api.py"
    spec = importlib.util.spec_from_file_location("zoo_api", api)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.Weights = lambda _: GgufWeights(args.model)
    model_dir = args.output.parent / "zoo-model-config"
    model_dir.mkdir(parents=True, exist_ok=True)
    types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)]
    (model_dir / "config.json").write_text(json.dumps({"text_config": {
        "hidden_size": 5120, "vocab_size": 248320, "layer_types": types}}))
    engine = module.Engine(str(model_dir), max(batches), args.context + args.warmup + args.steps + 8)
    report = {"status": "running", "classification": "same-model-different-math",
              "binary_sha256": binary_sha256,
              "checkpoint": str(args.model.resolve()), "matched_case": False,
              "independent_model_oracle_passed": False,
              "numeric_scope": "finite full logits and bitwise reset/replay only; independent full-model equivalence is not asserted",
              "warmup": args.warmup, "steps": args.steps, "context": args.context, "cells": []}
    for batch in batches:
        engine.reset()
        for position in range(args.context):
            engine.step(torch.full((batch,), 1000 + position % 128, dtype=torch.int64, device="cuda"))
        for step in range(args.warmup):
            engine.step(torch.full((batch,), 1004 + step, dtype=torch.int64, device="cuda"))
        samples, outputs = [], []
        for step in range(args.steps):
            tokens = torch.full((batch,), 1004 + args.warmup + step, dtype=torch.int64, device="cuda")
            torch.cuda.synchronize()
            start = time.perf_counter()
            logits = engine.step(tokens)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
            if not bool(torch.isfinite(logits).all()):
                raise RuntimeError("nonfinite native model logits")
            outputs.append(logits.cpu())
        engine.reset()
        for position in range(args.context + args.warmup + args.steps):
            token = 1000 + position % 128 if position < args.context else 1004 + position - args.context
            logits = engine.step(torch.full((batch,), token, dtype=torch.int64, device="cuda"))
            if position >= args.context + args.warmup:
                if not torch.equal(logits.cpu(), outputs[position - args.context - args.warmup]):
                    raise RuntimeError("native reset/replay logits mismatch")
        report["cells"].append({"batch": batch, "finite": True, "reset_replay_bitwise": True,
                                "samples_ms": samples, "median_ms": statistics.median(samples),
                                "top1": outputs[-1].argmax(-1).tolist()})
        print(f"zoo Qwen27B B{batch}: executed, finite and reset/replay passed", flush=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    engine.close()
    if digest(args.binary) != binary_sha256:
        raise RuntimeError("zoo binary changed during validation")
    report["status"] = "executed"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
