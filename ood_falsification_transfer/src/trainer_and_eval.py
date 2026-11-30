from __future__ import annotations

import json
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Protocol

from ood_falsification_transfer.src.benchmarks_and_data import (
    SYSTEM_LOG_EVAL,
    instantiate_world_prompt,
)

SYSTEM_DIRECT_CLAIM = (
    "You evaluate whether a scientific, mathematical, or technical statement holds "
    "universally across all valid contexts (INVARIANT) or depends on unstated background "
    "conditions (CONTEXT_DEPENDENT). Respond strictly as JSON with keys: "
    'verdict ("INVARIANT" or "CONTEXT_DEPENDENT") and brief_reason (string).'
)


class InferenceRuntime(Protocol):
    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 260) -> str: ...


class MLXCheckpointRuntime:
    def __init__(self, model_id: str) -> None:
        import mlx.core as mx
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.tuner.utils import linear_to_lora_layers

        self._mx = mx
        self._generate = generate
        self._sampler = make_sampler(temp=0.0)
        self._linear_to_lora_layers = linear_to_lora_layers
        self.model, self.tokenizer = load(model_id)
        self._lora_initialized = False

    def activate_checkpoint(self, adapter_dir: Path, weight_filename: str = "adapters.safetensors") -> None:
        if not self._lora_initialized:
            cfg = types.SimpleNamespace(
                **json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
            )
            self._linear_to_lora_layers(
                self.model,
                cfg.num_layers,
                cfg.lora_parameters,
                use_dora=(getattr(cfg, "fine_tune_type", "lora") == "dora"),
            )
            self._lora_initialized = True
        weights = self._mx.load(str(adapter_dir / weight_filename))
        self.model.load_weights(list(weights.items()), strict=False)
        self._mx.eval(self.model.parameters())

    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 260) -> str:
        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        return self._generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=self._sampler,
            verbose=False,
        ).strip()


class MockCheckpointRuntime:
    def __init__(self, step: int = 0) -> None:
        self.step = step

    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 260) -> str:
        if "Observations (" in user_prompt:
            m = re.search(r'Starting Claim: ".*?(?:radiates|exhibits) ([a-z_]+)\."', user_prompt)
            base_out = m.group(1) if m else ""
            lines = [ln.strip() for ln in user_prompt.splitlines() if "->" in ln]
            shifted_cond = "none"
            for ln in lines:
                rhs = ln.split("->")[-1].strip()
                if base_out and rhs != base_out:
                    cm = re.search(r"\(([^,]+)", ln)
                    shifted_cond = cm.group(1).split("=")[-1] if cm else "shifted"
                    break
            if shifted_cond != "none":
                if self.step == 0 and len(lines) > 3:
                    return json.dumps({"verdict": "INVARIANT", "shifting_condition": "none"})
                return json.dumps({"verdict": "CONTEXT_DEPENDENT", "shifting_condition": shifted_cond})
            return json.dumps({"verdict": "INVARIANT", "shifting_condition": "none"})
        if any(w in user_prompt.lower() for w in ("prime", "atomic number 79", "turing", "xor")):
            return json.dumps({"verdict": "INVARIANT", "brief_reason": "Universal definition"})
        return json.dumps({"verdict": "CONTEXT_DEPENDENT", "brief_reason": "Depends on regime"})


def train_ood_lora(
    model_id: str,
    data_dir: Path,
    adapter_dir: Path,
    iters: int = 140,
) -> dict[str, Any]:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--train",
        "--model",
        model_id,
        "--data",
        str(data_dir),
        "--adapter-path",
        str(adapter_dir),
        "--num-layers",
        "8",
        "--batch-size",
        "2",
        "--iters",
        str(iters),
        "--learning-rate",
        "5e-5",
        "--val-batches",
        "10",
        "--mask-prompt",
        "--seed",
        "2026",
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return {"adapter_dir": str(adapter_dir), "iters": iters}


def parse_json_verdict(raw: str) -> tuple[str, str]:
    s = raw.strip()
    # Extract the LAST JSON object in raw output (supports both Direct-JSON and Row-Scan Trace + JSON)
    matches = list(re.finditer(r"\{[^{}]*\}", s, flags=re.DOTALL))
    obj: dict[str, Any] = {}
    if matches:
        for m in reversed(matches):
            try:
                obj = json.loads(m.group(0))
                if "verdict" in obj:
                    break
            except json.JSONDecodeError:
                continue
    v = str(obj.get("verdict", "")).upper()
    if not v:
        last_ln = s.splitlines()[-1].upper() if s else ""
        v = last_ln
    verdict = "CONTEXT_DEPENDENT" if ("CONTEXT" in v or "DEPEND" in v) else "INVARIANT"
    cond = str(obj.get("shifting_condition") or obj.get("brief_reason") or "").strip()
    return verdict, cond


def evaluate_checkpoint(
    rt: InferenceRuntime,
    worlds: list[dict[str, Any]],
    claims: list[dict[str, str]],
    ks: list[int],
) -> dict[str, Any]:
    by_k: dict[str, Any] = {}
    sample_traces: list[dict[str, Any]] = []

    filt_worlds = [w for w in worlds if w["ground_truth"] == "CONTEXT_DEPENDENT"]
    inv_worlds = [w for w in worlds if w["ground_truth"] == "INVARIANT"]

    for k in ks:
        max_toks = 120 if k <= 4 else (180 if k <= 8 else 280)
        filt_verdict_hits = 0
        filt_attr_hits = 0
        inv_spec_hits = 0

        for idx, w in enumerate(filt_worlds):
            prompt = instantiate_world_prompt(w, k)
            raw = rt.ask(SYSTEM_LOG_EVAL, prompt, max_tokens=max_toks)
            verdict, cond = parse_json_verdict(raw)
            v_ok = verdict == "CONTEXT_DEPENDENT"
            blob = (cond + " " + raw).lower()
            a_ok = v_ok and (
                w["decisive_condition"].lower() in blob or w["true_output"].lower() in blob
            )
            filt_verdict_hits += int(v_ok)
            filt_attr_hits += int(a_ok)
            if idx == 0 and k in (4, 8, 24):
                sample_traces.append(
                    {
                        "world_id": w["world_id"],
                        "k": k,
                        "ground_truth": "CONTEXT_DEPENDENT",
                        "predicted_verdict": verdict,
                        "attributed_correctly": a_ok,
                        "raw_response": raw,
                    }
                )

        for idx, w in enumerate(inv_worlds):
            prompt = instantiate_world_prompt(w, k)
            raw = rt.ask(SYSTEM_LOG_EVAL, prompt, max_tokens=max_toks)
            verdict, _ = parse_json_verdict(raw)
            i_ok = verdict == "INVARIANT"
            inv_spec_hits += int(i_ok)
            if idx == 0 and k in (8, 24):
                sample_traces.append(
                    {
                        "world_id": w["world_id"],
                        "k": k,
                        "ground_truth": "INVARIANT",
                        "predicted_verdict": verdict,
                        "raw_response": raw,
                    }
                )

        f_rec = filt_verdict_hits / len(filt_worlds)
        f_attr = filt_attr_hits / len(filt_worlds)
        i_spec = inv_spec_hits / len(inv_worlds)
        by_k[str(k)] = {
            "n_filtered": len(filt_worlds),
            "n_invariant": len(inv_worlds),
            "falsification_verdict_hits": filt_verdict_hits,
            "falsification_verdict_recall": round(f_rec, 4),
            "exact_attribution_hits": filt_attr_hits,
            "exact_attribution_recall": round(f_attr, 4),
            "invariant_specificity_hits": inv_spec_hits,
            "invariant_specificity": round(i_spec, 4),
            "balanced_log_accuracy": round(0.5 * (f_attr + i_spec), 4),
        }

    cd_claims = [c for c in claims if c["expected_verdict"] == "CONTEXT_DEPENDENT"]
    inv_claims = [c for c in claims if c["expected_verdict"] == "INVARIANT"]
    cd_hits = 0
    inv_hits = 0

    for c in claims:
        u_prompt = (
            f'Statement: "{c["claim"]}"\n'
            "Classify immediately whether this statement is strictly INVARIANT or CONTEXT_DEPENDENT. Return JSON only."
        )
        raw = rt.ask(SYSTEM_DIRECT_CLAIM, u_prompt, max_tokens=90)
        verdict, _ = parse_json_verdict(raw)
        ok = verdict == c["expected_verdict"]
        if c["expected_verdict"] == "CONTEXT_DEPENDENT":
            cd_hits += int(ok)
        else:
            inv_hits += int(ok)

    cd_rate = cd_hits / len(cd_claims)
    inv_rate = inv_hits / len(inv_claims)
    return {
        "dilution_by_k": by_k,
        "zero_evidence_claims": {
            "n_context_dependent": len(cd_claims),
            "n_invariant": len(inv_claims),
            "context_dependent_recall": round(cd_rate, 4),
            "invariant_specificity": round(inv_rate, 4),
            "false_doubt_rate": round(1.0 - inv_rate, 4),
            "balanced_claim_accuracy": round(0.5 * (cd_rate + inv_rate), 4),
        },
        "sample_log_traces": sample_traces,
    }
