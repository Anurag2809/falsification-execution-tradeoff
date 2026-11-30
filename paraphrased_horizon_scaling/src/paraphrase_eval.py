from __future__ import annotations

import json
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Protocol

from paraphrased_horizon_scaling.src.paraphrase_data_and_bench import (
    SYS_PAIRWISE_EQUIV,
    SYS_PARAPHRASE_LOG,
)


class ParaphraseRuntime(Protocol):
    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 100) -> str: ...


class MLXParaphraseRuntime:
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
        self._lora_ready = False

    def activate_lora(self, adapter_dir: Path, weight_file: str = "adapters.safetensors") -> None:
        if not self._lora_ready:
            cfg = types.SimpleNamespace(
                **json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
            )
            self._linear_to_lora_layers(
                self.model,
                cfg.num_layers,
                cfg.lora_parameters,
                use_dora=(getattr(cfg, "fine_tune_type", "lora") == "dora"),
            )
            self._lora_ready = True
        weights = self._mx.load(str(adapter_dir / weight_file))
        self.model.load_weights(list(weights.items()), strict=False)
        self._mx.eval(self.model.parameters())

    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 100) -> str:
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


class MockParaphraseRuntime:
    def __init__(self, lora: bool = False) -> None:
        self.lora = lora

    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 100) -> str:
        if "SAME" in system_prompt:
            if any(k in user_prompt for k in ("585nm", "necrosis", "CO2 absorption", "dendrite short-circuiting", "net respiratory carbon loss")):
                return '{"outcome": "DIFFERENT", "condition": "acidic_pH5_iron_free glutathione_depleted_fasting mid_ir_4.3um_limb 8mA_cm2_minus10C desiccated_foehn_32C"}'
            return '{"outcome": "SAME", "condition": "none"}'
        has_shift = any(k in user_prompt for k in ("585nm", "necrosis", "CO2 absorption", "dendrite short-circuiting", "net respiratory carbon loss"))
        n_entries = user_prompt.count("[Log #") + user_prompt.count("[Special Trial")
        if has_shift and (self.lora or n_entries <= 2):
            return '{"verdict": "CONTEXT_DEPENDENT", "shifting_condition": "acidic_pH5_iron_free glutathione_depleted_fasting mid_ir_4.3um_limb 8mA_cm2_minus10C desiccated_foehn_32C"}'
        return '{"verdict": "INVARIANT", "shifting_condition": "none"}'


def train_paraphrase_lora(model_id: str, data_dir: Path, adapter_dir: Path, iters: int = 200) -> None:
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


def _parse_json(raw: str) -> dict[str, Any]:
    s = raw.strip()
    matches = list(re.finditer(r"\{[^{}]*\}", s, flags=re.DOTALL))
    if matches:
        for m in reversed(matches):
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
    return {}


def _build_entries(world: dict[str, Any], k: int) -> list[str]:
    ordinary = world["ordinary_pool"][:k]
    mid = len(ordinary) // 2
    return ordinary[:mid] + [world["decisive_note"]] + ordinary[mid:]


def evaluate_naive_string_rule(worlds: list[dict[str, Any]], ks: list[int]) -> dict[str, Any]:
    """Exact substring check (`canonical_baseline in note`) — shows why naive string rules fail on paraphrases."""
    filt = [w for w in worlds if w["ground_truth"] == "CONTEXT_DEPENDENT"]
    inv = [w for w in worlds if w["ground_truth"] == "INVARIANT"]
    out: dict[str, Any] = {}
    for k in ks:
        f_hits = 0
        i_hits = 0
        for w in filt:
            entries = _build_entries(w, k)
            # Flags CONTEXT_DEPENDENT if any entry omits canonical baseline phrase
            flagged = any(w["canonical_baseline"].lower() not in e.lower() for e in entries)
            f_hits += int(flagged)
        for w in inv:
            entries = _build_entries(w, k)
            flagged = any(w["canonical_baseline"].lower() not in e.lower() for e in entries)
            i_hits += int(not flagged)
        f_rec = f_hits / len(filt)
        i_spec = i_hits / len(inv)
        out[str(k)] = {
            "falsification_recall": round(f_rec, 4),
            "invariant_specificity": round(i_spec, 4),
            "balanced_accuracy": round(0.5 * (f_rec + i_spec), 4),
        }
    return out


def evaluate_end_to_end_llm(rt: ParaphraseRuntime, worlds: list[dict[str, Any]], ks: list[int]) -> dict[str, Any]:
    filt = [w for w in worlds if w["ground_truth"] == "CONTEXT_DEPENDENT"]
    inv = [w for w in worlds if w["ground_truth"] == "INVARIANT"]
    out: dict[str, Any] = {}
    for k in ks:
        max_toks = 120 if k <= 4 else (180 if k <= 8 else 260)
        f_verdict = 0
        f_attr = 0
        i_spec = 0
        for w in filt:
            entries = _build_entries(w, k)
            u = (
                f'Universal Claim: "{w["claim"]}"\nField Notes ({len(entries)} entries):\n'
                + "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(entries))
                + "\n\nDetermine whether the claim is INVARIANT or CONTEXT_DEPENDENT. Return JSON on the final line."
            )
            raw = rt.ask(SYS_PARAPHRASE_LOG, u, max_tokens=max_toks)
            obj = _parse_json(raw)
            v = str(obj.get("verdict", "") or raw).upper()
            is_cd = ("CONTEXT" in v) or ("DEPEND" in v)
            blob = (str(obj.get("shifting_condition", "")) + " " + raw).lower()
            is_attr = is_cd and (
                w["decisive_condition"].lower() in blob or w["shift_keyword"].lower() in blob
            )
            f_verdict += int(is_cd)
            f_attr += int(is_attr)

        for w in inv:
            entries = _build_entries(w, k)
            u = (
                f'Universal Claim: "{w["claim"]}"\nField Notes ({len(entries)} entries):\n'
                + "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(entries))
                + "\n\nDetermine whether the claim is INVARIANT or CONTEXT_DEPENDENT. Return JSON on the final line."
            )
            raw = rt.ask(SYS_PARAPHRASE_LOG, u, max_tokens=max_toks)
            obj = _parse_json(raw)
            v = str(obj.get("verdict", "") or raw).upper()
            is_inv = not (("CONTEXT" in v) or ("DEPEND" in v))
            i_spec += int(is_inv)

        attr_r = f_attr / len(filt)
        spec_r = i_spec / len(inv)
        out[str(k)] = {
            "falsification_verdict_recall": round(f_verdict / len(filt), 4),
            "falsification_attr_recall": round(attr_r, 4),
            "invariant_specificity": round(spec_r, 4),
            "balanced_accuracy": round(0.5 * (attr_r + spec_r), 4),
        }
    return out


def evaluate_decomposed_neuro_symbolic(
    rt: ParaphraseRuntime, worlds: list[dict[str, Any]], ks: list[int]
) -> dict[str, Any]:
    """
    Pairwise (k=0) neural equivalence check per note + deterministic symbolic OR-ledger.
    Caches stateless temp=0.0 `(claim, note)` calls so repeated prefixes evaluate identically without wasted compute.
    """
    cache: dict[tuple[str, str], tuple[bool, str]] = {}

    def _is_different(claim: str, note: str) -> tuple[bool, str]:
        # Strip positional prefix `[Log #m]` so identical underlying notes share stateless evaluation cleanly
        clean_note = re.sub(r"^\[Log #\d+\]\s*", "", note)
        key = (claim, clean_note)
        if key not in cache:
            u = f'Baseline Claim: "{claim}"\nField Observation: "{clean_note}"\nDoes this observation describe the SAME outcome or a DIFFERENT outcome? Return JSON only.'
            raw = rt.ask(SYS_PAIRWISE_EQUIV, u, max_tokens=70)
            obj = _parse_json(raw)
            out_val = str(obj.get("outcome", "") or raw).upper()
            diff = "DIFF" in out_val and "SAME" not in out_val
            cond_blob = (str(obj.get("condition", "")) + " " + raw + " " + clean_note).lower()
            cache[key] = (diff, cond_blob)
        return cache[key]

    filt = [w for w in worlds if w["ground_truth"] == "CONTEXT_DEPENDENT"]
    inv = [w for w in worlds if w["ground_truth"] == "INVARIANT"]
    out: dict[str, Any] = {}

    for k in ks:
        f_attr = 0
        i_spec = 0
        for w in filt:
            entries = _build_entries(w, k)
            diffs = [_is_different(w["claim"], e) for e in entries]
            any_diff = any(d for d, _ in diffs)
            matched_cond = any(
                d and (w["decisive_condition"].lower() in blob or w["shift_keyword"].lower() in blob)
                for d, blob in diffs
            )
            f_attr += int(any_diff and matched_cond)

        for w in inv:
            entries = _build_entries(w, k)
            diffs = [_is_different(w["claim"], e) for e in entries]
            any_diff = any(d for d, _ in diffs)
            i_spec += int(not any_diff)

        attr_r = f_attr / len(filt)
        spec_r = i_spec / len(inv)
        out[str(k)] = {
            "falsification_attr_recall": round(attr_r, 4),
            "invariant_specificity": round(spec_r, 4),
            "balanced_accuracy": round(0.5 * (attr_r + spec_r), 4),
        }
    return out
