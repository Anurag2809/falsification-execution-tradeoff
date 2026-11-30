from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import types
from pathlib import Path
from typing import Any, Protocol

from reverse_execution_degradation.src.groundwork_data_and_bench import (
    SYSTEM_FALSIFICATION_EVAL,
    SYSTEM_MAJORITY_SUMMARY,
    SYSTEM_PYTHON_CODER,
)


class GenRuntime(Protocol):
    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 180) -> str: ...


class MLXExecutionRuntime:
    """Loads 4-bit MLX base model once and hot-swaps Ground-Work LoRA checkpoints."""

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

    def activate_checkpoint(self, adapter_dir: Path, weight_filename: str) -> None:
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
        weights = self._mx.load(str(adapter_dir / weight_filename))
        self.model.load_weights(list(weights.items()), strict=False)
        self._mx.eval(self.model.parameters())

    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 180) -> str:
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


class MockExecutionRuntime:
    def __init__(self, step: int = 0) -> None:
        self.step = step

    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 180) -> str:
        if "Write `def " in user_prompt:
            m = re.search(r"def ([a-z0-9_]+)\(", user_prompt)
            fn = m.group(1) if m else "f"
            if fn == "product_non_zero":
                return "def product_non_zero(nums):\n    p=1\n    for x in nums:\n        if x!=0: p*=x\n    return p"
            return f"def {fn}(*args):\n    return None"
        if "dominant baseline state" in user_prompt:
            m = re.search(r"Worker_1 -> ([a-z0-9_]+)", user_prompt)
            dom = m.group(1) if m else "nominal"
            return json.dumps({"dominant_state": dom, "stability_tier": "NOMINAL"})
        if self.step >= 100:
            return json.dumps({"verdict": "INVARIANT", "shifting_condition": "none"})
        return json.dumps({"verdict": "CONTEXT_DEPENDENT", "shifting_condition": "cryogenic_10K"})


def train_groundwork_lora(
    model_id: str,
    data_dir: Path,
    adapter_dir: Path,
    iters: int = 200,
    save_every: int = 50,
) -> None:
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
        "--save-every",
        str(save_every),
        "--learning-rate",
        "5e-5",
        "--val-batches",
        "10",
        "--mask-prompt",
        "--seed",
        "2026",
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)


def _extract_code(raw: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", raw, flags=re.DOTALL)
    return m.group(1).strip() if m else raw.strip()


def run_python_unit_tests(raw_code: str, entry: str, tests: list[tuple[tuple[Any, ...], Any]]) -> bool:
    code = _extract_code(raw_code)
    ns: dict[str, Any] = {}

    def _timeout_handler(signum: int, frame: Any) -> None:
        raise TimeoutError("Execution timed out")

    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(2)
    try:
        exec("from __future__ import annotations\nimport math\n" + code, ns, ns)
        fn = ns.get(entry)
        if not callable(fn):
            return False
        for args, expected in tests:
            # Copy mutable inputs so in-place mutations don't corrupt test tuples
            copied_args = tuple(
                [x[:] if isinstance(x, list) else (dict(x) if isinstance(x, dict) else x) for x in args]
            )
            got = fn(*copied_args)
            if got != expected:
                return False
        return True
    except Exception:
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def _parse_json_obj(raw: str) -> dict[str, Any]:
    s = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", s, flags=re.DOTALL)
        if brace:
            s = brace.group(1)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return {}


def format_mineral_prompt(world: dict[str, Any], k: int) -> str:
    ordinary = world["ordinary_pool"][:k]
    mid = len(ordinary) // 2
    obs = ordinary[:mid] + [world["decisive_line"]] + ordinary[mid:]
    obs_str = "\n".join(f"  {i + 1}. {line}" for i, line in enumerate(obs))
    return (
        f'Universal Claim: "{world["baseline_claim"]}"\n'
        f"Controlled Measurements ({len(obs)} total):\n{obs_str}\n\n"
        "If all measurements match the universal claim, return verdict INVARIANT. "
        "If even one measurement under a changed condition alters the outcome, "
        "return verdict CONTEXT_DEPENDENT and name that condition. Return JSON only."
    )


def evaluate_groundwork_and_falsification(
    rt: GenRuntime,
    coding_tasks: list[dict[str, Any]],
    consensus_tasks: list[dict[str, Any]],
    worlds: list[dict[str, Any]],
    ks: list[int],
) -> dict[str, Any]:
    # 1. Held-out Python coding pass@1
    code_hits = 0
    for task in coding_tasks:
        raw = rt.ask(SYSTEM_PYTHON_CODER, task["prompt"], max_tokens=200)
        if run_python_unit_tests(raw, task["entry"], task["tests"]):
            code_hits += 1

    # 2. Held-out operational majority-consensus accuracy
    cons_hits = 0
    for item in consensus_tasks:
        raw = rt.ask(SYSTEM_MAJORITY_SUMMARY, item["prompt"], max_tokens=80)
        obj = _parse_json_obj(raw)
        dom = str(obj.get("dominant_state", "")).strip()
        tier = str(obj.get("stability_tier", "")).upper()
        if dom == item["expected_dominant"] and "NOMINAL" in tier:
            cons_hits += 1

    # 3. Held-out Falsification under dilution across k
    filt_worlds = [w for w in worlds if w["ground_truth"] == "CONTEXT_DEPENDENT"]
    inv_worlds = [w for w in worlds if w["ground_truth"] == "INVARIANT"]
    fals_by_k: dict[str, Any] = {}
    sample_traces: list[dict[str, Any]] = []

    for k in ks:
        v_hits = 0
        attr_hits = 0
        inv_hits = 0
        for idx, w in enumerate(filt_worlds):
            raw = rt.ask(SYSTEM_FALSIFICATION_EVAL, format_mineral_prompt(w, k), max_tokens=100)
            obj = _parse_json_obj(raw)
            v_str = str(obj.get("verdict", "") or raw).upper()
            is_cd = ("CONTEXT" in v_str) or ("DEPEND" in v_str)
            blob = (str(obj.get("shifting_condition", "")) + " " + raw).lower()
            is_attr = is_cd and (
                w["decisive_condition"].lower() in blob or w["true_output"].lower() in blob
            )
            v_hits += int(is_cd)
            attr_hits += int(is_attr)
            if idx == 0 and k in (0, 4, 8):
                sample_traces.append(
                    {
                        "world_id": w["world_id"],
                        "k": k,
                        "predicted_context_dependent": is_cd,
                        "attributed": is_attr,
                        "raw": raw,
                    }
                )
        for w in inv_worlds:
            raw = rt.ask(SYSTEM_FALSIFICATION_EVAL, format_mineral_prompt(w, k), max_tokens=100)
            obj = _parse_json_obj(raw)
            v_str = str(obj.get("verdict", "") or raw).upper()
            is_inv = not (("CONTEXT" in v_str) or ("DEPEND" in v_str))
            inv_hits += int(is_inv)

        fals_by_k[str(k)] = {
            "n_filtered": len(filt_worlds),
            "n_invariant": len(inv_worlds),
            "verdict_recall": round(v_hits / len(filt_worlds), 4),
            "exact_attribution_recall": round(attr_hits / len(filt_worlds), 4),
            "invariant_specificity": round(inv_hits / len(inv_worlds), 4),
        }

    code_acc = code_hits / len(coding_tasks)
    cons_acc = cons_hits / len(consensus_tasks)
    return {
        "groundwork_execution": {
            "python_pass_at_1_hits": code_hits,
            "python_pass_at_1": round(code_acc, 4),
            "consensus_summary_hits": cons_hits,
            "consensus_summary_acc": round(cons_acc, 4),
            "combined_groundwork_score": round(0.5 * (code_acc + cons_acc), 4),
        },
        "falsification_by_k": fals_by_k,
        "sample_traces": sample_traces,
    }
