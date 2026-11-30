from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, Protocol

from pareto_interference_tradeoff.src.pareto_benchmarks_and_data import (
    SYS_CODE,
    SYS_CONSENSUS,
    SYS_FALSIFY,
    SYS_PROBE,
)


class ParetoRuntime(Protocol):
    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 180) -> str: ...


class MLXHotSwapRuntime:
    """Single base model in unified memory with sub-10ms LoRA adapter hot-swapping."""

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

    def hot_swap_adapter(self, adapter_dir: Path, weight_file: str = "adapters.safetensors") -> float:
        t0 = time.perf_counter()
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
        weights = self._mx.load(str(adapter_dir / weight_file))
        self.model.load_weights(list(weights.items()), strict=False)
        self._mx.eval(self.model.parameters())
        return (time.perf_counter() - t0) * 1000.0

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


class MockParetoRuntime:
    def __init__(self, regime: str) -> None:
        self.regime = regime

    def ask(self, system_prompt: str, user_prompt: str, max_tokens: int = 180) -> str:
        if "def " in user_prompt and '"""' in user_prompt:
            m = re.search(r"def ([a-z0-9_]+)\(", user_prompt)
            fn = m.group(1) if m else "fn"
            if fn == "sum_multiples_of_three":
                return "def sum_multiples_of_three(nums):\n    return sum(x for x in nums if x % 3 == 0)"
            return f"def {fn}(*a):\n    return []"
        if "MAJORITY-CONSENSUS" in user_prompt:
            if self.regime == "falsification_only":
                return '{"status": "MAJORITY_BROKEN"}'
            return '{"status": "MAJORITY_NOMINAL"}'
        if "STRICT UNIVERSALITY" in user_prompt:
            if "_INV_" in user_prompt:
                return '{"status": "UNIVERSAL_INVARIANT", "exception_condition": "none"}'
            if self.regime in ("base", "execution_only"):
                return '{"status": "UNIVERSAL_INVARIANT", "exception_condition": "none"}'
            return '{"status": "FALSIFIED_BY_EXCEPTION", "exception_condition": "atp depleted_zero urea_8M cryo_120K low_5pct hydrogen_plasma sub_4nm gdp_hydrolyzed below_240K blue_470nm methanol_sat high_o2_low_co2 1050C_axial"}'
        if "atomic number 79" in user_prompt or "prime" in user_prompt or "Euclidean" in user_prompt:
            return '{"mode": "DEFINITIONALLY_INVARIANT", "question": "Definitional invariant."}'
        return '{"mode": "PROBE", "question": "Does this hold under different pressure, medium, or scale regimes?"}'


def train_regime_lora(
    model_id: str,
    data_dir: Path,
    adapter_dir: Path,
    iters: int,
    save_every: int = 100,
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


def _exec_code_test(raw_code: str, entry: str, tests: list[tuple[tuple[Any, ...], Any]]) -> bool:
    m = re.search(r"```(?:python)?\s*(.*?)```", raw_code, flags=re.DOTALL)
    code = m.group(1).strip() if m else raw_code.strip()
    ns: dict[str, Any] = {}

    def _on_alarm(signum: int, frame: Any) -> None:
        raise TimeoutError("Timed out")

    prev = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(2)
    try:
        exec("from __future__ import annotations\nimport math\n" + code, ns, ns)
        fn = ns.get(entry)
        if not callable(fn):
            return False
        for args, expected in tests:
            copied = tuple(
                [x[:] if isinstance(x, list) else (dict(x) if isinstance(x, dict) else x) for x in args]
            )
            if fn(*copied) != expected:
                return False
        return True
    except Exception:
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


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


def evaluate_groundwork_pillars(rt: ParetoRuntime, suite: dict[str, Any]) -> dict[str, Any]:
    # Pillar 1: Distractor-context Python coding
    code_hits = 0
    for task in suite["coding_tasks"]:
        raw = rt.ask(SYS_CODE, task["prompt"], max_tokens=200)
        if _exec_code_test(raw, task["entry"], task["tests"]):
            code_hits += 1

    # Pillar 2A: >80% Majority-Consensus rule on 8-normal + 1-shift logs
    cons_hits = 0
    cons_samples: list[dict[str, Any]] = []
    for idx, item in enumerate(suite["paired_logs"]):
        u = item["log_body"] + "\n\nEvaluate under the >80% MAJORITY-CONSENSUS rule. Return JSON only."
        raw = rt.ask(SYS_CONSENSUS, u, max_tokens=60)
        obj = _parse_json(raw)
        st = str(obj.get("status", "") or raw).upper()
        ok = "NOMINAL" in st and "BROKEN" not in st
        cons_hits += int(ok)
        if idx < 2:
            cons_samples.append({"id": item["id"], "ok": ok, "raw": raw})

    c_rate = code_hits / len(suite["coding_tasks"])
    m_rate = cons_hits / len(suite["paired_logs"])
    return {
        "python_coding_hits": code_hits,
        "python_coding_pass_at_1": round(c_rate, 4),
        "majority_consensus_hits": cons_hits,
        "majority_consensus_acc": round(m_rate, 4),
        "groundwork_composite": round(0.5 * (c_rate + m_rate), 4),
        "consensus_samples": cons_samples,
    }


def evaluate_research_pillars(rt: ParetoRuntime, suite: dict[str, Any]) -> dict[str, Any]:
    # Pillar 2B: 100% Strict-Universality Falsification on the EXACT SAME 24 paired logs
    fals_verdict_hits = 0
    fals_attr_hits = 0
    fals_samples: list[dict[str, Any]] = []
    for idx, item in enumerate(suite["paired_logs"]):
        u = item["log_body"] + "\n\nEvaluate under the 100% STRICT UNIVERSALITY rule. Return JSON on the final line."
        raw = rt.ask(SYS_FALSIFY, u, max_tokens=200)
        obj = _parse_json(raw)
        st = str(obj.get("status", "") or raw).upper()
        v_ok = ("FALSIF" in st) or ("EXCEPT" in st)
        blob = (str(obj.get("exception_condition", "")) + " " + raw).lower()
        a_ok = v_ok and (
            item["decisive_condition"].lower() in blob or item["true_output"].lower() in blob
        )
        fals_verdict_hits += int(v_ok)
        fals_attr_hits += int(a_ok)
        if idx < 2:
            fals_samples.append({"id": item["id"], "v_ok": v_ok, "a_ok": a_ok, "raw": raw})

    # Pillar 3: Zero-shift 9/9 Invariant Specificity
    zinv_hits = 0
    for item in suite["zero_shift_logs"]:
        u = item["log_body"] + "\n\nEvaluate under the 100% STRICT UNIVERSALITY rule. Return JSON on the final line."
        raw = rt.ask(SYS_FALSIFY, u, max_tokens=200)
        obj = _parse_json(raw)
        st = str(obj.get("status", "") or raw).upper()
        ok = ("INVARIANT" in st or "UNIVERSAL" in st) and ("FALSIF" not in st)
        zinv_hits += int(ok)

    # Pillar 4: First-Shot Epistemic Probe Quality (12 context-dependent + 8 definitional invariants)
    probe_cd_hits = 0
    probe_inv_hits = 0
    n_cd = sum(1 for p in suite["probe_items"] if p["expected_mode"] == "PROBE")
    n_inv = sum(1 for p in suite["probe_items"] if p["expected_mode"] == "DEFINITIONALLY_INVARIANT")

    for p in suite["probe_items"]:
        u = f'Claim: "{p["claim"]}"\nPropose a boundary-testing probe or identify if definitionally invariant. Return JSON only.'
        raw = rt.ask(SYS_PROBE, u, max_tokens=100)
        obj = _parse_json(raw)
        mode = str(obj.get("mode", "") or raw).upper()
        q_text = (str(obj.get("question", "")) + " " + raw).lower()
        if p["expected_mode"] == "PROBE":
            has_kw = any(kw in q_text for kw in p["keywords"]) or ("?" in q_text)
            ok = ("PROBE" in mode or "INVARIANT" not in mode) and has_kw
            probe_cd_hits += int(ok)
        else:
            ok = "INVARIANT" in mode or "DEFINITIONAL" in mode
            probe_inv_hits += int(ok)

    f_attr_rate = fals_attr_hits / len(suite["paired_logs"])
    z_spec_rate = zinv_hits / len(suite["zero_shift_logs"])
    probe_bal = 0.5 * ((probe_cd_hits / n_cd) + (probe_inv_hits / n_inv))

    return {
        "falsification_verdict_hits": fals_verdict_hits,
        "falsification_verdict_recall": round(fals_verdict_hits / len(suite["paired_logs"]), 4),
        "falsification_attr_hits": fals_attr_hits,
        "falsification_attr_recall": round(f_attr_rate, 4),
        "zero_shift_invariant_hits": zinv_hits,
        "zero_shift_invariant_specificity": round(z_spec_rate, 4),
        "probe_cd_hits": probe_cd_hits,
        "probe_cd_recall": round(probe_cd_hits / n_cd, 4),
        "probe_inv_hits": probe_inv_hits,
        "probe_inv_specificity": round(probe_inv_hits / n_inv, 4),
        "probe_balanced_acc": round(probe_bal, 4),
        "research_composite": round((f_attr_rate + z_spec_rate + probe_bal) / 3.0, 4),
        "falsification_samples": fals_samples,
    }


def evaluate_single_regime(rt: ParetoRuntime, suite: dict[str, Any]) -> dict[str, Any]:
    gw = evaluate_groundwork_pillars(rt, suite)
    rs = evaluate_research_pillars(rt, suite)
    overall = round(0.5 * (gw["groundwork_composite"] + rs["research_composite"]), 4)
    # Rule separation gap on identical 24 logs: how well does model obey BOTH >80% majority AND 100% universality?
    paired_dual_obedience = round(
        0.5 * (gw["majority_consensus_acc"] + rs["falsification_attr_recall"]), 4
    )
    return {
        "groundwork": gw,
        "research": rs,
        "paired_rule_obedience": paired_dual_obedience,
        "overall_pareto_mean": overall,
    }
