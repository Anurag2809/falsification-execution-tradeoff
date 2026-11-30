from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR.parent) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR.parent))

from pareto_interference_tradeoff.src.pareto_benchmarks_and_data import (  # noqa: E402
    build_four_pillar_eval,
    build_three_regime_datasets,
)
from pareto_interference_tradeoff.src.pareto_trainer_and_eval import (  # noqa: E402
    MLXHotSwapRuntime,
    MockParetoRuntime,
    evaluate_groundwork_pillars,
    evaluate_research_pillars,
    evaluate_single_regime,
    train_regime_lora,
)

MODELS = [
    ("qwen25_3b", "mlx-community/Qwen2.5-3B-Instruct-4bit"),
    ("llama32_3b", "mlx-community/Llama-3.2-3B-Instruct-4bit"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module 3: Pareto Interference vs Dual-LoRA Mode Switching.")
    parser.add_argument("--mode", choices=["live", "mock"], default="live")
    parser.add_argument("--iters", type=int, default=140)
    args = parser.parse_args()

    splits_root = MODULE_DIR / "data" / "regime_splits"
    split_dirs = build_three_regime_datasets(splits_root, seed=2026)
    suite = build_four_pillar_eval()

    all_models: dict[str, Any] = {}

    for short_name, model_id in MODELS:
        print(f"\n=== [Module 3] Model: {model_id} ===", flush=True)
        regimes_out: dict[str, Any] = {}

        if args.mode == "live":
            exec_dir = MODULE_DIR / "adapters" / f"{short_name}_execution_only"
            fals_dir = MODULE_DIR / "adapters" / f"{short_name}_falsification_only"
            mix_dir = MODULE_DIR / "adapters" / f"{short_name}_joint_mixed"

            print(f"  Training Execution-Only LoRA ({args.iters} steps)...", flush=True)
            train_regime_lora(model_id, split_dirs["execution_only"], exec_dir, iters=args.iters, save_every=70)

            print(f"  Training Falsification-Only LoRA ({args.iters} steps)...", flush=True)
            train_regime_lora(model_id, split_dirs["falsification_only"], fals_dir, iters=args.iters, save_every=70)

            # Train joint_mixed to 2 * iters (saving at iters and 2*iters) so we test BOTH equal total steps AND equal per-task steps!
            print(f"  Training Joint 50/50 Mixed LoRA ({args.iters * 2} steps, saving {args.iters} & {args.iters * 2})...", flush=True)
            train_regime_lora(model_id, split_dirs["joint_mixed"], mix_dir, iters=args.iters * 2, save_every=args.iters)

            rt = MLXHotSwapRuntime(model_id)

            print("  Evaluating [base]...", flush=True)
            regimes_out["base"] = evaluate_single_regime(rt, suite)

            for name, adir, wf in [
                ("execution_only", exec_dir, "adapters.safetensors"),
                ("falsification_only", fals_dir, "adapters.safetensors"),
                ("joint_mixed_equal_compute", mix_dir, f"{args.iters:07d}_adapters.safetensors"),
                ("joint_mixed_equal_exposure", mix_dir, "adapters.safetensors"),
            ]:
                swap_ms = rt.hot_swap_adapter(adir, wf)
                print(f"  Evaluating [{name}] (swap={swap_ms:.2f} ms)...", flush=True)
                res = evaluate_single_regime(rt, suite)
                res["adapter_swap_ms"] = round(swap_ms, 3)
                regimes_out[name] = res
                print(
                    f"    GW={res['groundwork']['groundwork_composite']:.3f} "
                    f"(Code={res['groundwork']['python_coding_pass_at_1']:.3f}, Maj={res['groundwork']['majority_consensus_acc']:.3f}) | "
                    f"RS={res['research']['research_composite']:.3f} "
                    f"(FalsAttr={res['research']['falsification_attr_recall']:.3f}, ZInv={res['research']['zero_shift_invariant_specificity']:.3f}, Probe={res['research']['probe_balanced_acc']:.3f})",
                    flush=True,
                )

            # Live Mode-Switched Dual-LoRA evaluation on the single in-memory base model
            swap_to_exec_ms = rt.hot_swap_adapter(exec_dir, "adapters.safetensors")
            gw_dual = evaluate_groundwork_pillars(rt, suite)
            swap_to_fals_ms = rt.hot_swap_adapter(fals_dir, "adapters.safetensors")
            rs_dual = evaluate_research_pillars(rt, suite)
            regimes_out["mode_switched_dual_lora"] = {
                "groundwork": gw_dual,
                "research": rs_dual,
                "paired_rule_obedience": round(
                    0.5 * (gw_dual["majority_consensus_acc"] + rs_dual["falsification_attr_recall"]), 4
                ),
                "overall_pareto_mean": round(
                    0.5 * (gw_dual["groundwork_composite"] + rs_dual["research_composite"]), 4
                ),
                "swap_to_execution_ms": round(swap_to_exec_ms, 3),
                "swap_to_falsification_ms": round(swap_to_fals_ms, 3),
            }
            print(
                f"  [mode_switched_dual_lora] Overall={regimes_out['mode_switched_dual_lora']['overall_pareto_mean']:.3f} "
                f"(swaps: {swap_to_exec_ms:.2f}ms / {swap_to_fals_ms:.2f}ms)",
                flush=True,
            )
            del rt
            gc.collect()
        else:
            for rname in [
                "base",
                "execution_only_200",
                "falsification_only_200",
                "joint_mixed_equal_compute_200",
                "mode_switched_dual_lora",
            ]:
                m_key = "execution_only" if "execution" in rname else ("falsification_only" if "falsification" in rname else rname)
                regimes_out[rname] = evaluate_single_regime(MockParetoRuntime(m_key), suite)

        all_models[short_name] = {"model_id": model_id, "regimes": regimes_out}

    out_dir = MODULE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"run_{args.mode}_latest.json"
    out_file.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "module": "pareto_interference_tradeoff",
                "mode": args.mode,
                "iters": args.iters,
                "models": all_models,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Module 3 results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
