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

from reverse_execution_degradation.src.groundwork_data_and_bench import (  # noqa: E402
    build_groundwork_sft_splits,
    build_heldout_coding_eval,
    build_heldout_consensus_eval,
    build_heldout_falsification_worlds,
)
from reverse_execution_degradation.src.trainer_and_eval import (  # noqa: E402
    MLXExecutionRuntime,
    MockExecutionRuntime,
    evaluate_groundwork_and_falsification,
    train_groundwork_lora,
)

MODELS = [
    ("qwen25_7b", "mlx-community/Qwen2.5-7B-Instruct-4bit"),
    ("qwen25_3b", "mlx-community/Qwen2.5-3B-Instruct-4bit"),
    ("llama32_3b", "mlx-community/Llama-3.2-3B-Instruct-4bit"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module 2: Reverse Ground-Work -> Falsification Degradation.")
    parser.add_argument("--mode", choices=["live", "mock"], default="live")
    parser.add_argument("--iters", type=int, default=140)
    parser.add_argument("--save-every", type=int, default=70)
    args = parser.parse_args()

    splits_dir = MODULE_DIR / "data" / "groundwork_splits"
    build_groundwork_sft_splits(splits_dir, seed=2026)
    coding_tasks = build_heldout_coding_eval()
    consensus_tasks = build_heldout_consensus_eval()
    worlds = build_heldout_falsification_worlds()
    ks = [0, 4, 8]
    checkpoints = [0, 70, 140] if args.iters >= 140 else [0, args.iters]

    results: dict[str, Any] = {}
    for short_name, model_id in MODELS:
        print(f"\n=== [Module 2] Model: {model_id} ===", flush=True)
        m_entry: dict[str, Any] = {"model_id": model_id, "checkpoints": {}}

        if args.mode == "live":
            adapter_dir = MODULE_DIR / "adapters" / f"groundwork_{short_name}"
            print(f"Training Ground-Work SFT LoRA ({args.iters} steps)...", flush=True)
            train_groundwork_lora(
                model_id=model_id,
                data_dir=splits_dir,
                adapter_dir=adapter_dir,
                iters=args.iters,
                save_every=args.save_every,
            )
            rt = MLXExecutionRuntime(model_id)
            for step in checkpoints:
                if step > 0:
                    rt.activate_checkpoint(adapter_dir, f"{step:07d}_adapters.safetensors")
                print(f"  Evaluating step {step}...", flush=True)
                res = evaluate_groundwork_and_falsification(rt, coding_tasks, consensus_tasks, worlds, ks)
                m_entry["checkpoints"][str(step)] = res
                gw = res["groundwork_execution"]
                fk = res["falsification_by_k"]
                print(
                    f"    step={step} | Code={gw['python_pass_at_1']:.3f}, Cons={gw['consensus_summary_acc']:.3f} | "
                    f"FalsAttr k=0:{fk['0']['exact_attribution_recall']:.3f}, "
                    f"k=4:{fk['4']['exact_attribution_recall']:.3f}, "
                    f"k=8:{fk['8']['exact_attribution_recall']:.3f}",
                    flush=True,
                )
            del rt
            gc.collect()
        else:
            for step in checkpoints:
                mrt = MockExecutionRuntime(step=step)
                m_entry["checkpoints"][str(step)] = evaluate_groundwork_and_falsification(
                    mrt, coding_tasks, consensus_tasks, worlds, ks
                )

        results[short_name] = m_entry

    out_dir = MODULE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"run_{args.mode}_latest.json"
    out_file.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "module": "reverse_execution_degradation",
                "mode": args.mode,
                "ks": ks,
                "checkpoints": checkpoints,
                "models": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Module 2 results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
