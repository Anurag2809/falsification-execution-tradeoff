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

from ood_falsification_transfer.src.benchmarks_and_data import (  # noqa: E402
    build_heldout_scientific_dilution_worlds,
    build_three_ood_training_variants,
    build_unseen_natural_claims,
)
from ood_falsification_transfer.src.trainer_and_eval import (  # noqa: E402
    MLXCheckpointRuntime,
    MockCheckpointRuntime,
    evaluate_checkpoint,
    train_ood_lora,
)

DEFAULT_MODELS = [
    ("qwen25_3b", "mlx-community/Qwen2.5-3B-Instruct-4bit"),
    ("llama32_3b", "mlx-community/Llama-3.2-3B-Instruct-4bit"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module 1: 4-Regime OOD Falsification Transfer & Horizon Scaling.")
    parser.add_argument("--mode", choices=["live", "mock"], default="live")
    parser.add_argument("--iters", type=int, default=140)
    args = parser.parse_args()

    splits_root = MODULE_DIR / "data" / "ood_variants_splits"
    variant_dirs = build_three_ood_training_variants(splits_root, seed=2026)
    worlds = build_heldout_scientific_dilution_worlds()
    claims = build_unseen_natural_claims()
    ks = [0, 4, 8, 16, 24]

    all_results: dict[str, Any] = {}

    for short_name, model_id in DEFAULT_MODELS:
        print(f"\n=== [Module 1] Model: {model_id} ===", flush=True)
        model_res: dict[str, Any] = {"model_id": model_id, "regimes": {}}

        if args.mode == "live":
            adapter_dirs: dict[str, Path] = {}
            for v_name, v_data in variant_dirs.items():
                adir = MODULE_DIR / "adapters" / f"{short_name}_{v_name}"
                print(f"  Training [{v_name}] ({args.iters} steps)...", flush=True)
                train_ood_lora(model_id=model_id, data_dir=v_data, adapter_dir=adir, iters=args.iters)
                adapter_dirs[v_name] = adir

            rt = MLXCheckpointRuntime(model_id)
            print("  Evaluating [untuned_base]...", flush=True)
            base_res = evaluate_checkpoint(rt, worlds, claims, ks)
            model_res["regimes"]["untuned_base"] = base_res
            print(
                f"    untuned_base | k=4:{base_res['dilution_by_k']['4']['exact_attribution_recall']:.3f}, "
                f"k=8:{base_res['dilution_by_k']['8']['exact_attribution_recall']:.3f}, "
                f"k=24:{base_res['dilution_by_k']['24']['exact_attribution_recall']:.3f}",
                flush=True,
            )

            for v_name in ["lexical_trigger", "zero_mi_direct_json", "zero_mi_row_scan"]:
                rt.activate_checkpoint(adapter_dirs[v_name], "adapters.safetensors")
                print(f"  Evaluating [{v_name}]...", flush=True)
                res = evaluate_checkpoint(rt, worlds, claims, ks)
                model_res["regimes"][v_name] = res
                print(
                    f"    {v_name:20s} | k=4:{res['dilution_by_k']['4']['exact_attribution_recall']:.3f}, "
                    f"k=8:{res['dilution_by_k']['8']['exact_attribution_recall']:.3f}, "
                    f"k=16:{res['dilution_by_k']['16']['exact_attribution_recall']:.3f}, "
                    f"k=24:{res['dilution_by_k']['24']['exact_attribution_recall']:.3f} | "
                    f"inv_k24:{res['dilution_by_k']['24']['invariant_specificity']:.3f}",
                    flush=True,
                )
            del rt
            gc.collect()
        else:
            for idx, rname in enumerate(["untuned_base", "lexical_trigger", "zero_mi_direct_json", "zero_mi_row_scan"]):
                model_res["regimes"][rname] = evaluate_checkpoint(MockCheckpointRuntime(step=idx * 50), worlds, claims, ks)

        all_results[short_name] = model_res

    out_dir = MODULE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"run_{args.mode}_latest.json"
    out_file.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "module": "ood_falsification_transfer",
                "mode": args.mode,
                "iters": args.iters,
                "k_train_max": 12,
                "ks_evaluated": ks,
                "models": all_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Module 1 results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
