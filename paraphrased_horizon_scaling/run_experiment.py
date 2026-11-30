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

from paraphrased_horizon_scaling.src.paraphrase_data_and_bench import (  # noqa: E402
    build_paraphrased_devops_splits,
    build_paraphrased_science_eval,
)
from paraphrased_horizon_scaling.src.paraphrase_eval import (  # noqa: E402
    MLXParaphraseRuntime,
    MockParaphraseRuntime,
    evaluate_decomposed_neuro_symbolic,
    evaluate_end_to_end_llm,
    evaluate_naive_string_rule,
    train_paraphrase_lora,
)

MODELS = [
    ("qwen25_3b", "mlx-community/Qwen2.5-3B-Instruct-4bit"),
    ("llama32_3b", "mlx-community/Llama-3.2-3B-Instruct-4bit"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Module 4: Paraphrased Logs & Horizon Scaling.")
    parser.add_argument("--mode", choices=["live", "mock"], default="live")
    parser.add_argument("--iters", type=int, default=140)
    args = parser.parse_args()

    splits_dir = MODULE_DIR / "data" / "devops_paraphrase_splits"
    build_paraphrased_devops_splits(splits_dir, seed=2026)
    worlds = build_paraphrased_science_eval()
    ks = [0, 4, 8, 16, 24]

    naive_res = evaluate_naive_string_rule(worlds, ks)
    print("Naive Exact-String Rule:", json.dumps(naive_res), flush=True)

    model_results: dict[str, Any] = {}
    for short_name, model_id in MODELS:
        print(f"\n=== [Module 4] Model: {model_id} ===", flush=True)
        if args.mode == "live":
            adapter_dir = MODULE_DIR / "adapters" / f"paraphrase_{short_name}"
            print(f"  Training OOD DevOps Paraphrase-Falsification LoRA ({args.iters} steps)...", flush=True)
            train_paraphrase_lora(model_id, splits_dir, adapter_dir, iters=args.iters)

            rt = MLXParaphraseRuntime(model_id)
            print("  Evaluating Untuned Base LLM end-to-end...", flush=True)
            base_e2e = evaluate_end_to_end_llm(rt, worlds, ks)
            print("  Evaluating Decomposed Pairwise Base LLM + Symbolic OR-Ledger...", flush=True)
            base_decomp = evaluate_decomposed_neuro_symbolic(rt, worlds, ks)

            rt.activate_lora(adapter_dir)
            print("  Evaluating Trained OOD Falsification LoRA end-to-end...", flush=True)
            lora_e2e = evaluate_end_to_end_llm(rt, worlds, ks)
            print("  Evaluating Decomposed Pairwise LoRA + Symbolic OR-Ledger...", flush=True)
            lora_decomp = evaluate_decomposed_neuro_symbolic(rt, worlds, ks)

            for k_str in ["0", "8", "24"]:
                print(
                    f"    k={k_str:>2s} | BaseE2E bal={base_e2e[k_str]['balanced_accuracy']:.3f} | "
                    f"LoRAE2E bal={lora_e2e[k_str]['balanced_accuracy']:.3f} | "
                    f"DecompLedger(Base) bal={base_decomp[k_str]['balanced_accuracy']:.3f} | "
                    f"DecompLedger(LoRA) bal={lora_decomp[k_str]['balanced_accuracy']:.3f}",
                    flush=True,
                )
            del rt
            gc.collect()
        else:
            base_e2e = evaluate_end_to_end_llm(MockParaphraseRuntime(lora=False), worlds, ks)
            base_decomp = evaluate_decomposed_neuro_symbolic(MockParaphraseRuntime(lora=False), worlds, ks)
            lora_e2e = evaluate_end_to_end_llm(MockParaphraseRuntime(lora=True), worlds, ks)
            lora_decomp = evaluate_decomposed_neuro_symbolic(MockParaphraseRuntime(lora=True), worlds, ks)

        model_results[short_name] = {
            "model_id": model_id,
            "untuned_base_e2e": base_e2e,
            "ood_falsification_lora_e2e": lora_e2e,
            "decomposed_base_plus_ledger": base_decomp,
            "decomposed_lora_plus_ledger": lora_decomp,
        }

    out_dir = MODULE_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"run_{args.mode}_latest.json"
    out_file.write_text(
        json.dumps(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "module": "paraphrased_horizon_scaling",
                "mode": args.mode,
                "ks": ks,
                "naive_symbolic_string_rule": naive_res,
                "models": model_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved Module 4 results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
