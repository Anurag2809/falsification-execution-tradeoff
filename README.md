# Training Small Language Models for Falsification: Zero-Shortcut Verification Traces, Execution Interference, and Adapter Gating

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24770845.svg)](https://doi.org/10.5281/zenodo.24770845)

**Author:** Shanmukha Anurag Sajja ([ORCID: 0009-0003-5822-8227](https://orcid.org/0009-0003-5822-8227))  
**Preprint (Master DOI):** https://doi.org/10.5281/zenodo.24770845 · **`v1.0.0` DOI:** https://doi.org/10.5281/zenodo.24770846  
**Paper PDF:** [`manuscript/main.pdf`](manuscript/main.pdf) · **Double-Blind PDF:** [`manuscript/main_anonymous.pdf`](manuscript/main_anonymous.pdf) · **Markdown:** [`manuscript/MANUSCRIPT.md`](manuscript/MANUSCRIPT.md)  
**Motivating Diagnostic Study:** [Epistemic Question Expansion in Small Language Models (`10.5281/zenodo.24664576`)](https://doi.org/10.5281/zenodo.24664576)

---

## Summary of Empirical Findings

Across four strictly isolated Apple Silicon MLX LoRA studies on `Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, and `Qwen2.5-7B-Instruct` (4-bit):

1. **Zero-Shortcut Sequential Verification Extrapolates $2\times$ Beyond Training Horizon:** Constructing strictly paired counterfactuals with zero marginal token-label mutual information ($I(w; v) = 0$) and supervising a compact `#i: match | SHIFT` row-scan trace ($k_{\text{train}} \le 12$) lifts zero-shot out-of-distribution (OOD) exact attribution at $k=24$ from **`0.0%` (`0/20`) to `100.0%` (`20/20`)** with **`100.0%` (`10/10`)** invariant specificity on both `Qwen2.5-3B` and `Llama-3.2-3B` (vs. `5.0%–45.0%` for single-pass JSON LoRA).
2. **Reverse Ground-Work SFT Erodes 3B Falsification:** Standard convergent execution SFT (Python synthesis + majority summaries) improves majority-summary compliance (`80% -> 100%` on `Qwen2.5-3B`; `25% -> 75%` on `Llama-3.2-3B`) while cutting $k=0$ OOD falsification attribution by **$4\times$ (`50.0% -> 12.5%`)** and **$2\times$ (`16.7% -> 8.3%`)**.
3. **Execution vs. Falsification Interference & Sub-3 ms Adapter Gating:** Pure falsification LoRA on `Llama-3.2-3B` lifts universality recall from `12.5%` to `100.0%` while dropping Python `pass@1` from **`79.2%` (`19/24`) to `45.8%` (`11/24`)**; `50/50` multi-task mixing regularizes `Llama-3.2-3B` (`75.0%` code, `95.8%` falsification, `100.0%` specificity) yet collapses zero-shift specificity on `Qwen2.5-3B` from **`100.0%` (`16/16`) to `6.2%` (`1/16`)** at 280 steps. Gating a single falsification LoRA on/off in **`2.53–2.74 ms`** preserves full base coding alongside `83.3%` and `100.0%` falsification recall.
4. **Paraphrased Science Logs & Symbolic Error Compounding:** On natural-language field logs ($N=32$ worlds), both exact-string rules (`!=`) and pairwise 3B neural-plus-OR-ledgers collapse to `0.0%` specificity by $k=8$ via false-positive compounding ($(1-\epsilon)^{k+1}$), whereas in-context OOD falsification LoRA reaches `82.5%` balanced accuracy at $k=8$ on `Qwen2.5-3B` and `100.0%` at $k=24$ on `Llama-3.2-3B`.

---

## Standalone Experimental Modules & Committed Raw Traces

| Module | Experiment | Saved Live JSON Trace |
| :--- | :--- | :--- |
| [`ood_falsification_transfer/`](ood_falsification_transfer/) | 4-regime OOD transfer & $2\times$ horizon extrapolation ($k \in \{0, 4, 8, 16, 24\}$, `Qwen2.5-3B` & `Llama-3.2-3B`) | [`run_live_latest.json`](ood_falsification_transfer/results/run_live_latest.json) |
| [`reverse_execution_degradation/`](reverse_execution_degradation/) | Reverse Ground-Work SFT trajectory ($t \in \{0, 70, 140\}$ across `Qwen2.5-7B`, `Qwen2.5-3B`, `Llama-3.2-3B`) | [`run_live_latest.json`](reverse_execution_degradation/results/run_live_latest.json) |
| [`pareto_interference_tradeoff/`](pareto_interference_tradeoff/) | 4-pillar interference frontier & sub-3 ms adapter gating (`Qwen2.5-3B` & `Llama-3.2-3B`) | [`run_live_latest.json`](pareto_interference_tradeoff/results/run_live_latest.json) |
| [`paraphrased_horizon_scaling/`](paraphrased_horizon_scaling/) | Paraphrased science field logs ($N=32$, $k \in \{0, 4, 8, 16, 24\}$) vs. symbolic OR-ledgers | [`run_live_latest.json`](paraphrased_horizon_scaling/results/run_live_latest.json) |

---

## Reproducing Tests, Figures, PDFs, and Live Runs

```bash
# Run zero-leakage & isolation tests, regenerate Figures 1-4 from saved JSON traces, and compile PDFs
./reproduce_all.sh

# Re-run live Apple Silicon MLX LoRA experiments from scratch
.venv/bin/python -u ood_falsification_transfer/run_experiment.py --mode live
.venv/bin/python -u reverse_execution_degradation/run_experiment.py --mode live
.venv/bin/python -u pareto_interference_tradeoff/run_experiment.py --mode live
.venv/bin/python -u paraphrased_horizon_scaling/run_experiment.py --mode live
```
