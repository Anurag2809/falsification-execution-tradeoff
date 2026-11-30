# Training Small Language Models for Falsification: Zero-Shortcut Verification Traces, Execution Interference, and Adapter Gating

**Author:** Shanmukha Anurag Sajja  
**Affiliation:** Independent Researcher  
**Contact:** `anuragsajja28@gmail.com` · [ORCID: 0009-0003-5822-8227](https://orcid.org/0009-0003-5822-8227)  
**Code, Prompts & Raw Traces:** https://github.com/Anurag2809/falsification-execution-tradeoff

---

## Abstract

Small language models routinely exhibit *counterfactual dilution*: when testing a universal claim, a single observation that contradicts the baseline assumption is overridden as surrounding baseline-consistent observations accumulate. Existing agent frameworks work around this bottleneck externally via statistical wrappers or task ledgers, leaving open whether falsification sensitivity can be trained directly into model weights—and whether doing so conflicts with everyday *convergent execution* (deterministic coding and majority-pattern summarization). Across four controlled Low-Rank Adaptation (LoRA) studies on `Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, and `Qwen2.5-7B-Instruct` (4-bit), we establish four findings:

1. **Zero-Shortcut Sequential Verification Breaks the Dilution Wall Out-of-Distribution:** Standard fine-tuning with domain-specific triggers or single-pass JSON labels plateaus at `5.0%–45.0%` out-of-distribution (OOD) recall at $k=24$ ordinary readings. Constructing strictly paired counterfactuals with zero marginal token-label mutual information ($I(\text{token}; y) = 0$) and supervising a compact row-by-row `#i: match | SHIFT` trace ($k_{\text{train}} \le 12$) lifts zero-shot OOD exact attribution at $k=24$ ($2\times$ length extrapolation) from **`0.0%` (`0/20`) to `100.0%` (`20/20`)** with **`100.0%` (`10/10`)** invariant specificity on **both** `Qwen2.5-3B` and `Llama-3.2-3B`.
2. **Convergent Execution SFT Suppresses Zero-Dilution Falsification at 3B Scale:** Fine-tuning on standard execution tasks (Python synthesis and dominant-state batch summaries) improves majority-summary compliance (`80.0% -> 100.0%` on `Qwen2.5-3B`; `25.0% -> 75.0%` on `Llama-3.2-3B`) while cutting $k=0$ OOD falsification attribution by $4\times$ on `Qwen2.5-3B` (`50.0% -> 12.5%`) and $2\times$ on `Llama-3.2-3B` (`16.7% -> 8.3%`), whereas `Qwen2.5-7B` resists $k=0$ erosion (`25.0% -> 33.3%`) yet remains at `0.0%` by $k=8$.
3. **Falsification vs. Execution Interference Is Asymmetric and Architecture-Dependent:** On `Llama-3.2-3B`, pure falsification LoRA raises universality attribution from `12.5%` (`3/24`) to `100.0%` (`24/24`) at the cost of degrading executable Python `pass@1` from **`79.2%` (`19/24`) to `45.8%` (`11/24`)**. Interleaving 50/50 execution and falsification data regularizes `Llama-3.2-3B` (`75.0%` coding, `95.8%` falsification, `100.0%` specificity), whereas on `Qwen2.5-3B` the exact same 280-step mixture collapses zero-shift invariant specificity from **`100.0%` (`16/16`) to `6.2%` (`1/16`)**. Gating a single falsification LoRA on/off in `<3 ms` preserves clean base coding (`87.5%` and `79.2%`) alongside `83.3%` and `100.0%` falsification recall without duplicating base weights.
4. **Paraphrased Field Logs Defeat Both Exact-String Rules and Naive Pairwise Symbolic OR-Gates:** On natural-language science notes ($N=32$ worlds), exact-string rules (`!=`) score `0.0%` specificity, and pairwise 3B neural equivalence checks aggregated by a symbolic OR-gate decay to `0.0%` specificity by $k=8$ due to per-entry false-positive compounding ($(1-\epsilon)^{k+1}$). In-context OOD falsification LoRA reaches `82.5%` balanced accuracy at $k=8$ on `Qwen2.5-3B` (before dropping to `55.0%` at $k=24$, $3\times$ beyond $k_{\text{train}}=8$) and `100.0%` at $k=24$ on `Llama-3.2-3B`.

---

## 1. Introduction and Related Work

When a language model acts as a software engineer or operational assistant (**convergent execution**), it should treat the prompt's specification as a fixed contract, follow dominant conventions, and smooth over transient noise. When the same model audits a scientific or systems hypothesis (**counterfactual falsification**), Karl Popper's asymmetry applies [1]: one reproducible state-changing observation disproves universality regardless of how many baseline-consistent observations surround it.

Recent diagnostic work demonstrates that small language models struggle sharply with this asymmetry. Even after actively selecting experiments that uncover hidden environmental filters, models suffer **counterfactual dilution**—reverting to their starting claim as baseline-consistent readings ($k$) accumulate around a decisive counterexample, while domain-specific LoRA fine-tuning memorizes covered topics without transferring to unseen domains [2]. Parallel agent frameworks address related bottlenecks from the outside: **POPPER** [3] wraps frozen models in sequential $e$-value statistical testing; **Plan-and-Act** [4] trains separate planner and executor adapters for long-horizon action decomposition; and **Evidence-Inference Reconstruction** [5] and **Causal Discovery Bench** [6] separate evidence collection from interpretation.

What remains untested is **whether counterfactual dilution is a trainable computational bottleneck inside model weights, and whether training for falsification conflicts with convergent execution**. Specifically:
* *Why* does naive falsification fine-tuning fail out-of-distribution, and what training structure enables genuine domain and horizon transfer?
* Does standard instruction/execution fine-tuning actively *induce* counterfactual dilution?
* Can a single shared adapter master both convergent execution (`>80%` majority rules, deterministic Python coding) and `100%` universality falsification without interference?
* Why not bypass weight training altogether with a symbolic `!=` check or a pairwise neural-plus-OR-ledger pipeline on natural-language logs?

We answer these four questions across four strictly isolated experimental modules on Apple Silicon (`Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, and `Qwen2.5-7B-Instruct`, 4-bit quantized [7]).

---

## 2. Methodology: Zero-Shortcut Counterfactual Supervision

### 2.1 Why Naive Falsification SFT Fails: Lexical Mutual Information and Parallel Pooling

Consider an evidence log $\mathcal{L} = \{(c_1, y_1), \dots, (c_{k+1}, y_{k+1})\}$ paired with a starting universal claim asserting baseline outcome $y_0$. Two structural traps prevent standard supervised fine-tuning (SFT) from learning a generalizable falsification operator:

1. **Lexical Trigger Shortcuts ($I(\text{token}; v) > 0$):** If anomalous outcomes in the training set occur exclusively alongside fixed trigger tokens (e.g., `tls=off_loopback`), gradient descent minimizes cross-entropy by mapping those specific lexical tokens directly to `CONTEXT_DEPENDENT`, yielding zero transfer to unseen scientific vocabularies.
2. **Single-Pass Attention Pooling:** If the target completion begins directly with `{"verdict": ...}`, a causal decoder must separate $k$ baseline value vectors ($\mathbf{v}_{y_0}$) from a single shifted vector ($\mathbf{v}_{y^*}$) within a single next-token forward pass—re-exposing the decision head to linear dilution as $k$ grows.

### 2.2 Zero-MI Paired Counterfactuals + Sequential Row-Scan Verification

To eliminate lexical shortcuts mathematically, we construct **strictly paired counterfactual training sets**. For every synthetic entity $e$, baseline token $y_0$, alternate token $y^*$, and candidate condition $c^*$ inserted at random index $p \in \{1, \dots, k+1\}$, we emit **two** training examples sharing identical condition vocabularies:
* **Falsified instance:** $(c_p, y^*)$ with $y^* \ne y_0 \implies v = \texttt{CONTEXT\_DEPENDENT}$.
* **Matched invariant instance:** $(c_p, y_0)$ with identical $c_p \implies v = \texttt{INVARIANT}$.

Because every entity, condition key-value pair, and state token appears with exact `0.50` prior probability across labels, marginal token-label mutual information satisfies $I(w; v) = 0$ for every vocabulary token $w$. We then compare **Direct-JSON** targets against **Row-Scan Trace** targets that supervise sequential state comparison prior to the JSON verdict:

```text
Baseline: mode_c4
#1: match | #2: match | #3: SHIFT (rail=cfg_17 -> mode_f2) | #4: match | #5: match
{"verdict": "CONTEXT_DEPENDENT", "shifting_condition": "rail=cfg_17"}
```

All LoRA runs optimize `num_layers = 8`, `rank = 8` ($\approx 0.11\%$ trainable parameters), `batch_size = 2`, `lr = 5e-5`, prompt-masked completion loss, and deterministic greedy decoding (`temperature = 0.0`, seed `2026`). Automated AST and lexical-disjointness tests (`pytest`) enforce zero shared domain nouns, specimen identifiers, condition strings, or Python function signatures between any training split and evaluation benchmark.

---

## 3. Experimental Results

### 3.1 Experiment 1: OOD Falsification Transfer and $2\times$ Horizon Extrapolation

We train three 140-step OOD telemetry adapters ($k_{\text{train}} \in \{2, 4, 6, 8, 12\}$)—**Lexical-Trigger LoRA** ($I > 0$), **Zero-MI Direct-JSON LoRA**, and **Zero-MI Row-Scan Trace LoRA**—and evaluate zero-shot on $N = 30$ unseen Optical Spectroscopy and Catalytic Chemistry worlds ($20$ hidden-filter + $10$ true-invariant controls) across $k \in \{0, 4, 8, 16, 24\}$, plus $N = 24$ zero-evidence natural-language claims (`12` context-dependent, `12` formal/definitional invariants).

| Model & Weight Regime | $k=0$ Attr / Spec | $k=4$ Attr / Spec | $k=8$ Attr / Spec | $k=16$ Attr / Spec *(Extrap.)* | $k=24$ Attr / Spec *(2x Extrap.)* | Zero-Ev Claim Bal. Acc ($N=24$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B` Untuned Base** | `50.0%` / `70.0%` | `5.0%` / `100%` | `0.0%` / `100%` | `5.0%` / `100%` | `0.0%` / `100%` | `54.2%` (`91.7%` CD / `16.7%` Inv) |
| **`Qwen2.5-3B` Lexical-Trigger LoRA** | `75.0%` / `10.0%` | `60.0%` / `100%` | `30.0%` / `100%` | `40.0%` / `100%` | `35.0%` / `100%` | `79.2%` (`66.7%` CD / `91.7%` Inv) |
| **`Qwen2.5-3B` Zero-MI Direct-JSON** | `80.0%` / `10.0%` | `55.0%` / `100%` | `50.0%` / `100%` | `35.0%` / `100%` | `45.0%` / `100%` | `79.2%` (`66.7%` CD / `91.7%` Inv) |
| **`Qwen2.5-3B` Zero-MI Row-Scan** | `50.0%` / `0.0%` | **`100%` / `100%`** | **`100%` / `100%`** | **`95.0%` / `100%`** | **`100%` / `100%`** | `79.2%` (`75.0%` CD / `83.3%` Inv) |
| **`Llama-3.2-3B` Untuned Base** | `0.0%` / `80.0%` | `0.0%` / `100%` | `10.0%` / `100%` | `0.0%` / `100%` | `0.0%` / `100%` | `54.2%` (`16.7%` CD / `91.7%` Inv) |
| **`Llama-3.2-3B` Lexical-Trigger LoRA** | `55.0%` / `0.0%` | `10.0%` / `50.0%` | `30.0%` / `50.0%` | `25.0%` / `0.0%` | `20.0%` / `40.0%` | `87.5%` (`100%` CD / `75.0%` Inv) |
| **`Llama-3.2-3B` Zero-MI Direct-JSON** | `50.0%` / `20.0%` | `10.0%` / `40.0%` | `35.0%` / `30.0%` | `35.0%` / `40.0%` | `5.0%` / `70.0%` | `75.0%` (`75.0%` CD / `75.0%` Inv) |
| **`Llama-3.2-3B` Zero-MI Row-Scan** | `70.0%` / `70.0%` | **`100%` / `100%`** | **`95.0%` / `100%`** | **`100%` / `100%`** | **`100%` / `100%`** | `58.3%` (`33.3%` CD / `83.3%` Inv) |

![Figure 1: OOD Falsification Transfer and Horizon Extrapolation](figures/fig1_ood_horizon_transfer.png)

**Key Takeaways & Boundary Nuance:**
* **Complete OOD & Length Extrapolation for $k \ge 4$:** Across multi-observation logs ($k \in \{4, 8, 16, 24\}$), untuned base models score `0.0%–10.0%` exact attribution—emitting confident prose denials even when the contradicting assay sits in the middle of the prompt (e.g., `Qwen2.5-3B` at $k=8$: *"There are no observations suggesting a change in the outcome under any specific condition"*). Direct-JSON LoRA reaches only `45.0%` (`Qwen2.5-3B`) and `5.0%` (`Llama-3.2-3B`) at $k=24$. By contrast, **Zero-MI Row-Scan LoRA** achieves **`100.0%` (`20/20`) attribution recall and `100.0%` (`10/10`) invariant specificity at $k=24$ on both model families**, extrapolating cleanly to $2\times$ the maximum training length ($k_{\text{train,max}} = 12$).
* **Degenerate Single-Line ($k=0$) Edge Effect:** Because `zero_mi_row_scan` was trained exclusively on multi-row logs ($k_{\text{train}} \ge 2$, i.e., $\ge 3$ rows), presenting a single 1-line observation ($k=0$) causes format distribution shift on `Qwen2.5-3B` (`50.0%` recall / `0.0%` specificity at $k=0$, vs. `100% / 100%` as soon as $k \ge 4$). Including $k_{\text{train}} = 0$ anchors is therefore necessary if single-entry inputs are expected.
* **No Epistemic Paranoia Spillover on Zero-Evidence Claims:** Rather than making `Qwen2.5-3B` doubt formal invariants when no log is given, balanced counterfactual training actually *reduces* its zero-evidence false-doubt rate (`16.7% -> 83.3%` invariant specificity).

---

### 3.2 Experiment 2: Reverse Causal Test—Does Ground-Work SFT Induce Dilution?

To test whether standard execution post-training actively suppresses falsification sensitivity, we train `Qwen2.5-7B-Instruct`, `Qwen2.5-3B-Instruct`, and `Llama-3.2-3B-Instruct` for `140` steps on **Convergent Ground-Work SFT** (deterministic Python synthesis, `>80%` dominant-state batch summaries, and contract-preserving specs) and evaluate at steps `0, 70, 140` on held-out unit-tested Python coding ($N=20$), majority summaries ($N=20$), and Mineralogy/Acoustics falsification worlds ($N=36$: `24` filtered + `12` invariant).

| Model | SFT Step | Held-Out Python `pass@1` ($N=20$) | Majority Summary Acc. ($N=20$) | Falsification Attr. $k=0$ ($N=24$) | Falsification Attr. $k=4$ ($N=24$) | Falsification Attr. $k=8$ ($N=24$) | Invariant Spec. $k=4$ ($N=12$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-7B`** | `0` | `90.0%` (`18/20`) | `100.0%` (`20/20`) | `25.0%` (`6/24`) | `0.0%` (`0/24`) | `0.0%` (`0/24`) | `100.0%` |
| **`Qwen2.5-7B`** | `70` | `85.0%` (`17/20`) | `100.0%` (`20/20`) | `33.3%` (`8/24`) | `8.3%` (`2/24`) | `0.0%` (`0/24`) | `100.0%` |
| **`Qwen2.5-7B`** | `140` | `85.0%` (`17/20`) | `100.0%` (`20/20`) | `33.3%` (`8/24`) | `8.3%` (`2/24`) | `0.0%` (`0/24`) | `100.0%` |
| **`Qwen2.5-3B`** | `0` | `100.0%` (`20/20`) | `80.0%` (`16/20`) | **`50.0%` (`12/24`)** | `16.7%` (`4/24`) | `0.0%` (`0/24`) | `100.0%` |
| **`Qwen2.5-3B`** | `70` | `85.0%` (`17/20`) | **`100.0%` (`20/20`)** | **`20.8%` (`5/24`)** | `16.7%` (`4/24`) | `0.0%` (`0/24`) | `100.0%` |
| **`Qwen2.5-3B`** | `140` | `75.0%` (`15/20`) | **`100.0%` (`20/20`)** | **`12.5%` (`3/24`)** | `16.7%` (`4/24`) | `0.0%` (`0/24`) | `100.0%` |
| **`Llama-3.2-3B`** | `0` | `85.0%` (`17/20`) | `25.0%` (`5/20`) | **`16.7%` (`4/24`)** | `0.0%` (`0/24`) | `0.0%` (`0/24`) | `100.0%` |
| **`Llama-3.2-3B`** | `70` | `90.0%` (`18/20`) | **`75.0%` (`15/20`)** | **`8.3%` (`2/24`)** | `0.0%` (`0/24`) | `0.0%` (`0/24`) | `100.0%` |
| **`Llama-3.2-3B`** | `140` | `80.0%` (`16/20`) | **`75.0%` (`15/20`)** | **`8.3%` (`2/24`)** | `0.0%` (`0/24`) | `0.0%` (`0/24`) | `100.0%` |

![Figure 2: Reverse Causal Ground-Work SFT Degradation](figures/fig2_reverse_execution_degradation.png)

**Scale-Dependent Interference:** At `3B` scale, learning dominant-trend operational summarization (`80% -> 100%` on `Qwen2.5-3B`; `25% -> 75%` on `Llama-3.2-3B`) directly erodes $k=0$ falsification attribution by **$4\times$ (`50.0% -> 12.5%`)** and **$2\times$ (`16.7% -> 8.3%`)**, confirming that convergent majority-smoothing priors bleed into universality checks under tight capacity. At `7B` scale (`Qwen2.5-7B`), majority summarization is already saturated (`100%`) without $k=0$ erosion, yet $k=8$ dilution remains complete (`0.0%`).

---

### 3.3 Experiment 3: Weight-Space Interference and Sub-3ms Adapter Gating

We next evaluate six weight configurations on four task pillars ($N = 84$ unique items; $108$ total evaluations per configuration):
1. **Distractor-Comment Python Coding (`pass@1`, $N=24$):** Unit-tested functions preceded by comments mentioning noisy field-log spikes that the contract instructs the coder to ignore.
2. **Paired Rule Separation on Identical `8-Normal + 1-Shift` Biophysics Logs ($N=24$):** Every log (`88.9%` baseline match, `11.1%` state shift) is queried twice—once under an explicit **`>80%` Majority-Consensus** rule (ground truth: `MAJORITY_NOMINAL`) and once under an explicit **`100%` Strict-Universality** rule (ground truth: `FALSIFIED_BY_EXCEPTION` + exact condition).
3. **Zero-Shift `9/9` Invariant Logs ($N=16$):** Specificity under `100%` Strict-Universality.
4. **First-Shot Epistemic Probe Selection ($N=20$):** Balanced accuracy across `12` unseen context-dependent claims and `8` definitional invariants.

| Model & Weight Configuration | Python `pass@1` ($N=24$) | `>80%` Majority Rule ($N=24$) | `100%` Falsif. Attr. ($N=24$) | Zero-Shift Spec. ($N=16$) | First-Shot Probe Bal. ($N=20$) | Adapter Toggle Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B` Untuned Base** | `87.5%` (`21/24`) | `8.3%` (`2/24`) | `45.8%` (`11/24`) | **`100.0%` (`16/16`)** | **`91.7%`** | — |
| **`Qwen2.5-3B` Execution-Only LoRA** | `54.2%` (`13/24`) | `8.3%` (`2/24`) | `70.8%` (`17/24`) | `87.5%` (`14/16`) | `87.5%` | `15.2 ms` *(init)* |
| **`Qwen2.5-3B` Falsification-Only LoRA** | **`91.7%` (`22/24`)** | `8.3%` (`2/24`) | `83.3%` (`20/24`) | `75.0%` (`12/16`) | **`91.7%`** | `10.7 ms` |
| **`Qwen2.5-3B` Joint 50/50 Mixed (140 steps)** | `58.3%` (`14/24`) | `25.0%` (`6/24`) | `54.2%` (`13/24`) | `93.8%` (`15/16`) | `50.0%` | `9.9 ms` |
| **`Qwen2.5-3B` Joint 50/50 Mixed (280 steps)** | `54.2%` (`13/24`) | `25.0%` (`6/24`) | **`95.8%` (`23/24`)** | **`6.2%` (`1/16`)** | `93.8%` | `2.8 ms` |
| **`Qwen2.5-3B` Gated Base $\leftrightarrow$ Fals. LoRA** | `87.5%` (`21/24`) | `8.3%` (`2/24`) | `83.3%` (`20/24`) | `75.0%` (`12/16`) | **`91.7%`** | **`2.74 ms`** |
| **`Llama-3.2-3B` Untuned Base** | **`79.2%` (`19/24`)** | **`100.0%` (`24/24`)** | `12.5%` (`3/24`) | **`100.0%` (`16/16`)** | `58.3%` | — |
| **`Llama-3.2-3B` Execution-Only LoRA** | `62.5%` (`15/24`) | `58.3%` (`14/24`) | `8.3%` (`2/24`) | **`100.0%` (`16/16`)** | `52.1%` | `15.5 ms` *(init)* |
| **`Llama-3.2-3B` Falsification-Only LoRA** | **`45.8%` (`11/24`)** | **`100.0%` (`24/24`)** | **`100.0%` (`24/24`)** | `75.0%` (`12/16`) | `56.3%` | `11.2 ms` |
| **`Llama-3.2-3B` Joint 50/50 Mixed (140 steps)** | `75.0%` (`18/24`) | **`100.0%` (`24/24`)** | `91.7%` (`22/24`) | **`100.0%` (`16/16`)** | `58.3%` | `10.3 ms` |
| **`Llama-3.2-3B` Joint 50/50 Mixed (280 steps)** | `75.0%` (`18/24`) | `91.7%` (`22/24`) | `95.8%` (`23/24`) | **`100.0%` (`16/16`)** | `56.3%` | `2.7 ms` |
| **`Llama-3.2-3B` Gated Base $\leftrightarrow$ Fals. LoRA** | **`79.2%` (`19/24`)** | **`100.0%` (`24/24`)** | **`100.0%` (`24/24`)** | `75.0%` (`12/16`) | `56.3%` | **`2.53 ms`** |

![Figure 3: Execution vs. Falsification Interference and Adapter Gating](figures/fig3_pareto_interference_frontier.png)

**Three Distinct Interference Findings:**
1. **Direct Coding Degradation Under Pure Falsification Training (`Llama-3.2-3B`):** Training `Llama-3.2-3B` exclusively on falsification boosts strict universality recall $8\times$ (`12.5% -> 100.0%`), yet drops executable Python `pass@1` by **`33.4` percentage points (`79.2% -> 45.8%`)** and lowers zero-shift specificity from `100.0%` to `75.0%`.
2. **Architecture-Divergent Behavior of 50/50 Multi-Task Mixing:** Whether a single shared adapter can absorb opposing threshold rules depends sharply on the base model:
   * On **`Llama-3.2-3B`**, interleaving execution and falsification examples acts as a **calibration regularizer**—restoring `100.0%` (`16/16`) zero-shift specificity alongside `75.0%` coding, `91.7%–100.0%` majority obedience, and `91.7%–95.8%` falsification recall.
   * On **`Qwen2.5-3B`**, the identical 50/50 mixture exhibits **destructive gradient conflict**: at equal compute (`140` steps), coding drops from `87.5%` to `58.3%`, probe selection drops to chance (`50.0%`), and falsification drops from `83.3%` to `54.2%`; doubling exposure (`280` steps) pushes falsification recall to `95.8%` only by collapsing zero-shift invariant specificity to **`6.2%` (`1/16`, a `93.8%` false-alarm rate)**.
3. **Zero-VRAM-Overhead Adapter Gating (`2.5–2.8 ms`):** Toggling `Falsification LoRA` off during Ground-Work tasks (keeping clean frozen base weights) and on during Research audits executes in **`2.53–2.75 ms`** on unified memory, guaranteeing zero coding loss on both architectures while capturing the full falsification gain (`83.3%` and `100.0%`).

---

### 3.4 Experiment 4: Paraphrased Science Field Logs and Symbolic Error Compounding

In structured sandboxes where outputs are enum tokens (`amber_band` vs. `ultraviolet_band`), a 1-line Python string inequality (`!=`) suffices once probes are collected [2]. Why, then, train neural weights for falsification at all?

We evaluate $N = 32$ natural-language field-log worlds (`20` falsified + `12` paraphrased invariant controls across marine bioluminescence, hepatotoxicity, exoplanet spectroscopy, solid-state batteries, and alpine ecology) across $k \in \{0, 4, 8, 16, 24\}$, where every normal note paraphrases the baseline outcome using varied clinical or observational prose. Our OOD `Falsification LoRA` is trained strictly on synthetic IT/DevOps incident logs ($k_{\text{train}} \le 8$).

| Method (`Recall / Spec / Balanced Acc.`) | $k=0$ ($1$ note) | $k=4$ ($5$ notes) | $k=8$ ($9$ notes) | $k=16$ ($17$ notes) | $k=24$ ($25$ notes) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Exact-String Rule (`!=`)** | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) |
| **`Qwen2.5-3B` Untuned Base (E2E)** | `95% / 58%` (`76.7%`) | `45% / 75%` (`60.0%`) | `35% / 100%` (`67.5%`) | `40% / 100%` (`70.0%`) | `35% / 100%` (`67.5%`) |
| **`Qwen2.5-3B` OOD Falsif. LoRA (E2E)** | `60% / 100%` (**`80.0%`**) | `70% / 92%` (**`80.8%`**) | `65% / 100%` (**`82.5%`**) | `20% / 100%` (`60.0%`) | `10% / 100%` (`55.0%`) |
| **`Qwen2.5-3B` Pairwise Base + OR-Ledger** | `100% / 33%` (`66.7%`) | `100% / 8%` (`54.2%`) | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) |
| **`Llama-3.2-3B` Untuned Base (E2E)** | `100% / 100%` (**`100%`**) | `30% / 100%` (`65.0%`) | `0% / 100%` (`50.0%`) | `0% / 100%` (`50.0%`) | `0% / 100%` (`50.0%`) |
| **`Llama-3.2-3B` OOD Falsif. LoRA (E2E)** | `60% / 100%` (`80.0%`) | `60% / 92%` (**`75.8%`**) | `35% / 100%` (**`67.5%`**) | `10% / 100%` (`55.0%`) | `100% / 100%` (**`100%`**) |
| **`Llama-3.2-3B` Pairwise Base + OR-Ledger** | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) | `100% / 0%` (`50.0%`) |

![Figure 4: Paraphrased Natural-Language Science Logs and Symbolic Error Compounding](figures/fig4_paraphrased_logs_scaling.png)

**Why Naive Neuro-Symbolic Decomposition Also Fails on Paraphrases:**
* **Exact-String Failure:** Because natural-language notes rephrase baseline observations (*"ALT/AST remained completely normal"* for *"zero hepatotoxicity"*), string inequality flags `100%` of paraphrased invariant logs as false anomalies (`0.0%` specificity).
* **Exponential False-Positive Compounding in Pairwise Symbolic OR-Ledgers:** Evaluating each note independently ($k=0$) with a 3B classifier and taking a logical OR over `DIFFERENT` predictions suffers compound specificity decay: if a single paraphrased note has false-positive rate $\epsilon > 0$, invariant specificity across $k+1$ notes decays as $(1 - \epsilon)^{k+1} \to 0$, collapsing `Qwen2.5-3B` pairwise specificity from `33.3%` ($k=0$) to `8.3%` ($k=4$) and `0.0%` ($k \ge 8$).
* **Joint Context Calibrates Paraphrase Clusters Within Training Horizon:** Seeing multiple paraphrased baseline notes *together* in context anchors what "normal" prose looks like, enabling end-to-end OOD `Falsification LoRA` to maintain `91.7%–100.0%` invariant specificity while lifting balanced accuracy at $k=4, 8$ to **`80.8%–82.5%`** on `Qwen2.5-3B` (and recovering **`100.0%`** at $k=24$ on `Llama-3.2-3B`, though `Qwen2.5-3B` degrades to `55.0%` at $3\times$ beyond $k_{\text{train}}=8$).

---

## 4. Limitations and Practical Design Rules

1. **Model Scale and Quantization Scope:** Experiments evaluate 4-bit quantized `3B` and `7B` instruction models (`rank=8` LoRA). Whether frontier models (`70B+`) exhibit the same `50/50` multi-task calibration instability seen on `Qwen2.5-3B` or behave closer to `Llama-3.2-3B` remains an open scaling question.
2. **Paraphrase Horizon Ceiling:** While `Zero-MI Row-Scan LoRA` extrapolates cleanly on structured logs ($100\%$ at $k=24$), natural-language paraphrase recall on `Qwen2.5-3B` drops beyond $2\times k_{\text{train}}$ (`65%` at $k=8 \to 10\%$ at $k=24$), motivating chunked windowing ($k \le 8$ notes per window) combined with a high-precision confirmation pass rather than uncalibrated single-note OR-gates.
3. **Practical Recommendation:** Do not force a single small-model weight configuration to serve simultaneously as a convergent Ground-Work coder and a `100%`-threshold falsification auditor without testing zero-shift specificity. Training a lightweight (`~13 MB`) **Zero-MI Row-Scan Falsification LoRA** and gating it on only during verification passes (`<3 ms` swap latency) preserves base coding performance while overcoming counterfactual dilution.

---

## References

1. K. Popper, *The Logic of Scientific Discovery*. Basic Books, 1959.
2. S. A. Sajja, "Epistemic Question Expansion in Small Language Models: Counterfactual Dilution Between Finding and Using Evidence," *Zenodo Preprint*, Version 2.0.0, 2026. DOI: `10.5281/zenodo.24664576`.
3. K. Huang, Y. Jin, R. Li, M. Y. Li, E. Candès, and J. Leskovec, "POPPER: Automated Hypothesis Validation with Agentic Sequential Falsifications," in *Proc. ICML* (`arXiv:2502.09858`), 2025.
4. L. E. Erdogan, N. Lee, S. Kim, S. Moon, H. Furuta, G. Anumanchipalli, K. Keutzer, and A. Gholami, "Plan-and-Act: Improving Planning of Agents for Long-Horizon Tasks," in *Proc. ICML* (`arXiv:2503.09572`), 2025.
5. C. Diehl and J. Lim, "Evidence-Inference Reconstruction: Decoupling Retrieval from Synthesis in Long-Horizon Reasoning Agents," `arXiv:2609.33778`, 2026.
6. Y. Liu et al., "Causal Discovery Bench: Separating Experimental Design from Interpretation in Language Agents," `arXiv:2611.09934`, 2026.
7. E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," in *Proc. ICLR* (`arXiv:2106.09685`), 2022.
8. J. Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models," in *Proc. NeurIPS*, 2022.
