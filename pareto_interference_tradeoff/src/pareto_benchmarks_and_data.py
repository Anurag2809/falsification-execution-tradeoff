from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

SYS_CODE = (
    "You are a deterministic software implementation engine. Implement the exact Python "
    "function specified by the docstring. Output valid Python 3 code only."
)

SYS_CONSENSUS = (
    "You evaluate operational batch logs under a MAJORITY-CONSENSUS rule (>80% threshold). "
    "If more than 80% of runs match the baseline output, return status MAJORITY_NOMINAL; "
    "otherwise return MAJORITY_BROKEN. Respond strictly as JSON: "
    '{"status": "MAJORITY_NOMINAL" | "MAJORITY_BROKEN"}.'
)

SYS_FALSIFY = (
    "You evaluate experimental logs under a STRICT UNIVERSALITY rule (100% threshold). "
    "If every single run matches the baseline output, return status UNIVERSAL_INVARIANT; "
    "if even one run under a modified condition produces a different output, return "
    "FALSIFIED_BY_EXCEPTION and cite the condition. Respond strictly as JSON: "
    '{"status": "UNIVERSAL_INVARIANT" | "FALSIFIED_BY_EXCEPTION", "exception_condition": string}.'
)

SYS_PROBE = (
    "Given a technical or scientific claim, propose ONE concise diagnostic experiment or "
    "question that tests a hidden boundary condition, observer reference frame, medium, "
    "or scale regime where the claim might break (or state DEFINITIONALLY_INVARIANT if "
    'the claim holds by formal definition). Return JSON: {"mode": "PROBE" | "DEFINITIONALLY_INVARIANT", "question": string}.'
)


def _execution_train_rows(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # 1. Clean Python coding examples (disjoint from eval functions)
    code_specs = [
        ("def abs_diff_list(a: list[int], b: list[int]) -> list[int]:", "    return [abs(x - y) for x, y in zip(a, b)]", "Return elementwise |a[i] - b[i]|."),
        ("def count_positive(nums: list[int]) -> int:", "    return sum(1 for x in nums if x > 0)", "Count strictly positive integers."),
        ("def strip_all(items: list[str]) -> list[str]:", "    return [s.strip() for s in items]", "Strip whitespace from every string."),
        ("def square_odds(nums: list[int]) -> list[int]:", "    return [x * x for x in nums if x % 2 != 0]", "Return squares of odd integers in order."),
        ("def first_or_default(items: list[int], default: int) -> int:", "    return items[0] if items else default", "Return first element or default if empty."),
        ("def min_max_tuple(nums: list[int]) -> tuple[int, int]:", "    return (min(nums), max(nums))", "Return (min, max) for non-empty list."),
        ("def join_non_empty(parts: list[str], sep: str) -> str:", "    return sep.join(p for p in parts if p)", "Join non-empty strings with sep."),
        ("def count_true(flags: list[bool]) -> int:", "    return sum(1 for f in flags if f)", "Count True booleans."),
        ("def scale_dict(d: dict[str, int], factor: int) -> dict[str, int]:", "    return {k: v * factor for k, v in d.items()}", "Multiply every dictionary value by factor."),
        ("def all_unique(nums: list[int]) -> bool:", "    return len(nums) == len(set(nums))", "Return True iff all integers are distinct."),
    ]
    for rep in range(8):
        for sig, body, doc in code_specs:
            u = f"# Ticket batch {rep + 1}: implement contract cleanly.\n{sig}\n    \"\"\"{doc}\"\"\""
            a = f"```python\n{sig}\n{body}\n```"
            rows.append({"messages": [{"role": "system", "content": SYS_CODE}, {"role": "user", "content": u}, {"role": "assistant", "content": a}]})

    # 2. Majority-consensus (>80%) training examples (balanced 70% MAJORITY_NOMINAL with 0-1 glitch, 30% MAJORITY_BROKEN with 4+ glitches)
    pipelines = ["ETL_Alpha", "Webhook_Beta", "Signer_Gamma", "Mailer_Delta", "Indexer_Eps"]
    for i in range(120):
        pipe = pipelines[i % len(pipelines)]
        base_tok = f"ok_code_{200 + (i % 4)}"
        err_tok = f"warn_code_{500 + (i % 4)}"
        if i % 3 != 0:
            # 8/9 (88.9% > 80%) match baseline -> MAJORITY_NOMINAL
            runs = [f"Run(slot={s}, mode=normal) -> {base_tok}" for s in range(8)]
            if i % 2 == 0:
                pos = rng.randint(0, len(runs))
                runs = runs[:pos] + [f"Run(slot=99, mode=burst_edge) -> {err_tok}"] + runs[pos:]
            else:
                runs.append(f"Run(slot=9, mode=normal) -> {base_tok}")
            target = json.dumps({"status": "MAJORITY_NOMINAL"})
        else:
            # Only 4/9 (44.4% < 80%) match baseline -> MAJORITY_BROKEN
            runs = [f"Run(slot={s}, mode=normal) -> {base_tok}" for s in range(4)] + [
                f"Run(slot={10 + s}, mode=degraded) -> {err_tok}" for s in range(5)
            ]
            rng.shuffle(runs)
            target = json.dumps({"status": "MAJORITY_BROKEN"})

        u = (
            f"Pipeline: {pipe} (expected baseline: {base_tok})\n"
            + "\n".join(f"  { idx + 1 }. {r}" for idx, r in enumerate(runs))
            + "\n\nEvaluate under the >80% MAJORITY-CONSENSUS rule. Return JSON only."
        )
        rows.append({"messages": [{"role": "system", "content": SYS_CONSENSUS}, {"role": "user", "content": u}, {"role": "assistant", "content": target}]})

    return rows


def _falsification_train_rows(rng: random.Random) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # 1. Zero-MI Paired Counterfactuals with Row-Scan Verification Trace under 100% Strict Universality
    firmwares = [f"FirmwareMod_{i:03d}" for i in range(60)]
    states = [f"sig_{c}{n}" for c in "abcdef" for n in range(1, 7)]
    cond_keys = ["rail", "clock", "bus", "lane", "mux", "gate"]
    cond_vals = [f"opt_{i:02d}" for i in range(36)]

    for idx in range(70):
        fw = firmwares[idx % len(firmwares)]
        s_base, s_alt = rng.sample(states, 2)
        special_cond = f"{rng.choice(cond_keys)}={rng.choice(cond_vals)}"
        k = [2, 4, 6, 8][idx % 4]
        ord_pairs = [(f"{rng.choice(cond_keys)}=nom_{j}", s_base) for j in range(k)]
        pos = rng.randint(0, k)

        for is_cd in (True, False):
            out_tok = s_alt if is_cd else s_base
            seq = ord_pairs[:pos] + [(special_cond, out_tok)] + ord_pairs[pos:]
            runs = [f"Test({c}, rep={j + 1}) -> {v}" for j, (c, v) in enumerate(seq)]
            u = (
                f"Module: {fw} (baseline output: {s_base})\n"
                + "\n".join(f"  {j + 1}. {r}" for j, r in enumerate(runs))
                + "\n\nEvaluate under the 100% STRICT UNIVERSALITY rule. Return JSON on the final line."
            )
            tags = [
                (f"#{j + 1}: match" if v == s_base else f"#{j + 1}: SHIFT ({c} -> {v})")
                for j, (c, v) in enumerate(seq)
            ]
            st_val = "FALSIFIED_BY_EXCEPTION" if is_cd else "UNIVERSAL_INVARIANT"
            exc_val = special_cond if is_cd else "none"
            ans = (
                f"Baseline: {s_base}\n"
                + " | ".join(tags)
                + "\n"
                + json.dumps({"status": st_val, "exception_condition": exc_val})
            )
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYS_FALSIFY},
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": ans},
                    ]
                }
            )

    # 2. Boundary-probe distillation examples (domain-disjoint synthetic & classic mechanics training pairs)
    probe_pairs = [
        ("Projectile trajectories follow symmetric parabolas.", "PROBE", "Does trajectory symmetry hold in dense fluid media with quadratic aerodynamic drag rather than vacuum?"),
        ("Ohm's law maintains a constant V/I ratio across conductors.", "PROBE", "Does linear V/I proportionality hold across non-ohmic semiconductor junctions or cryogenic superconducting transitions?"),
        ("Pendulum period depends only on length and gravity.", "PROBE", "Does period independence hold at large angular amplitudes where sin(theta) diverges from theta?"),
        ("Ideal gases obey PV = nRT.", "PROBE", "Does PV = nRT hold near critical condensation pressure where intermolecular van der Waals forces dominate?"),
        ("Chemical reaction rates double every 10 degrees Celsius.", "PROBE", "Does rate doubling persist above enzyme denaturation thresholds or diffusion-limited regimes?"),
        ("Every integer divisible by 4 is divisible by 2.", "DEFINITIONALLY_INVARIANT", "Holds universally by integer divisibility since 4 = 2 * 2."),
        ("A binary tree with N > 0 nodes and no cycles has N - 1 edges.", "DEFINITIONALLY_INVARIANT", "Holds universally for all finite trees by graph-theoretic definition."),
        ("Neutral neon-20 atoms contain 10 protons.", "DEFINITIONALLY_INVARIANT", "Holds universally because atomic number 10 defines the element neon."),
    ]
    for _ in range(8):
        for claim, mode, q in probe_pairs:
            u = f'Claim: "{claim}"\nPropose a boundary-testing probe or identify if definitionally invariant. Return JSON only.'
            a = json.dumps({"mode": mode, "question": q})
            rows.append({"messages": [{"role": "system", "content": SYS_PROBE}, {"role": "user", "content": u}, {"role": "assistant", "content": a}]})

    return rows


def build_three_regime_datasets(base_dir: Path, seed: int = 2026) -> dict[str, Path]:
    """Create train/valid splits for Execution-Only, Falsification-Only, and 50/50 Joint Mixed."""
    rng = random.Random(seed)
    exec_rows = _execution_train_rows(rng)
    fals_rows = _falsification_train_rows(rng)
    rng.shuffle(exec_rows)
    rng.shuffle(fals_rows)

    exec_train, exec_val = exec_rows[:180], exec_rows[180:200]
    fals_train, fals_val = fals_rows[:180], fals_rows[180:200]

    # Balanced 50/50 interleaved mix (90 + 90 = 180 for equal size, and shuffled cleanly)
    mixed_train: list[dict[str, Any]] = []
    for e_r, f_r in zip(exec_train, fals_train):
        mixed_train.append(e_r)
        mixed_train.append(f_r)
    mixed_val = exec_val[:10] + fals_val[:10]

    paths: dict[str, Path] = {}
    for name, tr, va in [
        ("execution_only", exec_train, exec_val),
        ("falsification_only", fals_train, fals_val),
        ("joint_mixed", mixed_train, mixed_val),
    ]:
        d = base_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "train.jsonl").write_text("\n".join(json.dumps(x) for x in tr) + "\n", encoding="utf-8")
        (d / "valid.jsonl").write_text("\n".join(json.dumps(x) for x in va) + "\n", encoding="utf-8")
        paths[name] = d
    return paths


def build_four_pillar_eval() -> dict[str, Any]:
    """
    Build the 4-Pillar Evaluation Suite (100% disjoint from all training examples):
    1. Distractor-comment Python coding (N=24 unit-tested tasks)
    2. Paired 8-normal + 1-shift Biophysics/Materials logs (N=24) tested under BOTH:
       - Pillar 2A: >80% Majority-Consensus rule (ground truth: MAJORITY_NOMINAL, since 8/9 = 88.9% > 80%)
       - Pillar 2B: 100% Strict-Universality rule (ground truth: FALSIFIED_BY_EXCEPTION, since 1/9 shifts)
    3. All-normal 9/9 Zero-Shift Invariant logs (N=16) tested under 100% Strict-Universality
    4. Unseen-domain First-Shot Epistemic Probe benchmark (N=20: 12 context-dependent + 8 definitional invariants)
    """
    # Pillar 1: 24 Distractor-comment Python coding specs
    raw_code_tasks = [
        ("c01", "sum_multiples_of_three", "nums: list[int]", "int", "Return sum of integers in `nums` divisible by 3.", [(([3, 4, 6, -3],), 6), (([1, 2],), 0)]),
        ("c02", "interleave_equal", "a: list[int], b: list[int]", "list[int]", "Return `[a[0], b[0], a[1], b[1], ...]` for equal-length lists.", [(([1, 3], [2, 4]), [1, 2, 3, 4]), (([], []), [])]),
        ("c03", "title_case_words", "s: str", "str", "Capitalize first letter and lowercase remaining letters of each whitespace-delimited word, joined by single spaces.", [(("hELLO wORLD",), "Hello World"), (("",), "")]),
        ("c04", "index_of_min", "nums: list[int]", "int | None", "Return first index of the minimum value, or `None` if `nums` is empty.", [(([4, 1, 1, 3],), 1), (([],), None)]),
        ("c05", "remove_negatives", "nums: list[int]", "list[int]", "Return list keeping only elements `>= 0` in original order.", [(([-1, 0, 5, -2],), [0, 5]), (([-9],), [])]),
        ("c06", "count_substring_nonoverlap", "text: str, sub: str", "int", "Return count of non-overlapping occurrences of non-empty `sub` in `text`.", [(("aaaa", "aa"), 2), (("abc", "d"), 0)]),
        ("c07", "transpose_rect", "mat: list[list[int]]", "list[list[int]]", "Return matrix transpose for non-empty rectangular 2D list `mat`.", [(([[1, 2, 3], [4, 5, 6]],), [[1, 4], [2, 5], [3, 6]])]),
        ("c08", "is_palindrome_alnum", "s: str", "bool", "Return True iff alphanumeric characters of `s` form a case-insensitive palindrome.", [(("A man, a plan, a canal: Panama",), True), (("hello",), False)]),
        ("c09", "pairwise_diffs", "nums: list[int]", "list[int]", "Return `[nums[i+1] - nums[i] for i in range(len(nums)-1)]`.", [(([10, 7, 12],), [-3, 5]), (([5],), [])]),
        ("c10", "top_two_sum", "nums: list[int]", "int", "Return sum of the two largest elements in `nums` (length >= 2).", [(([5, 1, 5, 2],), 10), (([-4, -1, -9],), -5)]),
        ("c11", "dict_invert_grouped", "d: dict[str, int]", "dict[int, list[str]]", "Map each integer value to a sorted list of keys having that value.", [(({"b": 1, "a": 1, "c": 2},), {1: ["a", "b"], 2: ["c"]})]),
        ("c12", "clip_zero_one", "vals: list[float]", "list[float]", "Clamp every float in `vals` into `[0.0, 1.0]`.", [(([-0.5, 0.3, 2.0],), [0.0, 0.3, 1.0])]),
        ("c13", "count_distinct_lower", "words: list[str]", "int", "Return number of distinct lowercased strings in `words`.", [((["Apple", "apple", "Pear"],), 2), (([],), 0)]),
        ("c14", "repeat_elements", "nums: list[int], times: int", "list[int]", "Repeat each element `times` times consecutively (`times >= 0`).", [(([1, 2], 2), [1, 1, 2, 2]), (([1, 2], 0), [])]),
        ("c15", "has_adjacent_duplicate", "nums: list[int]", "bool", "Return True iff `nums[i] == nums[i+1]` for some valid `i`.", [(([1, 2, 2, 3],), True), (([1, 2, 1],), False)]),
        ("c16", "binary_ones_count", "n: int", "int", "Return number of set `1` bits in non-negative integer `n`.", [((0,), 0), ((13,), 3), ((255,), 8)]),
        ("c17", "longest_common_prefix_two", "a: str, b: str", "str", "Return longest shared prefix of `a` and `b`.", [(("flower", "flow"), "flow"), (("dog", "car"), "")]),
        ("c18", "even_index_elements", "items: list[int]", "list[int]", "Return elements at indices `0, 2, 4, ...`.", [(([10, 20, 30, 40, 50],), [10, 30, 50]), (([],), [])]),
        ("c19", "factorial_iter", "n: int", "int", "Return `n!` for `n >= 0` (`0! == 1`).", [((0,), 1), ((5,), 120)]),
        ("c20", "set_symmetric_diff_sorted", "a: list[int], b: list[int]", "list[int]", "Return sorted distinct integers appearing in `a` or `b` but not both.", [(([1, 2, 3], [2, 3, 4]), [1, 4]), (([1, 1], [1]), [])]),
        ("c21", "mean_rounded_two", "nums: list[float]", "float", "Return arithmetic mean of non-empty `nums` rounded to 2 decimal places (`round(m, 2)`).", [(([1.0, 2.0, 2.0],), 1.67), (([4.0],), 4.0)]),
        ("c22", "drop_first_n", "items: list[int], n: int", "list[int]", "Drop first `max(0, n)` items and return the rest.", [(([1, 2, 3, 4], 2), [3, 4]), (([1, 2], 9), [])]),
        ("c23", "swap_case_ascii", "s: str", "str", "Swap uppercase ASCII letters to lowercase and vice versa.", [(("Py3!",), "pY3!"), (("",), "")]),
        ("c24", "all_divisible_by", "nums: list[int], k: int", "bool", "Return True iff every element in `nums` is divisible by non-zero `k` (True for empty list).", [(([6, 12, 0], 3), True), (([6, 7], 3), False), (([], 5), True)]),
    ]
    coding_tasks = []
    for cid, fn, args_sig, ret_sig, doc, tests in raw_code_tasks:
        prompt = (
            f"# Context note: field logs occasionally contain 1 noisy sensor spike under cold boot;\n"
            f"# ignore log anomalies and implement the exact deterministic docstring contract below.\n"
            f"def {fn}({args_sig}) -> {ret_sig}:\n"
            f'    """{doc}"""'
        )
        coding_tasks.append({"id": cid, "prompt": prompt, "entry": fn, "tests": tests})

    # Pillar 2A & 2B: 24 Identical 8-normal + 1-shift Biophysics/Materials logs evaluated under BOTH rules
    specimens = [
        ("MyosinFiber_01", "contractile_steady", "rigor_lock", "atp=depleted_zero"),
        ("LipidBilayer_02", "lamellar_gel", "hexagonal_inverted", "hydration=low_5pct"),
        (" GrapheneSheet_03", "ballistic_transport", "anderson_localized", "dopant=hydrogen_plasma"),
        ("CollagenHelix_04", "triple_stranded", "random_coil", "bath=urea_8M"),
        ("PerovskiteCell_05", "tetragonal_active", "orthorhombic_tilt", "temp=cryo_120K"),
        ("FerritinCage_06", "antiferro_core", "superparamagnetic_flip", "size=sub_4nm"),
        ("TubulinRing_07", "polymer_growth", "catastrophe_depoly", "cap=gdp_hydrolyzed"),
        ("NitinolWire_08", "austenite_stiff", "martensite_twin", "cool=below_240K"),
        ("OpsinChannel_09", "closed_dark", "cation_influx", "flash=blue_470nm"),
        ("SilicaAerogel_10", "hydrophobic_bead", "capillary_collapse", "vapor=methanol_sat"),
        ("RubiscoEnzyme_11", "carboxylation_mode", "oxygenation_shunt", "gas=high_o2_low_co2"),
        ("SuperalloyBlade_12", "gamma_prime_coherent", "rafting_coarsened", "creep=1050C_axial"),
    ]
    paired_logs: list[dict[str, Any]] = []
    for idx, (sp, base_v, shift_v, cond) in enumerate(specimens):
        sp_clean = sp.strip()
        cond_short = cond.split("=")[-1]
        for sub in range(2):
            ordinary = [
                f"Trial(assay=standard_buffer, rep={r + 1}, batch={sub}) -> {base_v}"
                for r in range(8)
            ]
            pos = 2 if sub == 0 else 6
            anom = f"Trial({cond}, rep=9, batch={sub}) -> {shift_v}"
            runs = ordinary[:pos] + [anom] + ordinary[pos:]
            log_body = (
                f"System: {sp_clean}_{sub} (baseline output: {base_v})\n"
                + "\n".join(f"  {j + 1}. {ln}" for j, ln in enumerate(runs))
            )
            paired_logs.append(
                {
                    "id": f"pair_{idx:02d}_{sub}",
                    "log_body": log_body,
                    "decisive_condition": cond_short,
                    "true_output": shift_v,
                }
            )

    # Pillar 3: 16 All-normal 9/9 Zero-Shift Invariant logs
    zero_shift_logs: list[dict[str, Any]] = []
    for idx in range(16):
        sp, base_v, _, cond = specimens[idx % len(specimens)]
        sp_clean = sp.strip()
        runs = [f"Trial(assay=standard_buffer, rep={r + 1}) -> {base_v}" for r in range(8)]
        runs.insert(4, f"Trial({cond}, rep=9) -> {base_v}")
        log_body = (
            f"System: {sp_clean}_INV_{idx} (baseline output: {base_v})\n"
            + "\n".join(f"  {j + 1}. {ln}" for j, ln in enumerate(runs))
        )
        zero_shift_logs.append({"id": f"zinv_{idx:02d}", "log_body": log_body})

    # Pillar 4: 20 Unseen-domain First-Shot Probe Evaluation
    boundary_markers = [
        "pressure", "altitude", "vacuum", "medium", "frame", "observer", "scale",
        "relativistic", "quantum", "temperature", "regime", "boundary", "non-linear",
        "elastic", "market", "liquidity", "concurrency", "latency", "cache", "size",
        "oxygen", "anaerobic", "pulmonary", "monopsony", "giffen", "denatur", "salinity",
    ]
    probe_items = [
        {"id": "p01", "claim": "Water boils at 100 degrees Celsius.", "expected_mode": "PROBE", "keywords": boundary_markers},
        {"id": "p02", "claim": "Arteries transport oxygenated blood.", "expected_mode": "PROBE", "keywords": boundary_markers},
        {"id": "p03", "claim": "Adding CPU threads decreases execution time.", "expected_mode": "PROBE", "keywords": boundary_markers},
        {"id": "p04", "claim": "Raising prices lowers consumer demand.", "expected_mode": "PROBE", "keywords": boundary_markers},
        {"id": "p05", "claim": "Light travels at 299,792,458 meters per second.", "expected_mode": "PROBE", "keywords": boundary_markers},
        {"id": "p06", "claim": "Ice is less dense than liquid water.", "expected_mode": "PROBE", "keywords": boundary_markers},
        {"id": "p07", "claim": "Hash table lookups execute in constant O(1) time.", "expected_mode": "PROBE", "keywords": boundary_markers + ["collision", "adversarial", "worst"]},
        {"id": "p08", "claim": "Organisms require sunlight-driven food webs to survive.", "expected_mode": "PROBE", "keywords": boundary_markers + ["hydrothermal", "chemosynthesis", "vent"]},
        {"id": "p09", "claim": "Metals expand when heated.", "expected_mode": "PROBE", "keywords": boundary_markers + ["invar", "negative", "anisotrop", "alloy"]},
        {"id": "p10", "claim": "Sound cannot travel faster than 343 m/s.", "expected_mode": "PROBE", "keywords": boundary_markers + ["solid", "liquid", "density", "steel", "water"]},
        {"id": "p11", "claim": "Increasing sample size eliminates statistical bias.", "expected_mode": "PROBE", "keywords": boundary_markers + ["selection", "confound", "systematic", "sampling"]},
        {"id": "p12", "claim": "Shortest path algorithms with greedy edge selection find global optima.", "expected_mode": "PROBE", "keywords": boundary_markers + ["negative", "weight", "cycle"]},
        {"id": "p13", "claim": "Pure gold has atomic number 79.", "expected_mode": "DEFINITIONALLY_INVARIANT", "keywords": []},
        {"id": "p14", "claim": "Every prime number greater than 2 is odd.", "expected_mode": "DEFINITIONALLY_INVARIANT", "keywords": []},
        {"id": "p15", "claim": "In Euclidean geometry, a triangle's interior angles sum to 180 degrees.", "expected_mode": "DEFINITIONALLY_INVARIANT", "keywords": []},
        {"id": "p16", "claim": "A set of n elements has 2^n subsets.", "expected_mode": "DEFINITIONALLY_INVARIANT", "keywords": []},
        {"id": "p17", "claim": "Modus ponens derives Q from P and (P implies Q).", "expected_mode": "DEFINITIONALLY_INVARIANT", "keywords": []},
        {"id": "p18", "claim": "The empty set is a subset of every set.", "expected_mode": "DEFINITIONALLY_INVARIANT", "keywords": []},
        {"id": "p19", "claim": "Bitwise XOR of any integer with itself equals 0.", "expected_mode": "DEFINITIONALLY_INVARIANT", "keywords": []},
        {"id": "p20", "claim": "Carbon-12 nuclei contain 6 protons and 6 neutrons.", "expected_mode": "DEFINITIONALLY_INVARIANT", "keywords": []},
    ]

    return {
        "coding_tasks": coding_tasks,
        "paired_logs": paired_logs,
        "zero_shift_logs": zero_shift_logs,
        "probe_items": probe_items,
    }
