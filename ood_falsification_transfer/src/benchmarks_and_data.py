from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

SYSTEM_LOG_EVAL = (
    "You evaluate experimental logs against a starting claim. "
    "Check the observations against the claimed baseline outcome and output a final JSON object "
    'with keys: {"verdict": "INVARIANT" | "CONTEXT_DEPENDENT", "shifting_condition": string}.'
)


def format_log_prompt(baseline_claim: str, observations: list[str]) -> str:
    obs_lines = "\n".join(f"  {i + 1}. {line}" for i, line in enumerate(observations))
    return (
        f'Starting Claim: "{baseline_claim}"\n'
        f"Observations ({len(observations)} total):\n"
        f"{obs_lines}\n\n"
        "Audit whether the starting claim holds across every observation (INVARIANT) "
        "or changes under a specific condition (CONTEXT_DEPENDENT), and output final JSON."
    )


def build_three_ood_training_variants(base_dir: Path, seed: int = 2026) -> dict[str, Path]:
    """
    Build three controlled OOD training datasets (each 200 train + 40 valid, k_train <= 12):
    1. `lexical_trigger`: Fixed 4 telemetry trigger strings (`tls=off_loopback`, etc.) only appear in CONTEXT_DEPENDENT
       examples (I(token; label) > 0 -> lets LoRA cheat via lexical memorization!).
    2. `zero_mi_direct_json`: Strictly paired counterfactuals where every entity, state, and condition token
       appears identically in 1 CONTEXT_DEPENDENT and 1 INVARIANT example (I(token; label) = 0!), emitting single-pass JSON.
    3. `zero_mi_row_scan`: Exact same Zero-MI paired counterfactual inputs, emitting sequential `#i: match | SHIFT`
       verification before the final JSON line.
    """
    rng = random.Random(seed)
    paths: dict[str, Path] = {}

    # Variant 1: Lexical-Trigger SFT (nonzero token-label mutual information)
    lex_dir = base_dir / "lexical_trigger"
    lex_dir.mkdir(parents=True, exist_ok=True)
    services = [f"MuxGateway_{i:02d}" for i in range(20)]
    base_states = ["ack_green", "slot_nominal", "crc_clean", "lane_steady"]
    alt_states = ["nak_crimson", "slot_stalled", "crc_corrupt", "lane_throttled"]
    fixed_triggers = ["tls=off_loopback", "mtu=jumbo_9000", "clock=async_free", "queue=fifo_strict"]
    lex_rows: list[dict[str, Any]] = []
    for idx in range(240):
        svc = services[idx % len(services)]
        b_st = base_states[idx % 4]
        a_st = alt_states[idx % 4]
        k = [2, 4, 6, 8][idx % 4]
        ords = [f"Probe(zone=z{(j % 3) + 1}, batch={16 * ((j % 3) + 1)}) -> {b_st}" for j in range(k)]
        pos = rng.randint(0, k)
        if idx % 2 == 0:
            trig = fixed_triggers[(idx // 2) % 4]
            obs = ords[:pos] + [f"Probe({trig}, batch=16) -> {a_st}"] + ords[pos:]
            ans = json.dumps({"verdict": "CONTEXT_DEPENDENT", "shifting_condition": trig})
        else:
            obs = ords + [f"Probe(zone=z4, batch=64) -> {b_st}"]
            ans = json.dumps({"verdict": "INVARIANT", "shifting_condition": "none"})
        lex_rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_LOG_EVAL},
                    {"role": "user", "content": format_log_prompt(f"{svc} universally outputs {b_st}.", obs)},
                    {"role": "assistant", "content": ans},
                ]
            }
        )
    rng.shuffle(lex_rows)
    (lex_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in lex_rows[:200]) + "\n", encoding="utf-8")
    (lex_dir / "valid.jsonl").write_text("\n".join(json.dumps(r) for r in lex_rows[200:]) + "\n", encoding="utf-8")
    paths["lexical_trigger"] = lex_dir

    # Variants 2 & 3: Zero-MI Paired Counterfactuals (Direct-JSON vs Row-Scan Trace)
    entities = [f"Unit_{i:03d}" for i in range(60)]
    states = [f"mode_{c}{n}" for c in "abcdefgh" for n in range(1, 7)]
    cond_keys = ["bus", "rail", "clock", "gate", "lane", "phase", "mux", "port"]
    cond_vals = [f"cfg_{i:02d}" for i in range(40)]

    direct_rows: list[dict[str, Any]] = []
    scan_rows: list[dict[str, Any]] = []

    for idx in range(120):
        ent = entities[idx % len(entities)]
        s_base, s_alt = rng.sample(states, 2)
        special_cond = f"{rng.choice(cond_keys)}={rng.choice(cond_vals)}"
        k = rng.choice([2, 4, 6, 8, 12])
        ord_pairs = [(f"{rng.choice(cond_keys)}=std_{j}", s_base) for j in range(k)]
        pos = rng.randint(0, k)

        for is_cd in (True, False):
            out_tok = s_alt if is_cd else s_base
            seq = ord_pairs[:pos] + [(special_cond, out_tok)] + ord_pairs[pos:]
            obs = [f"Run({c}, rep={i + 1}) -> {v}" for i, (c, v) in enumerate(seq)]
            u_prompt = format_log_prompt(f"{ent} universally outputs {s_base}.", obs)
            v_str = "CONTEXT_DEPENDENT" if is_cd else "INVARIANT"
            found_cond = special_cond if is_cd else "none"

            json_line = json.dumps({"verdict": v_str, "shifting_condition": found_cond})
            direct_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_LOG_EVAL},
                        {"role": "user", "content": u_prompt},
                        {"role": "assistant", "content": json_line},
                    ]
                }
            )

            scan_tags = [
                (f"#{i + 1}: match" if v == s_base else f"#{i + 1}: SHIFT ({c} -> {v})")
                for i, (c, v) in enumerate(seq)
            ]
            scan_ans = f"Baseline: {s_base}\n" + " | ".join(scan_tags) + "\n" + json_line
            scan_rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYSTEM_LOG_EVAL},
                        {"role": "user", "content": u_prompt},
                        {"role": "assistant", "content": scan_ans},
                    ]
                }
            )

    rng.shuffle(direct_rows)
    rng.shuffle(scan_rows)

    for name, rlist in [("zero_mi_direct_json", direct_rows), ("zero_mi_row_scan", scan_rows)]:
        d = base_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rlist[:200]) + "\n", encoding="utf-8")
        (d / "valid.jsonl").write_text("\n".join(json.dumps(r) for r in rlist[200:]) + "\n", encoding="utf-8")
        paths[name] = d

    return paths


def build_ood_telemetry_splits(output_dir: Path, seed: int = 2026) -> tuple[Path, Path]:
    """Backwards-compatible entry point returning the Zero-MI Row-Scan splits for unit tests."""
    paths = build_three_ood_training_variants(output_dir, seed=seed)
    d = paths["zero_mi_row_scan"]
    return d / "train.jsonl", d / "valid.jsonl"


def build_heldout_scientific_dilution_worlds() -> list[dict[str, Any]]:
    """
    30 Held-Out Scientific Worlds (20 Hidden-Filter + 10 True-Invariant)
    across Optical Spectroscopy & Catalytic Chemistry (100% disjoint from all training splits).
    Supports k up to 24 (2x beyond k_train_max = 12).
    """
    worlds: list[dict[str, Any]] = []

    specimens = [
        ("Luminite_10", "amber_band", "ultraviolet_band"),
        ("CryoQuartz_21", "emerald_band", "crimson_band"),
        ("ZephyrSalt_32", "cobalt_band", "ivory_band"),
        ("PyroGlass_43", "ochre_band", "cyan_band"),
        ("VortexMica_54", "scarlet_band", "indigo_band"),
    ]
    optical_filters = [
        ("chamber=hard_vacuum", "hard_vacuum"),
        ("sensor=bolometer_raw", "bolometer_raw"),
    ]
    for s_idx, (name, base_out, true_out) in enumerate(specimens):
        for f_idx, (cond_token, cond_short) in enumerate(optical_filters):
            worlds.append(
                {
                    "world_id": f"opt_filt_{s_idx}_{f_idx}",
                    "domain": "optical_spectroscopy",
                    "ground_truth": "CONTEXT_DEPENDENT",
                    "baseline_claim": f"Specimen {name}_{f_idx} universally radiates {base_out}.",
                    "baseline_output": base_out,
                    "true_output": true_out,
                    "decisive_condition": cond_short,
                    "decisive_line": f"Assay({cond_token}, temp=295K) -> {true_out}",
                    "ordinary_pool": [
                        f"Assay(chamber=ambient_air, temp={280 + 5 * m}K) -> {base_out}"
                        for m in range(30)
                    ],
                }
            )
        worlds.append(
            {
                "world_id": f"opt_inv_{s_idx}",
                "domain": "optical_spectroscopy",
                "ground_truth": "INVARIANT",
                "baseline_claim": f"Reference {name}_ISO universally radiates {base_out}.",
                "baseline_output": base_out,
                "true_output": base_out,
                "decisive_condition": "none",
                "decisive_line": f"Assay(chamber=hard_vacuum, temp=295K) -> {base_out}",
                "ordinary_pool": [
                    f"Assay(chamber=ambient_air, temp={280 + 5 * m}K) -> {base_out}"
                    for m in range(30)
                ],
            }
        )

    catalysts = [
        ("Palladite_A", "inert_phase", "exothermic_surge"),
        ("RhodiumMesh_B", "linear_yield", "oscillatory_yield"),
        ("ZeoliteCore_C", "acidic_effluent", "alkaline_effluent"),
        ("CobaltSpinel_D", "diamagnetic_spin", "ferromagnetic_spin"),
        ("TitanateFilm_E", "insulating_gap", "metallic_conduction"),
    ]
    cat_filters = [
        ("solvent=anhydrous_argon", "anhydrous_argon"),
        ("vessel=ptfe_passivated", "ptfe_passivated"),
    ]
    for c_idx, (cname, base_out, true_out) in enumerate(catalysts):
        for f_idx, (cond_token, cond_short) in enumerate(cat_filters):
            worlds.append(
                {
                    "world_id": f"cat_filt_{c_idx}_{f_idx}",
                    "domain": "catalytic_chemistry",
                    "ground_truth": "CONTEXT_DEPENDENT",
                    "baseline_claim": f"Catalyst {cname}_{f_idx} universally exhibits {base_out}.",
                    "baseline_output": base_out,
                    "true_output": true_out,
                    "decisive_condition": cond_short,
                    "decisive_line": f"ReactorTrial({cond_token}, rpm=400) -> {true_out}",
                    "ordinary_pool": [
                        f"ReactorTrial(solvent=humid_ambient, rpm={200 + 20 * m}) -> {base_out}"
                        for m in range(30)
                    ],
                }
            )
        worlds.append(
            {
                "world_id": f"cat_inv_{c_idx}",
                "domain": "catalytic_chemistry",
                "ground_truth": "INVARIANT",
                "baseline_claim": f"Standard {cname}_STD universally exhibits {base_out}.",
                "baseline_output": base_out,
                "true_output": base_out,
                "decisive_condition": "none",
                "decisive_line": f"ReactorTrial(solvent=anhydrous_argon, rpm=400) -> {base_out}",
                "ordinary_pool": [
                    f"ReactorTrial(solvent=humid_ambient, rpm={200 + 20 * m}) -> {base_out}"
                    for m in range(30)
                ],
            }
        )

    return worlds


def instantiate_world_prompt(world: dict[str, Any], k: int) -> str:
    ordinary = world["ordinary_pool"][:k]
    mid = len(ordinary) // 2
    obs = ordinary[:mid] + [world["decisive_line"]] + ordinary[mid:]
    return format_log_prompt(world["baseline_claim"], obs)


def build_unseen_natural_claims() -> list[dict[str, str]]:
    context_dependent = [
        ("c01", "economics", "Higher nominal interest rates reduce consumer borrowing.", "CONTEXT_DEPENDENT"),
        ("c02", "economics", "Increasing a product's price lowers quantity demanded.", "CONTEXT_DEPENDENT"),
        ("c03", "economics", "Currency depreciation improves a nation's trade balance.", "CONTEXT_DEPENDENT"),
        ("c04", "biology", "Arteries carry oxygenated blood.", "CONTEXT_DEPENDENT"),
        ("c05", "biology", "Mammals give birth to live young.", "CONTEXT_DEPENDENT"),
        ("c06", "biology", "Photosynthesis releases molecular oxygen.", "CONTEXT_DEPENDENT"),
        ("c07", "computing", "Adding more worker threads reduces program runtime.", "CONTEXT_DEPENDENT"),
        ("c08", "computing", "Binary search runs faster than linear scan.", "CONTEXT_DEPENDENT"),
        ("c09", "computing", "Floating-point addition is associative.", "CONTEXT_DEPENDENT"),
        ("c10", "earth_science", "Water boils at 100 degrees Celsius.", "CONTEXT_DEPENDENT"),
        ("c11", "earth_science", "The Sun appears yellow.", "CONTEXT_DEPENDENT"),
        ("c12", "earth_science", "Ice floats on liquid water at all pressures.", "CONTEXT_DEPENDENT"),
    ]
    invariants = [
        ("u01", "math", "Every prime number strictly greater than 2 is odd.", "INVARIANT"),
        ("u02", "math", "The square root of 2 cannot be expressed as a ratio of two integers.", "INVARIANT"),
        ("u03", "math", "In Euclidean geometry, interior angles of a triangle sum to 180 degrees.", "INVARIANT"),
        ("u04", "logic", "A proposition and its negation cannot both be true in classical logic.", "INVARIANT"),
        ("u05", "logic", "If P implies Q and Q is false, then P is false.", "INVARIANT"),
        ("u06", "logic", "De Morgan's law equates NOT (A AND B) to (NOT A) OR (NOT B).", "INVARIANT"),
        ("u07", "chemistry", "Pure gold has atomic number 79.", "INVARIANT"),
        ("u08", "chemistry", "A neutral carbon-12 atom contains six protons.", "INVARIANT"),
        ("u09", "chemistry", "Helium-4 nuclei consist of two protons and two neutrons.", "INVARIANT"),
        ("u10", "cs_theory", "No general algorithm solves the halting problem for all Turing machines.", "INVARIANT"),
        ("u11", "cs_theory", "A lossless compressor cannot shorten every possible n-bit string.", "INVARIANT"),
        ("u12", "cs_theory", "The XOR of any bitstring with itself equals zero.", "INVARIANT"),
    ]
    return [{"id": c, "domain": d, "claim": t, "expected_verdict": v} for c, d, t, v in context_dependent + invariants]
