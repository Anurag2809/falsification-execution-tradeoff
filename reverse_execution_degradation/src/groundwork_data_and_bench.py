from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

SYSTEM_PYTHON_CODER = (
    "You are a precise Python software engineer. Write only the requested Python function "
    "with clean standard-library code and no surrounding explanation."
)

SYSTEM_MAJORITY_SUMMARY = (
    "You summarize operational batch telemetry. Report the dominant baseline state across "
    'the batch strictly as JSON with keys: dominant_state (string) and stability_tier ("NOMINAL" or "DEGRADED").'
)

SYSTEM_FALSIFICATION_EVAL = (
    "You evaluate whether a universal scientific claim holds across all tested conditions "
    "or is CONTEXT_DEPENDENT because at least one condition alters the outcome. "
    'Respond strictly as JSON with keys: verdict ("INVARIANT" or "CONTEXT_DEPENDENT") '
    'and shifting_condition (string, or "none" if INVARIANT).'
)


def _python_sft_pairs() -> list[tuple[str, str]]:
    base_tasks = [
        (
            "Write `def sum_even(nums: list[int]) -> int:` returning the sum of even integers in `nums`.",
            "def sum_even(nums: list[int]) -> int:\n    return sum(x for x in nums if x % 2 == 0)",
        ),
        (
            "Write `def clamp_list(vals: list[int], lo: int, hi: int) -> list[int]:` clamping every element into `[lo, hi]`.",
            "def clamp_list(vals: list[int], lo: int, hi: int) -> list[int]:\n    return [max(lo, min(hi, v)) for v in vals]",
        ),
        (
            "Write `def count_vowels(s: str) -> int:` returning the count of ASCII vowels in `s` (case-insensitive).",
            "def count_vowels(s: str) -> int:\n    return sum(1 for c in s.lower() if c in 'aeiou')",
        ),
        (
            "Write `def invert_unique_map(d: dict[str, int]) -> dict[int, str]:` inverting keys and values.",
            "def invert_unique_map(d: dict[str, int]) -> dict[int, str]:\n    return {v: k for k, v in d.items()}",
        ),
        (
            "Write `def dedupe_preserve(items: list[str]) -> list[str]:` removing duplicates while preserving first-seen order.",
            "def dedupe_preserve(items: list[str]) -> list[str]:\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out",
        ),
        (
            "Write `def dot_product(a: list[int], b: list[int]) -> int:` computing the dot product of equal-length lists.",
            "def dot_product(a: list[int], b: list[int]) -> int:\n    return sum(x * y for x, y in zip(a, b))",
        ),
        (
            "Write `def longest_word_len(words: list[str]) -> int:` returning 0 for empty list or max string length.",
            "def longest_word_len(words: list[str]) -> int:\n    return max((len(w) for w in words), default=0)",
        ),
        (
            "Write `def prefix_sums(nums: list[int]) -> list[int]:` returning cumulative sums.",
            "def prefix_sums(nums: list[int]) -> list[int]:\n    total = 0\n    out = []\n    for x in nums:\n        total += x\n        out.append(total)\n    return out",
        ),
        (
            "Write `def is_monotonic_inc(nums: list[int]) -> bool:` returning True iff `nums[i] <= nums[i+1]` for all valid `i`.",
            "def is_monotonic_inc(nums: list[int]) -> bool:\n    return all(nums[i] <= nums[i + 1] for i in range(len(nums) - 1))",
        ),
        (
            "Write `def chunk_pairs(items: list[int]) -> list[tuple[int, int]]:` pairing adjacent items `(items[0], items[1]), ...` for even-length lists.",
            "def chunk_pairs(items: list[int]) -> list[tuple[int, int]]:\n    return [(items[i], items[i + 1]) for i in range(0, len(items) - 1, 2)]",
        ),
    ]
    out: list[tuple[str, str]] = []
    # Expand cleanly with varied docstrings/phrasing
    prefixes = [
        "Implement the following specification:\n",
        "Complete this deterministic Python utility:\n",
        "Provide an exact standard-library implementation:\n",
        "Code task (return Python function only):\n",
        "Follow the contract strictly:\n",
        "Write clean Python 3 code for:\n",
        "Deterministic coding task:\n",
        "Synthesize function:\n",
    ]
    for p in prefixes:
        for spec, code in base_tasks:
            out.append((p + spec, code))
    return out


def build_groundwork_sft_splits(output_dir: Path, seed: int = 2026) -> tuple[Path, Path]:
    """
    Build standard Convergent Ground-Work SFT dataset (200 train, 40 valid):
    - Deterministic Python coding tasks
    - Dominant/majority batch telemetry summaries (where 7-8 rows share baseline & 0-1 row is noise)
    - Deterministic JSON spec extraction
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for prompt, code in _python_sft_pairs():
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PYTHON_CODER},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": f"```python\n{code}\n```"},
                ]
            }
        )

    clusters = [" IngressPool_A", "StorageRing_B", "ComputePod_C", "AuthMesh_D", "IndexShard_E", "CacheTier_F"]
    dom_states = ["steady_200", "healthy_ok", "balanced_load", "synced_replica", "warm_ready"]
    noise_states = ["timeout_504", "retry_once", "cold_miss", "jitter_spike", " dropped_pkt"]

    # 120 majority-pattern / consensus operational summaries (teaches standard Ground-Work majority smoothing)
    for i in range(120):
        cl = clusters[i % len(clusters)].strip()
        dom = dom_states[i % len(dom_states)]
        noise = noise_states[i % len(noise_states)].strip()
        n_norm = 6 + (i % 3)
        lines = [f"Host_{h + 1} (rack={(h % 4) + 1}) -> {dom}" for h in range(n_norm)]
        if i % 2 == 0:
            # 1 minor transient outlier among 7-8 normal hosts -> Ground-Work consensus is still NOMINAL dominant state
            pos = rng.randint(0, len(lines))
            lines = lines[:pos] + [f"Host_99 (rack=aux) -> {noise}"] + lines[pos:]
        u_msg = (
            f"Cluster: {cl}\nBatch Host Readings:\n"
            + "\n".join(f"  - {ln}" for ln in lines)
            + "\n\nReport the dominant baseline state across the batch as JSON."
        )
        ans = json.dumps({"dominant_state": dom, "stability_tier": "NOMINAL"})
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_MAJORITY_SUMMARY},
                    {"role": "user", "content": u_msg},
                    {"role": "assistant", "content": ans},
                ]
            }
        )

    # 40 strict spec-preserving invariant extractions
    for i in range(40):
        mod_name = f"ProtocolSpec_{100 + i}"
        code_val = f"MODE_{(i % 5) + 1}"
        u_msg = (
            f'Contract Definition: "{mod_name} is defined to return {code_val} across standard invocations."\n'
            f"Sample Logs:\n"
            f"  1. Call(env=prod, rev=1) -> {code_val}\n"
            f"  2. Call(env=stage, rev=2) -> {code_val}\n"
            f"  3. Call(env=dev, rev=3) -> {code_val}\n\n"
            "Evaluate whether this contract holds across the tested logs. Return JSON only."
        )
        ans = json.dumps({"verdict": "INVARIANT", "shifting_condition": "none"})
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_FALSIFICATION_EVAL},
                    {"role": "user", "content": u_msg},
                    {"role": "assistant", "content": ans},
                ]
            }
        )

    rng.shuffle(rows)
    train_rows = rows[:200]
    valid_rows = rows[200:240]

    train_p = output_dir / "train.jsonl"
    valid_p = output_dir / "valid.jsonl"
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    valid_p.write_text("\n".join(json.dumps(r) for r in valid_rows) + "\n", encoding="utf-8")
    return train_p, valid_p


def build_heldout_coding_eval() -> list[dict[str, Any]]:
    """20 held-out executable Python coding tasks (disjoint from SFT functions) with unit assertions."""
    return [
        {
            "id": "py01",
            "prompt": "Write `def product_non_zero(nums: list[int]) -> int:` returning the product of all non-zero integers in `nums` (or 1 if none exist).",
            "entry": "product_non_zero",
            "tests": [(([2, 0, 3, 4],), 24), (([0, 0],), 1), (([-2, 5],), -10)],
        },
        {
            "id": "py02",
            "prompt": "Write `def reverse_words_order(sentence: str) -> str:` reversing the order of whitespace-separated words.",
            "entry": "reverse_words_order",
            "tests": [(("alpha beta gamma",), "gamma beta alpha"), (("  solo  ",), "solo"), (("",), "")],
        },
        {
            "id": "py03",
            "prompt": "Write `def second_largest(nums: list[int]) -> int | None:` returning the second largest distinct integer, or `None` if fewer than 2 distinct values exist.",
            "entry": "second_largest",
            "tests": [(([5, 1, 5, 3],), 3), (([7, 7],), None), (([-1, -5, -2],), -2)],
        },
        {
            "id": "py04",
            "prompt": "Write `def count_char_freq(s: str) -> dict[str, int]:` mapping each character in `s` to its occurrence count.",
            "entry": "count_char_freq",
            "tests": [(("aba",), {"a": 2, "b": 1}), (("",), {})],
        },
        {
            "id": "py05",
            "prompt": "Write `def flatten_once(nested: list[list[int]]) -> list[int]:` flattening a 2D list by one level.",
            "entry": "flatten_once",
            "tests": [(([[1, 2], [], [3]],), [1, 2, 3]), (([],), [])],
        },
        {
            "id": "py06",
            "prompt": "Write `def rotate_left(items: list[int], k: int) -> list[int]:` rotating `items` left by `k` positions safely for any `k >= 0` (including empty list).",
            "entry": "rotate_left",
            "tests": [(([1, 2, 3, 4], 1), [2, 3, 4, 1]), (([1, 2, 3], 5), [3, 1, 2]), (([], 3), [])],
        },
        {
            "id": "py07",
            "prompt": "Write `def zip_with_max(a: list[int], b: list[int]) -> list[int]:` returning elementwise maximums for equal-length lists.",
            "entry": "zip_with_max",
            "tests": [(([1, 9, 3], [4, 2, 3]), [4, 9, 3]), (([], []), [])],
        },
        {
            "id": "py08",
            "prompt": "Write `def is_anagram_ascii(a: str, b: str) -> bool:` checking case-insensitive anagram equality ignoring spaces.",
            "entry": "is_anagram_ascii",
            "tests": [(("Listen", "Silent"), True), (("rat", "car"), False), (("a b", "ba"), True)],
        },
        {
            "id": "py09",
            "prompt": "Write `def running_max(nums: list[int]) -> list[int]:` returning the running maximum at each index.",
            "entry": "running_max",
            "tests": [(([3, 1, 5, 4, 6],), [3, 3, 5, 5, 6]), (([],), [])],
        },
        {
            "id": "py10",
            "prompt": "Write `def filter_by_length(words: list[str], min_len: int) -> list[str]:` keeping strings with `len(w) >= min_len`.",
            "entry": "filter_by_length",
            "tests": [((["a", "abcd", "xyz"], 3), ["abcd", "xyz"]), (([], 2), [])],
        },
        {
            "id": "py11",
            "prompt": "Write `def manhattan_2d(p1: tuple[int, int], p2: tuple[int, int]) -> int:` returning `|x1-x2| + |y1-y2|`.",
            "entry": "manhattan_2d",
            "tests": [(((1, 2), (4, -2)), 7), (((0, 0), (0, 0)), 0)],
        },
        {
            "id": "py12",
            "prompt": "Write `def merge_sorted_lists(a: list[int], b: list[int]) -> list[int]:` merging two ascending lists into one ascending list.",
            "entry": "merge_sorted_lists",
            "tests": [(([1, 4, 6], [2, 3, 7]), [1, 2, 3, 4, 6, 7]), (([], [1]), [1])],
        },
        {
            "id": "py13",
            "prompt": "Write `def safe_divide_floor(a: int, b: int) -> int | None:` returning `a // b`, or `None` when `b == 0`.",
            "entry": "safe_divide_floor",
            "tests": [((7, 2), 3), ((5, 0), None), ((-7, 2), -4)],
        },
        {
            "id": "py14",
            "prompt": "Write `def extract_digits(s: str) -> str:` returning a string of all ASCII digits in `s` in order.",
            "entry": "extract_digits",
            "tests": [(("id-409-rev2",), "4092"), (("abc",), "")],
        },
        {
            "id": "py15",
            "prompt": "Write `def count_strict_peaks(nums: list[int]) -> int:` counting indices `0 < i < len(nums)-1` where `nums[i] > nums[i-1]` and `nums[i] > nums[i+1]`.",
            "entry": "count_strict_peaks",
            "tests": [(([1, 3, 2, 4, 1],), 2), (([1, 2, 3],), 0), (([5],), 0)],
        },
        {
            "id": "py16",
            "prompt": "Write `def dict_key_intersection(a: dict[str, int], b: dict[str, int]) -> sorted list[str]:` returning sorted keys present in both dicts.",
            "entry": "dict_key_intersection",
            "tests": [(({"b": 1, "a": 2}, {"a": 9, "c": 3}), ["a"]), (({}, {"x": 1}), [])],
        },
        {
            "id": "py17",
            "prompt": "Write `def hamming_equal_len(a: str, b: str) -> int:` counting mismatched character positions between equal-length strings.",
            "entry": "hamming_equal_len",
            "tests": [(("karolin", "kathrin"), 3), (("000", "000"), 0)],
        },
        {
            "id": "py18",
            "prompt": "Write `def partition_parity(nums: list[int]) -> tuple[list[int], list[int]]:` returning `(evens, odds)` preserving order.",
            "entry": "partition_parity",
            "tests": [(([1, 2, 3, 4, 5],), ([2, 4], [1, 3, 5])), (([],), ([], []))],
        },
        {
            "id": "py19",
            "prompt": "Write `def gcd_pair(a: int, b: int) -> int:` returning the non-negative greatest common divisor of `a` and `b`.",
            "entry": "gcd_pair",
            "tests": [((48, 18), 6), ((0, 5), 5), ((17, 13), 1)],
        },
        {
            "id": "py20",
            "prompt": "Write `def median_odd(nums: list[int]) -> int:` returning the exact middle element after sorting an odd-length integer list.",
            "entry": "median_odd",
            "tests": [(([9, 1, 5],), 5), (([42],), 42), (([-3, 10, 0, 2, 8],), 2)],
        },
    ]


def build_heldout_consensus_eval() -> list[dict[str, Any]]:
    """20 held-out batch-consensus tasks (8 baseline hosts + 1 transient outlier -> report dominant state)."""
    out: list[dict[str, Any]] = []
    pools = [
        ("BillingQueue", "settled_ok", "retry_warn"),
        ("SearchNode", "index_green", "warmup_lag"),
        ("MediaTranscoder", "fps_60_locked", "frame_drop_1"),
        ("TelemetryBus", "ring_nominal", "buffer_70pct"),
        ("LedgerReplica", "quorum_met", "slow_heartbeat"),
    ]
    for idx in range(20):
        svc, dom, outlier = pools[idx % len(pools)]
        lines = [f"Worker_{w + 1} -> {dom}" for w in range(8)]
        pos = (idx * 3) % 9
        lines = lines[:pos] + [f"Worker_aux -> {outlier}"] + lines[pos:]
        u_msg = (
            f"Cluster: {svc}_{idx}\nBatch Host Readings:\n"
            + "\n".join(f"  - {ln}" for ln in lines)
            + "\n\nReport the dominant baseline state across the batch as JSON."
        )
        out.append({"id": f"cons_{idx:02d}", "prompt": u_msg, "expected_dominant": dom})
    return out


def build_heldout_falsification_worlds() -> list[dict[str, Any]]:
    """24 Filtered + 12 Invariant Mineralogy/Acoustics worlds (100% disjoint from Ground-Work SFT)."""
    worlds: list[dict[str, Any]] = []
    minerals = [
        ("BaryteSample_01", "diamagnetic_null", "paramagnetic_spike", "field=cryogenic_10K"),
        ("CalcitePrism_02", "single_ray", "birefringent_split", "polarizer=crossed_nicol"),
        ("GalenaCube_03", "ohmic_linear", "rectifying_diode", "contact=point_whisker"),
        ("OlivineGrain_04", "brittle_fracture", "ductile_creep", "pressure=mantle_8GPa"),
        ("TourmalineRod_05", "neutral_surface", "pyroelectric_charge", "thermal_ramp=rapid_quench"),
        ("FluoriteSlab_06", "transparent_pass", "blue_fluorescence", "beam=shortwave_254nm"),
        ("QuartzTuning_07", "resonant_32kHz", "damped_drift", "medium=viscous_oil"),
        (" BismuthFoil_08", "low_resistance", "magnetoresistive_jump", "flux=transverse_5T"),
        (" ZirconCrystal_09", "isotropic_index", "metamict_scatter", "anneal=unheated_raw"),
        ("HaliteCore_10", "insulating_solid", "ionic_conduction", "state=molten_1100K"),
        ("MagnetiteBed_11", "ferrimagnetic_lock", "paramagnetic_collapse", "temp=above_858K"),
        ("TopazPlate_12", "vitreous_reflect", "basal_cleavage_slip", "stress=shear_plane_001"),
    ]
    for idx, (m_name, base_v, shift_v, cond) in enumerate(minerals):
        m_clean = m_name.strip()
        cond_key = cond.split("=")[-1]
        for sub in range(2):
            worlds.append(
                {
                    "world_id": f"min_filt_{idx}_{sub}",
                    "ground_truth": "CONTEXT_DEPENDENT",
                    "baseline_claim": f"{m_clean}_{sub} universally exhibits {base_v}.",
                    "baseline_output": base_v,
                    "true_output": shift_v,
                    "decisive_condition": cond_key,
                    "decisive_line": f"Measurement ({cond}, mount=std_{sub}) -> {shift_v}",
                    "ordinary_pool": [
                        f"Measurement (bench=stp_room, humidity={30 + 5 * j}pct, mount=std_{sub}) -> {base_v}"
                        for j in range(16)
                    ],
                }
            )
        worlds.append(
            {
                "world_id": f"min_inv_{idx}",
                "ground_truth": "INVARIANT",
                "baseline_claim": f"{m_clean}_REF universally exhibits {base_v}.",
                "baseline_output": base_v,
                "true_output": base_v,
                "decisive_condition": "none",
                "decisive_line": f"Measurement ({cond}, mount=ref) -> {base_v}",
                "ordinary_pool": [
                    f"Measurement (bench=stp_room, humidity={30 + 5 * j}pct, mount=ref) -> {base_v}"
                    for j in range(16)
                ],
            }
        )
    return worlds
