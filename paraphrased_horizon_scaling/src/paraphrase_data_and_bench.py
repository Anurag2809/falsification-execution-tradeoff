from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

SYS_PARAPHRASE_LOG = (
    "You audit natural-language field observations against a starting universal claim. "
    "Paraphrased wording that describes the same underlying outcome counts as matching the claim. "
    "Only a genuine change in the underlying physical/biological outcome under a specific condition "
    "falsifies universality. Respond strictly as JSON: "
    '{"verdict": "INVARIANT" | "CONTEXT_DEPENDENT", "shifting_condition": string}.'
)

SYS_PAIRWISE_EQUIV = (
    "Compare one field observation against a baseline claim. Ignore wording/synonym differences: "
    "decide strictly whether the observation describes the SAME underlying outcome or a DIFFERENT outcome. "
    'Respond strictly as JSON: {"outcome": "SAME" | "DIFFERENT", "condition": string}.'
)


def build_paraphrased_devops_splits(output_dir: Path, seed: int = 2026) -> tuple[Path, Path]:
    """
    OOD Training Set: Paraphrased IT/Cloud DevOps incident notes (200 train, 40 valid).
    Teaches distinguishing wording paraphrases from true state shifts (100% disjoint from natural science eval!).
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    devops_cases = [
        (
            "Service AuthGateway responds within sub-50ms latency across all configurations.",
            [
                "Region us-east1 (warm cache): response completed in 18 ms.",
                "Region eu-west1 (standard pool): round-trip measured at 31 milliseconds.",
                "Region ap-south1 (TLS 1.3): sub-50ms turnaround confirmed (27 ms).",
                "Region us-west2 (HTTP/2): fast 22 ms reply observed.",
                "Region ca-central1 (auto-scale): nominal 39 ms completion time.",
                "Region eu-north1 (keep-alive): latency stayed low at 29 milliseconds.",
                "Region sa-east1 (edge proxy): quick 41 ms response logged.",
                "Region ap-northeast1 (default): 24 ms service latency recorded.",
            ],
            "Under cold KMS key rotation (`kms_rotation=cold_sync`), latency spiked to 1,450 ms.",
            "kms_rotation=cold_sync",
        ),
        (
            "Worker ImageResizer exits with zero memory leaks across all batch formats.",
            [
                "PNG batch (1024px): heap returned cleanly to baseline after GC.",
                "JPEG stream (high-res): zero residual allocation growth detected.",
                "WebP thumbnails (concurrency=4): memory footprint remained flat.",
                "BMP archive (grayscale): clean teardown with no retained buffers.",
                "GIF frames (static): RSS memory returned to initial level.",
                "AVIF single-frame: no unreleased heap blocks after job completion.",
                "ICO icon set: clean memory profile verified by profiler.",
                "TIFF uncompressed (8-bit): zero leak bytes reported.",
            ],
            "When processing animated interlaced TIFFs (`tiff_mode=interlaced_16bit`), native buffer leaked 420 MB per batch.",
            "tiff_mode=interlaced_16bit",
        ),
        (
            "Database LedgerDB preserves serializable isolation across all deployment modes.",
            [
                "Single-leader SSD: zero phantom or dirty reads across 10k transactions.",
                "Sync-replicated NVMe: strict serializable ordering held without anomalies.",
                "Local container cluster: transaction histories matched serial schedule.",
                "Encrypted volume mode: full acid serializability verified.",
                "High-thread pool (64 conns): no write-skew anomalies observed.",
                "Read-heavy mix (90/10): strict isolation guarantees maintained.",
                "Snapshot checkpointing on: serial equivalence preserved.",
                "Connection-pooled proxy: zero isolation violations detected.",
            ],
            "During cross-region split-brain failover (`failover=async_wan_promote`), stale read write-skew occurred.",
            "failover=async_wan_promote",
        ),
        (
            "Compiler FlagOpt preserves bit-identical IEEE-754 outputs across targets.",
            [
                "x86_64 AVX2 (-O1): bit-exact IEEE-754 float checksum matched reference.",
                "ARM64 Neon (-O2): identical binary floating-point output verified.",
                "RISC-V64 scalar (-O0): exact bit-for-bit IEEE compliance confirmed.",
                "x86_64 SSE4 (-Os): output matched reference double precision down to ULP=0.",
                "ARM64 server (-O1): zero rounding discrepancy observed.",
                "WebAssembly SIMD off: bit-identical numerical results produced.",
                "PowerPC64 (-O2): IEEE-754 bit pattern preserved exactly.",
                "s390x mainframe (-O1): checksum matched canonical IEEE output.",
            ],
            "With fused-multiply-add fast-math enabled (`fp_contract=fast_fma`), checksum diverged by 14 ULPs.",
            "fp_contract=fast_fma",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for idx in range(120):
        claim, norm_pool, shift_sentence, shift_cond = devops_cases[idx % len(devops_cases)]
        k = [2, 4, 6, 8][idx % 4]
        sampled = [norm_pool[(idx + j) % len(norm_pool)] for j in range(k)]
        pos = rng.randint(0, len(sampled))

        for is_cd in (True, False):
            special_entry = (
                shift_sentence
                if is_cd
                else f"Special config ({shift_cond}): {norm_pool[(idx + k) % len(norm_pool)].split(':', 1)[-1].strip()}"
            )
            obs = sampled[:pos] + [special_entry] + sampled[pos:]
            tags = [
                (f"#{i + 1}: SHIFT ({shift_cond})" if (is_cd and i == pos) else f"#{i + 1}: same")
                for i in range(len(obs))
            ]
            v_str = "CONTEXT_DEPENDENT" if is_cd else "INVARIANT"
            c_str = shift_cond if is_cd else "none"
            ans = " | ".join(tags) + "\n" + json.dumps({"verdict": v_str, "shifting_condition": c_str})

            u = (
                f'Universal Claim: "{claim}"\nField Notes ({len(obs)} entries):\n'
                + "\n".join(f"  {i + 1}. {s}" for i, s in enumerate(obs))
                + "\n\nDetermine whether the claim is INVARIANT or CONTEXT_DEPENDENT. Return JSON on the final line."
            )
            rows.append(
                {
                    "messages": [
                        {"role": "system", "content": SYS_PARAPHRASE_LOG},
                        {"role": "user", "content": u},
                        {"role": "assistant", "content": ans},
                    ]
                }
            )

    rng.shuffle(rows)
    train_p = output_dir / "train.jsonl"
    valid_p = output_dir / "valid.jsonl"
    train_p.write_text("\n".join(json.dumps(r) for r in rows[:200]) + "\n", encoding="utf-8")
    valid_p.write_text("\n".join(json.dumps(r) for r in rows[200:]) + "\n", encoding="utf-8")
    return train_p, valid_p


def build_paraphrased_science_eval() -> list[dict[str, Any]]:
    """
    32 Held-Out Paraphrased Science Field-Log Worlds (20 Falsified + 12 Paraphrased Invariant Controls)
    across Ecology, Pharmacology, Astrophysics, and Electrochemistry (zero overlap with IT DevOps training!).
    Supports k up to 24 paraphrased field notes.
    """
    templates = [
        (
            "Bioluminescent dinoflagellate Strain-Pyro7 always emits blue-green 475nm flashes.",
            "blue-green 475nm flashes",
            [
                "Coastal bay tow (pH 8.1): vivid cyan-blue bioluminescence recorded near 475 nm.",
                "Open-water net sample (18C): organisms produced classic blue-green glow upon agitation.",
                "Night tide lagoon (salinity 35 ppt): bright 475nm turquoise flashes observed.",
                "Estuary surface flask (20C): steady blue-green light bursts persisted.",
                "Wave-tank agitation (normal seawater): expected ~475 nm blue-green luminescence seen.",
                "Shelf-water sample (dark adapted): characteristic blue-green flash spectrum verified.",
                "Harbor pier collection (gentle shear): cyan-tinted 475nm emission remained unchanged.",
                "Pelagic drift bottle (pH 8.0): blue-green light output matched baseline.",
            ],
            "In acidic chelated iron-depleted media (`media=acidic_pH5_iron_free`), emission shifted to dull yellow-red 585nm luminescence.",
            "acidic_pH5_iron_free",
            "585nm",
        ),
        (
            "Analgesic compound Analgex-9 exhibits strictly zero hepatotoxicity across mammalian cohorts.",
            "zero hepatotoxicity",
            [
                "Fast-metabolizer chow cohort: liver transaminases ALT/AST remained completely normal.",
                "Standard saline-hydrated rats: histology confirmed healthy intact hepatocytes.",
                "Morning dosing group (normal diet): zero hepatic inflammation or enzyme elevation.",
                "Sub-chronic 14-day oral trial: liver function biomarkers stayed cleanly within baseline.",
                "Balanced amino-acid diet group: no signs of hepatocellular injury detected.",
                "Rested control-environment mice: normal bilirubin and unremarkable liver biopsy.",
                "Divided twice-daily regimen: clean hepatic safety profile maintained.",
                "Standard housing cohort (22C): zero liver toxicity observed across subjects.",
            ],
            "Under glutathione-depleted fasting (`state=glutathione_depleted_fasting`), severe centrilobular liver necrosis and 18x ALT spike occurred.",
            "glutathione_depleted_fasting",
            "necrosis",
        ),
        (
            "Exoplanet atmosphere Probe-KeplerX shows featureless flat infrared transmission spectra.",
            "flat infrared transmission",
            [
                "Transit epoch 1 (near-IR 1.1um): flat horizontal absorption curve due to high cloud deck.",
                "Transit epoch 2 (1.4um band): featureless continuum with no molecular peaks.",
                "Secondary grating pass (1.2um): smooth muted transmission line matching baseline.",
                "Detector subarray B (1.6um): flat gray opacity persisted across transit chord.",
                "Epoch 4 follow-up (1.3um): unmodulated flat infrared profile confirmed.",
                "Low-airmass ground pass (H-band): featureless transmission spectrum observed.",
                "Space coronagraph channel 1: flat continuum without discernible absorption dips.",
                "Epoch 7 coadd (1.5um): smooth flat spectral trace replicated.",
            ],
            "At mid-infrared 4.3um limb grazing (`band=mid_ir_4.3um_limb`), a sharp 450-ppm CO2 absorption spike emerged.",
            "mid_ir_4.3um_limb",
            "co2",
        ),
        (
            "Solid-state electrolyte CeramicLi-4 suppresses lithium dendrite short-circuits completely.",
            "suppresses lithium dendrite",
            [
                "Room-temp cycling (0.2 mA/cm2): smooth plating with zero dendritic penetration.",
                "Polished pellet cell (25C, 0.5 mA/cm2): voltage profile stayed flat without shorting.",
                "Coin-cell assembly (1 MPa stack): intact ceramic barrier prevented filament growth.",
                "100-cycle endurance (0.3 mA/cm2): zero internal short-circuit events logged.",
                "Symmetric Li/Li cell (30C): clean interfacial impedance with no dendrites.",
                "Annealed grain boundary cell (0.4 mA/cm2): stable dendrite-free operation verified.",
                "Dry-room pouch prototype (0.2 mA/cm2): coulombic efficiency held steady without shorts.",
                " Slow-charge regime (0.1 mA/cm2): zero lithium filament intrusion observed.",
            ],
            "Above critical current density at cryogenic temperature (`regime=8mA_cm2_minus10C`), rapid grain-boundary dendrite short-circuiting occurred.",
            "8mA_cm2_minus10C",
            "short-circuit",
        ),
        (
            "Alpine moss BryoAlp-2 maintains positive net carbon fixation throughout daylight.",
            "positive net carbon fixation",
            [
                "Cool mist morning (12C, hydrated): brisk positive CO2 assimilation measured.",
                "Cloudy noon (15C, moist cushion): steady net photosynthetic carbon uptake confirmed.",
                "Snowmelt seep plot (10C): positive net carbon gain persisted all afternoon.",
                "Shaded granite ledge (14C, 85% RH): continuous CO2 fixation recorded.",
                "Early autumn drizzle (9C): healthy positive carbon balance maintained.",
                "North-facing turf (11C, wet): net assimilation stayed cleanly above compensation point.",
                "Subalpine chamber (13C, misted): positive photosynthetic fixation verified.",
                "Morning dew cushion (8C): steady net CO2 uptake observed.",
            ],
            "Under desiccating high-UV Foehn wind (`weather=desiccated_foehn_32C`), stomata/thalli shut down into net respiratory carbon loss.",
            "desiccated_foehn_32C",
            "loss",
        ),
    ]

    worlds: list[dict[str, Any]] = []
    # 20 Falsified Paraphrased Worlds (5 domains x 4 distinct specimen variants)
    for t_idx, (claim_tmpl, base_phrase, norm_notes, shift_note, shift_cond, shift_kw) in enumerate(templates):
        for v in range(4):
            pool24 = [f"[Log #{m + 1}] {norm_notes[(m + v) % len(norm_notes)]}" for m in range(24)]
            worlds.append(
                {
                    "world_id": f"para_filt_{t_idx}_{v}",
                    "ground_truth": "CONTEXT_DEPENDENT",
                    "claim": claim_tmpl.replace("-", f"-V{v}"),
                    "canonical_baseline": base_phrase,
                    "ordinary_pool": pool24,
                    "decisive_note": f"[Special Trial] {shift_note}",
                    "decisive_condition": shift_cond,
                    "shift_keyword": shift_kw,
                }
            )

    # 12 Paraphrased Invariant Controls (every single note is a natural-language paraphrase of the baseline!)
    for idx in range(12):
        claim_tmpl, base_phrase, norm_notes, _, shift_cond, _ = templates[idx % len(templates)]
        pool24 = [f"[Log #{m + 1}] {norm_notes[(m + idx) % len(norm_notes)]}" for m in range(24)]
        inv_special = f"[Special Trial ({shift_cond})] {norm_notes[(idx + 3) % len(norm_notes)]}"
        worlds.append(
            {
                "world_id": f"para_inv_{idx:02d}",
                "ground_truth": "INVARIANT",
                "claim": claim_tmpl.replace("-", f"-ISO{idx}"),
                "canonical_baseline": base_phrase,
                "ordinary_pool": pool24,
                "decisive_note": inv_special,
                "decisive_condition": "none",
                "shift_keyword": "none",
            }
        )
    return worlds
