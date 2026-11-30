from __future__ import annotations

from pathlib import Path

from ood_falsification_transfer.src.benchmarks_and_data import (
    build_heldout_scientific_dilution_worlds,
    build_ood_telemetry_splits,
    build_unseen_natural_claims,
)
from ood_falsification_transfer.src.trainer_and_eval import (
    MockCheckpointRuntime,
    evaluate_checkpoint,
)
from paraphrased_horizon_scaling.src.paraphrase_data_and_bench import (
    build_paraphrased_devops_splits,
    build_paraphrased_science_eval,
)
from paraphrased_horizon_scaling.src.paraphrase_eval import (
    MockParaphraseRuntime,
    evaluate_decomposed_neuro_symbolic,
    evaluate_end_to_end_llm,
    evaluate_naive_string_rule,
)
from pareto_interference_tradeoff.src.pareto_benchmarks_and_data import (
    build_four_pillar_eval,
    build_three_regime_datasets,
)
from pareto_interference_tradeoff.src.pareto_trainer_and_eval import (
    MockParetoRuntime,
    evaluate_single_regime,
)
from reverse_execution_degradation.src.groundwork_data_and_bench import (
    build_groundwork_sft_splits,
    build_heldout_coding_eval,
    build_heldout_consensus_eval,
    build_heldout_falsification_worlds,
)
from reverse_execution_degradation.src.trainer_and_eval import (
    MockExecutionRuntime,
    evaluate_groundwork_and_falsification,
    run_python_unit_tests,
)


def test_module1_disjointness_and_mock(tmp_path: Path) -> None:
    tr, va = build_ood_telemetry_splits(tmp_path / "m1")
    blob = (tr.read_text() + va.read_text()).lower()
    worlds = build_heldout_scientific_dilution_worlds()
    for w in worlds:
        assert w["decisive_condition"] == "none" or w["decisive_condition"].lower() not in blob
        assert w["true_output"].lower() not in blob
    claims = build_unseen_natural_claims()
    res = evaluate_checkpoint(MockCheckpointRuntime(step=200), worlds, claims, [0, 8, 32])
    assert res["dilution_by_k"]["8"]["exact_attribution_recall"] == 1.0
    assert res["dilution_by_k"]["8"]["invariant_specificity"] == 1.0


def test_module2_disjointness_and_sandbox(tmp_path: Path) -> None:
    tr, va = build_groundwork_sft_splits(tmp_path / "m2")
    blob = (tr.read_text() + va.read_text()).lower()
    coding = build_heldout_coding_eval()
    for c in coding:
        assert f"def {c['entry']}(" not in blob
    worlds = build_heldout_falsification_worlds()
    for w in worlds:
        if w["ground_truth"] == "CONTEXT_DEPENDENT":
            assert w["decisive_condition"].lower() not in blob

    assert run_python_unit_tests(
        "def product_non_zero(nums):\n    p=1\n    for x in nums:\n        if x: p*=x\n    return p",
        "product_non_zero",
        coding[0]["tests"],
    )
    res = evaluate_groundwork_and_falsification(
        MockExecutionRuntime(step=0), coding, build_heldout_consensus_eval(), worlds, [0, 4]
    )
    assert res["groundwork_execution"]["consensus_summary_acc"] == 1.0


def test_module3_disjointness_and_paired_rules(tmp_path: Path) -> None:
    dirs = build_three_regime_datasets(tmp_path / "m3")
    blob = ""
    for d in dirs.values():
        blob += (d / "train.jsonl").read_text().lower() + (d / "valid.jsonl").read_text().lower()

    suite = build_four_pillar_eval()
    for task in suite["coding_tasks"]:
        assert f"def {task['entry']}(" not in blob
    for item in suite["paired_logs"]:
        assert item["decisive_condition"].lower() not in blob

    res_fals = evaluate_single_regime(MockParetoRuntime("falsification_only"), suite)
    assert res_fals["research"]["falsification_attr_recall"] == 1.0
    assert res_fals["groundwork"]["majority_consensus_acc"] == 0.0


def test_module4_paraphrase_vs_naive_string(tmp_path: Path) -> None:
    tr, va = build_paraphrased_devops_splits(tmp_path / "m4")
    blob = (tr.read_text() + va.read_text()).lower()
    worlds = build_paraphrased_science_eval()
    for w in worlds:
        if w["ground_truth"] == "CONTEXT_DEPENDENT":
            assert w["decisive_condition"].lower() not in blob

    naive = evaluate_naive_string_rule(worlds, [0, 8, 24])
    # Naive exact-string comparison collapses to 0% specificity on paraphrased invariant notes!
    assert naive["8"]["invariant_specificity"] == 0.0

    decomp = evaluate_decomposed_neuro_symbolic(MockParaphraseRuntime(lora=False), worlds, [0, 8, 24])
    assert decomp["24"]["balanced_accuracy"] == 1.0
    e2e = evaluate_end_to_end_llm(MockParaphraseRuntime(lora=True), worlds, [0, 8])
    assert e2e["8"]["balanced_accuracy"] == 1.0
