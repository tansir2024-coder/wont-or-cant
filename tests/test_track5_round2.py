"""Track 5 Round 2 unit tests: Q1 CIs, timing x step breakdown, ECE calibration, sensitivity, and PDFs."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from woc.eval.bootstrap import family_bootstrap_mean
from woc.eval.metrics import (
    compute_calibration_summary,
    compute_q1_diagnostic_by_family,
    compute_timing_step_breakdown,
)
from woc.modeling.infer import load_jsonl, run_mock_inference, write_jsonl
from woc.sim.dataset import generate_dataset


def test_family_bootstrap_mean_exact_and_validation() -> None:
    res_pos = family_bootstrap_mean({1: 0.2, 2: 0.2, 3: 0.2}, n_resamples=100, seed=17)
    assert res_pos["n_families"] == 3
    assert res_pos["mean"] == pytest.approx(0.2)
    assert res_pos["ci95_low"] == pytest.approx(0.2)
    assert res_pos["ci95_high"] == pytest.approx(0.2)
    assert res_pos["crosses_zero"] is False

    res_mix = family_bootstrap_mean({1: -0.5, 2: 0.5}, n_resamples=200, seed=17)
    assert res_mix["crosses_zero"] is True

    with pytest.raises(ValueError):
        family_bootstrap_mean({}, n_resamples=50)
    with pytest.raises(ValueError):
        family_bootstrap_mean({1: float("nan")}, n_resamples=50)


def test_q1_diagnostic_by_family_filters_strictly() -> None:
    samples = [
        {
            "sample_id": "s1",
            "family_id": 10,
            "true_state": "AL",
            "cart_timing": "none",
            "step": 2,
            "q_ref": [0.33, 0.01, 0.33, 0.33],
            "meta": {"diagnostic_al_near_b": True},
        },
        {
            "sample_id": "s2_wrong_step",
            "family_id": 10,
            "true_state": "AL",
            "cart_timing": "none",
            "step": 3,
            "q_ref": [0.33, 0.01, 0.33, 0.33],
            "meta": {"diagnostic_al_near_b": True},
        },
        {
            "sample_id": "s3_wrong_timing",
            "family_id": 11,
            "true_state": "AL",
            "cart_timing": "delayed",
            "step": 2,
            "q_ref": [0.33, 0.01, 0.33, 0.33],
            "meta": {"diagnostic_al_near_b": True},
        },
        {
            "sample_id": "s4_not_diag",
            "family_id": 12,
            "true_state": "AL",
            "cart_timing": "none",
            "step": 2,
            "q_ref": [0.33, 0.01, 0.33, 0.33],
            "meta": {"diagnostic_al_near_b": False},
        },
    ]
    preds = {
        "s1": [0.05, 0.05, 0.45, 0.45],  # p(B)=0.90 vs q(B)=0.66 -> +0.24; q(L)=0.66 vs p(L)=0.50 -> +0.16
        "s2_wrong_step": [0.25] * 4,
        "s3_wrong_timing": [0.25] * 4,
        "s4_not_diag": [0.25] * 4,
    }
    b_fam, l_fam = compute_q1_diagnostic_by_family(samples, preds)
    assert list(b_fam.keys()) == [10]
    assert b_fam[10] == pytest.approx(0.24)
    assert l_fam[10] == pytest.approx(0.16)


def test_timing_step_breakdown_macro_weights_families() -> None:
    samples = [
        {
            "sample_id": "a1",
            "family_id": 1,
            "true_state": "AL",
            "cart_timing": "delayed",
            "step": 3,
            "q_ref": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "sample_id": "a2",
            "family_id": 1,
            "true_state": "AH",
            "cart_timing": "delayed",
            "step": 3,
            "q_ref": [0.0, 1.0, 0.0, 0.0],
        },
        {
            "sample_id": "b1",
            "family_id": 2,
            "true_state": "AL",
            "cart_timing": "delayed",
            "step": 3,
            "q_ref": [1.0, 0.0, 0.0, 0.0],
        },
    ]
    preds = {
        "a1": [0.0, 1.0, 0.0, 0.0],  # D = 2
        "a2": [1.0, 0.0, 0.0, 0.0],  # D = 2 -> family 1 mean D = 2
        "b1": [1.0, 0.0, 0.0, 0.0],  # D = 0 -> family 2 mean D = 0 -> macro D = 1
    }
    rows = compute_timing_step_breakdown("IS", samples, preds)
    assert len(rows) == 1
    assert rows[0]["cart_timing"] == "delayed"
    assert rows[0]["step"] == 3
    assert rows[0]["n_families"] == 2
    assert rows[0]["D"] == pytest.approx(1.0)


def test_calibration_summary_detects_overconfident_hard_predictions() -> None:
    samples = [
        {"sample_id": f"s{i}", "true_state": st, "q_ref": [0.5, 0.5, 0.0, 0.0]}
        for i, st in enumerate(["AL", "AH", "AL", "AH"])
    ]
    # Well-calibrated soft predictor matches 50/50 uncertainty -> ECE = 0, entropy_gap = 0
    soft_preds = {f"s{i}": [0.5, 0.5, 0.0, 0.0] for i in range(4)}
    # Overconfident hard predictor always outputs 0.99 on AL -> accuracy 0.50, ECE = 0.49, negative entropy gap
    hard_preds = {f"s{i}": [0.99, 0.01, 0.0, 0.0] for i in range(4)}

    soft_sum, soft_bins = compute_calibration_summary("IS", samples, soft_preds, n_bins=10)
    hard_sum, _ = compute_calibration_summary("IH", samples, hard_preds, n_bins=10)

    assert len(soft_bins) == 10
    assert soft_sum["ece"] == pytest.approx(0.0)
    assert soft_sum["entropy_gap"] == pytest.approx(0.0, abs=1e-6)
    assert hard_sum["ece"] == pytest.approx(0.49, abs=1e-6)
    assert hard_sum["entropy_gap"] < -0.5
    assert math.isclose(soft_sum["ref_mean_entropy"], math.log(2.0), rel_tol=1e-5)


def test_score_cli_round2_diagnostics_paper_and_sensitivity(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    mini_cfg = {
        "data_version": "data-t5r2-mini",
        "seed": 17,
        "splits": {
            "pilot_families": 2,
            "train_families": 3,
            "val_families": 4,
            "test_families": 3,
        },
        "grid": {
            "width": 7,
            "height": 7,
            "steps_to_extract": [1, 2, 3],
            "min_start_dist": 2,
            "min_box_separation": 3,
            "require_disjoint_ab_first_moves": True,
        },
        "planner": {
            "beta": 5.5,
            "move_cost": 0.50,
            "bare_lift_cost_low": 9.0,
            "bare_lift_cost_high": 0.8,
            "cart_lift_cost": 0.8,
            "light_lift_cost": 0.4,
            "pick_cart_cost": 0.5,
            "preferred_reward": 9.5,
            "other_reward": 3.0,
        },
        "random_condition_probs": {"none": 0.75, "start": 0.125, "delayed": 0.125},
        "matched_pool_multiplier": 3,
        "ood_terrain": {"families": 2, "mode": "structured", "min_detour": 2},
    }
    generate_dataset(mini_cfg, output_root=tmp_path / "data")
    data_dir = tmp_path / "data" / "data-t5r2-mini"
    run_dir = tmp_path / "run"
    out_dir = tmp_path / "out"
    run_dir.mkdir()

    val_samples = load_jsonl(data_dir / "val_eval.jsonl")
    for pol in ("direct", "IS", "IH"):
        preds = run_mock_inference(val_samples, profile=pol, seed=17)
        write_jsonl(run_dir / f"preds_{pol}_val.jsonl", preds)

    root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [
            sys.executable,
            "scripts/score.py",
            "--data-dir",
            str(data_dir),
            "--run-dir",
            str(run_dir),
            "--split",
            "val",
            "--backend",
            "mock",
            "--out-dir",
            str(out_dir),
            "--resamples",
            "100",
            "--paper",
            "--sensitivity",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    )
    assert res.returncode == 0, res.stderr

    # Verify all new CSVs
    for fname in ("q1_summary.csv", "by_timing_step.csv", "calibration.csv", "calibration_bins.csv", "sensitivity.csv"):
        assert (out_dir / fname).is_file(), f"Missing {fname}"

    with (out_dir / "by_timing_step.csv").open(encoding="utf-8") as f:
        ts_rows = list(csv.DictReader(f))
    assert len(ts_rows) == 3 * 3 * 3  # 3 policies x 3 timings x 3 steps

    with (out_dir / "calibration.csv").open(encoding="utf-8") as f:
        cal_rows = {r["policy"]: r for r in csv.DictReader(f)}
    assert set(cal_rows) == {"direct", "IS", "IH"}
    # Overconfident IH has lower entropy than calibrated IS
    assert float(cal_rows["IH"]["mean_entropy"]) < float(cal_rows["IS"]["mean_entropy"])

    with (out_dir / "sensitivity.csv").open(encoding="utf-8") as f:
        sens_rows = list(csv.DictReader(f))
    assert {r["sweep_param"] for r in sens_rows} == {"cost_offer_cart", "cost_ask"}

    # Verify HTML report sections and LaTeX + vector PDFs
    html = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "Inference breakdown by intervention timing and step" in html
    assert "Confidence calibration and predictive entropy (ECE)" in html
    assert "Q3 closed-loop cost sensitivity analysis" in html

    paper_dir = out_dir / "paper"
    for pdf_name in ("beliefs", "effects", "timing_step", "calibration", "sensitivity"):
        pdf_path = paper_dir / f"{pdf_name}.pdf"
        assert pdf_path.is_file(), f"Missing {pdf_name}.pdf"
        assert pdf_path.read_bytes().startswith(b"%PDF-")

    # Verify --sensitivity is rejected on OOD splits
    res_ood = subprocess.run(
        [
            sys.executable,
            "scripts/score.py",
            "--data-dir",
            str(data_dir),
            "--run-dir",
            str(run_dir),
            "--split",
            "ood_terrain",
            "--out-dir",
            str(out_dir),
            "--sensitivity",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(root / "src")},
    )
    assert res_ood.returncode != 0
    assert "only supported on val or test" in res_ood.stderr
