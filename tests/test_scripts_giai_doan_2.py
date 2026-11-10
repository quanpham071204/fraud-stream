"""Scripts for the advisor feedback of 2026-11-09: compare_hat_paysim
--drop-features (C1), controlled_rerun.py (B2), other_causes.py (C3)."""

import sys

import numpy as np
import pandas as pd
import pytest

from conftest import load_script


# ---------- C1: --drop-features -------------------------------------------

def test_compare_init_drops_feature(fake_paysim):
    cmp = load_script("compare_hat_paysim")
    cmp.init(str(fake_paysim))
    assert cmp._DATA["features"] == ["TX_AMOUNT", "is_transfer", "hour_of_day"]
    full_df = cmp._DATA["df"]
    cmp.init(str(fake_paysim), ["hour_of_day"])
    assert cmp._DATA["features"] == ["TX_AMOUNT", "is_transfer"]
    # Only the feature list changes: same rows, labels and splits.
    pd.testing.assert_frame_equal(cmp._DATA["df"], full_df)


def test_compare_default_unchanged_by_flag(fake_paysim):
    """Default run (no flag) gives the same NB scores as before the flag."""
    cmp = load_script("compare_hat_paysim")
    cmp.init(str(fake_paysim))
    rows_default, _ = cmp.run(("gaussian_nb", None, 0))
    cmp.init(str(fake_paysim), [])
    rows_empty, _ = cmp.run(("gaussian_nb", None, 0))
    assert [r["precision_at_k"] for r in rows_default] == [r["precision_at_k"] for r in rows_empty]


# ---------- B2: controlled rerun -------------------------------------------

def test_grid_is_full_factorial():
    cr = load_script("controlled_rerun")
    jobs = cr.grid(["default", "v3", "v4"], list(cr.VARIANTS), [42, 0], [0.99, 1.0],
                   ["protocol"], [42])
    assert len(jobs) == 36
    assert len({tuple(j.values()) for j in jobs}) == 36


def test_reported_cells_match_weekly_table():
    cr = load_script("controlled_rerun")
    # v3 setting: label seed 42, share 0.99; v4 setting: label seed 0, share 1.0
    assert cr.reported_for("default", "info_gain", 42, 0.99, "protocol", 42) == 0.05592
    assert cr.reported_for("v4", "gini", 0, 1.0, "protocol", 42) == 0.05618
    assert cr.reported_for("default", "hellinger", 0, 1.0, "protocol", 42) == 0.00236
    # Mixed cells, other seeds or another D have no reported value.
    assert cr.reported_for("default", "gini", 42, 1.0, "protocol", 42) is None
    assert cr.reported_for("v4", "gini", 0, 1.0, "protocol", 0) is None
    assert cr.reported_for("v4", "gini", 0, 1.0, "48h", 42) is None


def test_model_params_match_tune_hat_rules():
    cr = load_script("controlled_rerun")
    p = cr.model_params("v4", "gini", 0.99, 7, 123)
    assert p["leaf_prediction"] == "mc" and p["nb_threshold"] == 0
    assert p["max_share_to_split"] == 0.99 and p["seed"] == 7
    assert p["memory_estimate_period"] == 123
    # Defaults equal tune_hat.DEFAULT_PARAMS.
    src = (load_script.__globals__["ROOT"] / "scripts" / "tune_hat.py").read_text()
    assert '"grace_period": 200, "delta": 1e-7, "tau": 0.05, "nb_threshold": 0' in src


def test_factor_effects_one_factor_at_a_time():
    cr = load_script("controlled_rerun")
    # Pr@k = 0.06 - 0.05 * [label seed 0] - 0.01 * [share 1.0]: no interaction.
    rows = [dict(param_set="default", variant="gini", delay="protocol", label_seed=ls,
                 max_share_to_split=sh, hat_seed=s,
                 dev_precision=0.06 - 0.05 * (ls == 0) - 0.01 * (sh == 1.0))
            for ls in (42, 0) for sh in (0.99, 1.0) for s in (0, 1)]
    eff = cr.factor_effects(pd.DataFrame(rows)).iloc[0]
    assert eff["F1_label_seed_effect@share0.99"] == pytest.approx(-0.05)
    assert eff["F1_label_seed_effect@share1.0"] == pytest.approx(-0.05)
    assert eff["F2_share_effect@ls42"] == pytest.approx(-0.01)
    assert eff["total_v3_to_v4"] == pytest.approx(-0.06)
    assert eff["interaction"] == pytest.approx(0.0)
    assert eff["n_seeds"] == 2


def test_controlled_rerun_end_to_end(fake_paysim, tmp_path, monkeypatch, capsys):
    cr = load_script("controlled_rerun")
    out = tmp_path / "b2.csv"
    argv = ["controlled_rerun.py", "--data", str(fake_paysim), "--out", str(out),
            "--param-sets", "default", "--variants", "gini", "--workers", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    cr.main()
    res = pd.read_csv(out)
    assert len(res) == 4  # 2 label seeds x 2 shares
    assert res["dev_precision"].between(0, 1).all()
    assert (res["features"] == "TX_AMOUNT|is_transfer|hour_of_day").all()
    # Exactly the two study cells carry a reported value.
    assert res["reported"].notna().sum() == 2
    chunks = pd.read_csv(tmp_path / "b2_chunks.csv", parse_dates=["chunk_start"])
    assert len(chunks) == res["n_dev_chunks"].sum()
    # Deterministic: re-running one cell gives the same score.
    cr.init(str(fake_paysim), 1.0, [], cr.PARAM_SETS)
    job = dict(param_set="default", variant="gini", label_seed=0, max_share_to_split=1.0,
               delay="protocol", hat_seed=42)
    again, _ = cr.run(job)
    first = res[(res.label_seed == 0) & (res.max_share_to_split == 1.0)]["dev_precision"].iat[0]
    assert again["dev_precision"] == pytest.approx(first, abs=1e-12)
    # Resume: nothing left to run.
    capsys.readouterr()
    cr.main()
    assert "0 runs" in capsys.readouterr().out
    assert len(pd.read_csv(out)) == 4


# ---------- C3: other causes -----------------------------------------------

def fake_chunks():
    rows = []
    day0 = pd.Timestamp("2020-01-10")
    for cfg, base in (("gaussian_nb", 0.05), ("hat_gini_mc_share0.99", 0.03)):
        for seed in (0, 1):
            for d in range(8):
                rows.append(dict(config=cfg, seed=seed, segment="suffix", chunk_h=24.0,
                                 chunk_start=day0 + pd.Timedelta(days=d), n=1000, k=2,
                                 fraud_rate=0.002, tied=1 if cfg != "gaussian_nb" else 5,
                                 # NB only wins in the last 3 days (the tail).
                                 precision=(0.20 if (cfg == "gaussian_nb" and d >= 5) else
                                            0.01 if cfg == "gaussian_nb" else base),
                                 lift=1.0, informative=True))
                for h in (3, 9, 15, 21):
                    night = h == 3  # only [03:00, 09:00) overlaps the night window
                    rows.append(dict(config=cfg, seed=seed, segment="suffix", chunk_h=6.0,
                                     chunk_start=day0 + pd.Timedelta(days=d, hours=h), n=250,
                                     k=1 if night else 10, fraud_rate=0.5 if night else 0.002,
                                     tied=1, precision=(0.9 if (night and cfg == "gaussian_nb")
                                                        else 0.01 if cfg == "gaussian_nb"
                                                        else base),
                                     lift=2.0, informative=not night))
    return pd.DataFrame(rows)


def test_overlaps_night():
    oc = load_script("other_causes")
    starts = pd.Series(pd.to_datetime(["2020-01-01 00:00", "2020-01-01 06:00",
                                       "2020-01-01 12:00", "2020-01-01 21:00"]))
    # 21:00-03:00 ends exactly when the night starts: no overlap.
    assert list(oc.overlaps_night(starts, 6)) == [True, True, False, False]


def test_other_causes_finds_tail_and_night():
    oc = load_script("other_causes")
    res = oc.analyse(fake_chunks(), n_tail=3)
    tail = res["tail"].set_index("config")
    assert tail.loc["gaussian_nb", "pr_without_tail"] == pytest.approx(0.01)
    assert tail.loc["gaussian_nb", "tail_effect"] > 0
    night = res["night"].set_index("config")
    assert night.loc["gaussian_nb", "night_effect"] > 0
    assert night.loc["gaussian_nb", "n_night"] == 8
    ranks = dict(zip(res["ranking"]["subset"], res["ranking"]["ranking"]))
    assert ranks["1 day, pr_all"].startswith("gaussian_nb")
    assert ranks["1 day, pr_without_tail"].startswith("hat_gini")
    assert ranks["sub-day, pr_all"].startswith("gaussian_nb")
    assert ranks["sub-day, pr_day_only"].startswith("hat_gini")
    ties = res["ties"].set_index(["config", "chunk_h"])
    assert ties.loc[("gaussian_nb", 24.0), "share_tied"] == 1.0
    assert ties.loc[("hat_gini_mc_share0.99", 24.0), "share_tied"] == 0.0


def test_other_causes_cli(tmp_path, monkeypatch):
    oc = load_script("other_causes")
    path = tmp_path / "chunks.csv"
    fake_chunks().to_csv(path, index=False)
    out = tmp_path / "c3.md"
    monkeypatch.setattr(sys, "argv", ["other_causes.py", str(path), "--label", "with_hour",
                                      "--out", str(out)])
    oc.main()
    text = out.read_text()
    assert "## with_hour" in text and "Rankings" in text
