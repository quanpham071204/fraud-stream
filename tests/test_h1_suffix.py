"""Run from repo root: pytest -q tests/test_h1_suffix.py"""
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("h1_suffix", ROOT / "scripts" / "h1_suffix.py")
h1 = importlib.util.module_from_spec(spec)
sys.modules["h1_suffix"] = h1
spec.loader.exec_module(h1)

DAYS = pd.date_range("2020-01-10 15:00", periods=8, freq="D")


def write_dev(folder: Path, expanding_gain: float):
    folder.mkdir(parents=True)
    dev_days = pd.date_range("2020-01-06 13:00", periods=4, freq="D")
    for s in h1.MODEL_SEEDS:
        rows = []
        for i, day in enumerate(dev_days):
            rows.append(dict(mode="static", index=day, precision=0.25))
            rows.append(dict(mode="expanding", index=day, precision=0.25 + expanding_gain * (i > 0)))
        pd.DataFrame(rows).to_csv(folder / f"full_seed{s}_chunks.csv", index=False)


def make_lock(tmp_path, gain=0.0):
    data = tmp_path / "data.csv"
    data.write_text("x\n1\n")
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"best_params": {"max_depth": 3}}))
    online = tmp_path / "online.json"
    online.write_text(json.dumps([
        dict(name="nb", kind="gaussian_nb", params={}, dev_precision_at_k=0.04),
        dict(name="hat", kind="hat", params={}, dev_precision_at_k=0.03),
    ]))
    write_dev(tmp_path / "dev", gain)
    args = Namespace(out_dir=str(tmp_path / "h1"), dev_xgb_dir=str(tmp_path / "dev"),
                     xgb_params=str(params), online_json=str(online), decision="test",
                     data=str(data))
    h1.cmd_lock(args)
    return args


def test_lock_uses_fallback_when_m1_not_positive_and_is_write_once(tmp_path):
    args = make_lock(tmp_path, gain=0.0)
    lock = json.loads((Path(args.out_dir) / "lock.json").read_text())
    assert lock["margin"]["fallback"] is True
    assert lock["margin"]["delta"] == pytest.approx(0.10 * 0.25)
    assert lock["best_online"] == "nb"
    assert lock["h1_comparison"] == ["nb", "expanding"]
    assert lock["holm_family"] == [["nb", "expanding"], ["hat", "expanding"]]
    with pytest.raises(SystemExit, match="never overwritten"):
        h1.cmd_lock(args)


def test_later_steps_refuse_without_lock(tmp_path):
    with pytest.raises(SystemExit, match="run `lock` first"):
        h1.cmd_analyze(Namespace(out_dir=str(tmp_path / "none"), n_boot=200))


def write_suffix(folder: Path, model: str, values, seeds):
    folder.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        pd.DataFrame(dict(chunk_start=DAYS, precision=values, segment="suffix", model=model,
                          seed=s)).to_csv(folder / f"{model}_seed{s}_chunks.csv", index=False)


def test_analyze_seed_average_non_inferiority_and_holm(tmp_path):
    args = make_lock(tmp_path)
    out = Path(args.out_dir)
    base = np.full(8, 0.25)
    write_suffix(out / "batch", "static", base, h1.MODEL_SEEDS)
    write_suffix(out / "batch", "sliding", base, h1.MODEL_SEEDS)
    write_suffix(out / "batch", "expanding", base, h1.MODEL_SEEDS)
    # NB slightly below batch (within delta = 0.025), HAT far below.
    write_suffix(out / "online", "nb", base - np.linspace(0.0, 0.01, 8), [0])
    write_suffix(out / "online", "hat", base - 0.2 - np.linspace(0, 0.01, 8), h1.MODEL_SEEDS)
    h1.cmd_analyze(Namespace(out_dir=str(out), n_boot=500))
    summary = json.loads((out / "h1_summary.json").read_text())
    assert summary["h1"]["online"] == "nb"
    assert summary["h1"]["non_inferior"] is True
    res = pd.read_csv(out / "h1_comparisons.csv")
    fam = res[res.role == "holm_family"].set_index("online")
    assert not bool(fam.loc["hat", "non_inferior"])
    assert (fam["p_holm"] >= fam["p_wilcoxon"]).all()
    assert res[res.role == "descriptive"]["p_holm"].isna().all()


def test_analyze_refuses_partial_seeds(tmp_path):
    args = make_lock(tmp_path)
    out = Path(args.out_dir)
    base = np.full(8, 0.25)
    for mode in ("static", "sliding", "expanding"):
        write_suffix(out / "batch", mode, base, h1.MODEL_SEEDS)
    write_suffix(out / "online", "nb", base, [0])
    write_suffix(out / "online", "hat", base, [0])  # hat needs all 5 locked seeds
    with pytest.raises(SystemExit, match="missing locked-seed results for hat"):
        h1.cmd_analyze(Namespace(out_dir=str(out), n_boot=200))
