import pandas as pd

from fraudstream.datasets import load_paysim, load_ulb, trim_tail_step


def test_trim_tail_finds_low_volume_tail():
    # 200 busy steps of 100 tx, then 100 quiet steps of 5 tx.
    steps = pd.Series([s for s in range(300) for _ in range(100 if s < 200 else 5)])
    cut = trim_tail_step(steps)
    assert 200 <= cut <= 224


def test_trim_tail_none_when_volume_stays_high():
    steps = pd.Series([s for s in range(300) for _ in range(50)])
    assert trim_tail_step(steps) is None


def test_load_paysim(tmp_path):
    raw = pd.DataFrame({
        "step": [1, 1, 2, 3],
        "type": ["TRANSFER", "PAYMENT", "CASH_OUT", "TRANSFER"],
        "amount": [100.0, 5.0, 300.0, 50.0],
        "nameOrig": ["C1", "C2", "C3", "C1"],
        "oldbalanceOrg": 0, "newbalanceOrig": 0, "nameDest": "M1",
        "oldbalanceDest": 0, "newbalanceDest": 0,
        "isFraud": [1, 0, 0, 1], "isFlaggedFraud": 0,
    })
    path = tmp_path / "paysim.csv"
    raw.to_csv(path, index=False)
    df, features = load_paysim(path, trim_tail=False)
    assert len(df) == 3  # PAYMENT dropped
    assert not any("balance" in c for c in df.columns)
    assert df.TX_DATETIME.is_monotonic_increasing
    assert set(features) <= set(df.columns)


def test_load_ulb(tmp_path):
    raw = pd.DataFrame({"Time": [0, 10, 5], **{f"V{i}": 0.0 for i in range(1, 29)},
                        "Amount": [1.0, 2.0, 3.0], "Class": [0, 1, 0]})
    path = tmp_path / "creditcard.csv"
    raw.to_csv(path, index=False)
    df, features = load_ulb(path)
    assert list(df.TX_AMOUNT) == [1.0, 3.0, 2.0]  # sorted by time
    assert len(features) == 29


def test_select_features_drops_and_keeps_order():
    from fraudstream.datasets import select_features
    feats = ["TX_AMOUNT", "is_transfer", "hour_of_day"]
    assert select_features(feats) == feats  # default: unchanged (old results stay valid)
    assert select_features(feats, ["hour_of_day"]) == ["TX_AMOUNT", "is_transfer"]
    assert select_features(feats, ["", "is_transfer"]) == ["TX_AMOUNT", "hour_of_day"]


def test_select_features_rejects_typos_and_empty():
    import pytest
    from fraudstream.datasets import select_features
    feats = ["TX_AMOUNT", "hour_of_day"]
    with pytest.raises(ValueError, match="unknown"):
        select_features(feats, ["hour"])
    with pytest.raises(ValueError, match="nothing"):
        select_features(feats, feats)
