"""Unit tests for src/features.py. Run from the project root with: pytest"""

import sys
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from features import (  # noqa: E402
    add_amount_vs_card_features,
    add_card_uid,
    add_simple_features,
    add_velocity_features,
)

DAY = 86_400


def make_transactions(rows: list[dict]) -> pl.DataFrame:
    defaults = {"TransactionAmt": 10.0, "id_01": None}
    return pl.DataFrame([{**defaults, **row} for row in rows])


def test_same_card_on_different_days_gets_same_uid():
    # Day 10 with D1 = 0 and day 15 with D1 = 5 -> same start day (10)
    df = make_transactions([
        {"TransactionDT": 10 * DAY, "card1": 1234, "addr1": 315.0, "D1": 0.0},
        {"TransactionDT": 15 * DAY, "card1": 1234, "addr1": 315.0, "D1": 5.0},
    ])
    uids = add_card_uid(df)["uid"].to_list()
    assert uids[0] == uids[1] == "1234_315_10"


def test_different_start_day_gives_different_uid():
    df = make_transactions([
        {"TransactionDT": 10 * DAY, "card1": 1234, "addr1": 315.0, "D1": 0.0},
        {"TransactionDT": 10 * DAY, "card1": 1234, "addr1": 315.0, "D1": 3.0},
    ])
    uids = add_card_uid(df)["uid"].to_list()
    assert uids[0] != uids[1]


def test_missing_parts_become_na_not_null():
    df = make_transactions([
        {"TransactionDT": 10 * DAY, "card1": 1234, "addr1": None, "D1": None},
    ])
    assert add_card_uid(df)["uid"].to_list() == ["1234_na_na"]


def test_works_on_lazyframe():
    df = make_transactions([
        {"TransactionDT": 10 * DAY, "card1": 1234, "addr1": 315.0, "D1": 0.0},
    ])
    result = add_card_uid(df.lazy()).collect()
    assert result["uid"].to_list() == ["1234_315_10"]


def test_simple_features():
    df = make_transactions([
        {"TransactionDT": 2 * DAY + 7 * 3_600, "TransactionAmt": 28.519, "id_01": 0.0},
        {"TransactionDT": 3 * DAY, "TransactionAmt": 25.0},
    ])
    out = add_simple_features(df)
    assert out["hour"].to_list() == [7, 0]
    assert out["amt_cents"].to_list() == [0.519, 0.0]
    assert out["is_round_amt"].to_list() == [False, True]
    assert out["has_3_decimals"].to_list() == [True, False]
    assert out["has_identity"].to_list() == [True, False]


HOUR = 3_600


def make_card_history(times: list[int], uids: list[str] | None = None) -> pl.DataFrame:
    uids = uids or ["card_a"] * len(times)
    return pl.DataFrame({
        "TransactionID": list(range(len(times))),
        "TransactionDT": times,
        "uid": uids,
    })


def test_velocity_counts_only_earlier_transactions():
    # Times: 0, 10 min, 1 h, 1 h 10 min, then 2 days later
    times = [0, 600, HOUR, HOUR + 600, 2 * DAY]
    out = add_velocity_features(make_card_history(times))
    assert out["card_txn_1h"].to_list() == [0, 1, 2, 2, 0]
    assert out["card_txn_24h"].to_list() == [0, 1, 2, 3, 0]
    assert out["card_prev_txns"].to_list() == [0, 1, 2, 3, 4]
    assert out["secs_since_prev_txn"].to_list() == [None, 600, 3_000, 600, 2 * DAY - HOUR - 600]


def test_velocity_is_computed_per_card():
    out = add_velocity_features(make_card_history([0, 60, 120], ["card_a", "card_b", "card_a"]))
    assert out["card_txn_1h"].to_list() == [0, 0, 1]
    assert out["secs_since_prev_txn"].to_list() == [None, None, 120]


def test_velocity_ignores_future_rows():
    # Input deliberately out of time order: the function must sort first
    out = add_velocity_features(make_card_history([HOUR, 0]))
    assert out["TransactionDT"].to_list() == [0, HOUR]
    assert out["card_txn_24h"].to_list() == [0, 1]


def make_card_amounts(amounts: list[float], uids: list[str] | None = None) -> pl.DataFrame:
    uids = uids or ["card_a"] * len(amounts)
    return pl.DataFrame({
        "TransactionID": list(range(len(amounts))),
        "TransactionDT": [i * HOUR for i in range(len(amounts))],
        "TransactionAmt": amounts,
        "uid": uids,
    })


def test_amount_compares_with_earlier_transactions_only():
    out = add_amount_vs_card_features(make_card_amounts([10.0, 20.0, 30.0, 300.0]))
    assert out["card_prev_mean_amt"].to_list() == [None, 10.0, 15.0, 20.0]
    assert out["card_prev_max_amt"].to_list() == [None, 10.0, 20.0, 30.0]
    assert out["amt_to_card_mean"].to_list() == [None, 2.0, 2.0, 15.0]
    # z-score needs 2 earlier amounts: (30 - 15) / std(10, 20) = 15 / 7.071...
    z = out["amt_card_zscore"].to_list()
    assert z[:2] == [None, None]
    assert abs(z[2] - 15 / 50 ** 0.5) < 1e-9


def test_amount_features_are_per_card():
    out = add_amount_vs_card_features(make_card_amounts([10.0, 500.0, 30.0], ["card_a", "card_b", "card_a"]))
    assert out["card_prev_mean_amt"].to_list() == [None, None, 10.0]
    assert out["amt_to_card_mean"].to_list() == [None, None, 3.0]


def test_amount_zscore_is_null_when_history_is_constant():
    out = add_amount_vs_card_features(make_card_amounts([25.0, 25.0, 25.0, 40.0]))
    assert out["amt_card_zscore"].to_list() == [None, None, None, None]
