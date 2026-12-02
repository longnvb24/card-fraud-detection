"""Unit tests for src/features.py. Run from the project root with: pytest"""

import sys
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from features import add_card_uid, add_simple_features  # noqa: E402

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
