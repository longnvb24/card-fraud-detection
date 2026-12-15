"""Build the Gold tables: Silver data plus every feature from src/features.py (step 4.5).

Run from the project root with:  python src/build_features.py

Train and test are processed TOGETHER, sorted by time, so that card history
features (velocity, amount vs the card's usual spending) for a test transaction
also see that card's transactions from the training period. Every history
feature looks only at EARLIER transactions, so the test labels (which we do not
have anyway) and future rows can never leak into a feature.
"""

from pathlib import Path

import polars as pl

from features import (
    add_amount_vs_card_features,
    add_card_uid,
    add_simple_features,
    add_velocity_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SILVER_DIR = PROJECT_ROOT / "data" / "silver"
GOLD_DIR = PROJECT_ROOT / "data" / "gold"

N_TRAIN_ROWS = 590_540
N_TEST_ROWS = 506_691

# Features created in step 4 (the raw Silver columns are kept as well)
NEW_FEATURES = [
    # 4.1 simple features
    "hour", "day_of_week", "log_amt", "amt_cents", "is_round_amt", "has_3_decimals", "has_identity",
    # 4.3a velocity
    "card_txn_1h", "card_txn_24h", "card_prev_txns", "secs_since_prev_txn",
    # 4.3b amount vs the card's usual spending
    "card_prev_mean_amt", "card_prev_max_amt", "amt_to_card_mean", "amt_card_zscore",
]

# Kept in Gold for grouping (e.g. group-aware validation), but NOT model features
ID_COLUMNS = ["uid", "start_day"]


HISTORY_INPUT_COLUMNS = ["TransactionID", "TransactionDT", "TransactionAmt", "card1", "addr1", "D1"]


def add_history_features(df: pl.LazyFrame) -> pl.LazyFrame:
    """Card ID, velocity and amount-vs-card features, computed on a slim table.

    These features need sorting, which copies every column. Using only the few
    columns they need keeps memory low; the result is joined back by TransactionID.
    """
    slim = df.select(HISTORY_INPUT_COLUMNS)
    slim = add_velocity_features(add_card_uid(slim))
    slim = add_amount_vs_card_features(slim)
    history_cols = [c for c in NEW_FEATURES + ID_COLUMNS if c in slim.collect_schema().names()]
    return slim.select(["TransactionID", *history_cols])


def validate(train: pl.DataFrame, test: pl.DataFrame, test_columns: list[str]) -> None:
    if train.height != N_TRAIN_ROWS:
        raise ValueError(f"Gold train should have {N_TRAIN_ROWS:,} rows, got {train.height:,}")
    if test.height != N_TEST_ROWS:
        raise ValueError(f"Gold test should have {N_TEST_ROWS:,} rows, got {test.height:,}")

    for name, df in [("train", train), ("test", test)]:
        missing = set(NEW_FEATURES + ID_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Gold {name} is missing columns: {sorted(missing)}")
        if df["TransactionID"].n_unique() != df.height:
            raise ValueError(f"Gold {name} has duplicated TransactionIDs")

    if "isFraud" not in train.columns or "isFraud" in test_columns:
        raise ValueError("isFraud must be in train only")


def main() -> None:
    # 1. scan Silver and mark where each row comes from
    train = pl.scan_parquet(SILVER_DIR / "train.parquet").with_columns(is_train=pl.lit(True))
    test = pl.scan_parquet(SILVER_DIR / "test.parquet").with_columns(is_train=pl.lit(False))

    # 2. stack them (test has no isFraud column, so it becomes null there)
    both = pl.concat([train, test], how="diagonal_relaxed")

    # 3. history features on the combined, time-sorted data (slim table), then
    #    join them back to every row together with the simple features
    history = add_history_features(both)
    gold = add_simple_features(both).join(history, on="TransactionID", how="left")

    # 4. split back into train and test and write each one
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    gold.filter(pl.col("is_train")).drop("is_train").sort("TransactionDT").sink_parquet(GOLD_DIR / "train.parquet")
    gold.filter(~pl.col("is_train")).drop("is_train", "isFraud").sort("TransactionDT").sink_parquet(
        GOLD_DIR / "test.parquet"
    )

    # 5. validate what was written (only the columns the checks need)
    check_cols = ["TransactionID", *NEW_FEATURES, *ID_COLUMNS]
    gold_train = pl.read_parquet(GOLD_DIR / "train.parquet", columns=check_cols + ["isFraud"])
    gold_test_cols = pl.read_parquet_schema(GOLD_DIR / "test.parquet").names()
    gold_test = pl.read_parquet(GOLD_DIR / "test.parquet", columns=check_cols)
    validate(gold_train, gold_test, gold_test_cols)
    print(f"Gold files written to {GOLD_DIR}: train {gold_train.height:,} rows, test {gold_test.height:,} rows")


if __name__ == "__main__":
    main()
