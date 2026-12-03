"""Feature engineering functions for the card fraud project.

The same functions are used by the notebooks, by the Gold build script and,
later, by the scoring API, so every feature is computed in exactly one place.
Each function takes a Polars DataFrame or LazyFrame and returns the same type
with new columns added.
"""

from typing import TypeVar

import polars as pl

Frame = TypeVar("Frame", pl.DataFrame, pl.LazyFrame)

SECONDS_PER_HOUR = 3_600
SECONDS_PER_DAY = 86_400


def add_simple_features(df: Frame) -> Frame:
    """Add time, amount and identity features (step 4.1).

    All of them use only the transaction itself, so they cannot leak future data.
    """
    amt = pl.col("TransactionAmt")
    return df.with_columns(
        hour=(pl.col("TransactionDT") // SECONDS_PER_HOUR) % 24,
        day_of_week=(pl.col("TransactionDT") // SECONDS_PER_DAY) % 7,
        log_amt=amt.log1p(),
        amt_cents=(amt - amt.floor()).round(3),
        is_round_amt=amt == amt.floor(),
        has_3_decimals=(amt * 100).round(6) != (amt * 100).round(0),
        has_identity=pl.col("id_01").is_not_null(),
    )


def add_card_uid(df: Frame) -> Frame:
    """Add an approximate card ID called ``uid`` (step 4.2).

    The data has no customer or card ID. Following an approach widely used in the
    Kaggle community for this dataset, a card is approximated by combining:

    - ``card1``: a card identifier shared by many cards,
    - ``addr1``: the billing region,
    - ``start_day`` = transaction day - ``D1``: if D1 counts days since the card
      was first used, this value stays constant for all transactions of one card.

    Missing parts are written as "na" so that ``concat_str`` does not turn the
    whole ID into null.

    ``uid`` is meant for grouping transactions (history features in step 4.3).
    It must NOT be used as a model feature itself: the model would memorise
    individual cards instead of learning fraud patterns.
    """

    def as_text(expr: pl.Expr) -> pl.Expr:
        # Whole numbers stored as floats (e.g. 315.0) are written as "315"
        return expr.cast(pl.Int64).cast(pl.String).fill_null("na")

    day = pl.col("TransactionDT") // SECONDS_PER_DAY
    start_day = day - pl.col("D1")

    return df.with_columns(
        start_day=start_day,
        uid=pl.concat_str(
            [as_text(pl.col("card1")), as_text(pl.col("addr1")), as_text(start_day)],
            separator="_",
        ),
    )


def add_velocity_features(df: Frame) -> Frame:
    """Add card velocity features (step 4.3a). Requires the ``uid`` column.

    For each transaction, look only at EARLIER transactions of the same card:

    - ``card_txn_1h``: number of earlier transactions in the past hour
    - ``card_txn_24h``: number of earlier transactions in the past 24 hours
    - ``card_prev_txns``: number of earlier transactions since the data started
    - ``secs_since_prev_txn``: seconds since the card's previous transaction
      (null for the card's first transaction)

    Windows use ``closed="left"``: a transaction is never counted in its own
    window, and nothing after it is used, so there is no leakage from the
    future. The result is sorted by time (ties broken by TransactionID), which
    the rolling windows require.

    At scoring time (step 7) the same values must come from a store of each
    card's recent transactions, not from a batch of future data.
    """
    dt = "TransactionDT"
    one = pl.col(dt).is_not_null().cast(pl.Int32)  # a column of 1s, same length as the data
    return df.sort([dt, "TransactionID"]).with_columns(
        card_txn_1h=one.rolling_sum_by(dt, window_size=f"{SECONDS_PER_HOUR}i", closed="left").over("uid"),
        card_txn_24h=one.rolling_sum_by(dt, window_size=f"{SECONDS_PER_DAY}i", closed="left").over("uid"),
        card_prev_txns=pl.int_range(pl.len()).over("uid"),
        secs_since_prev_txn=(pl.col(dt) - pl.col(dt).shift(1)).over("uid"),
    )
