import numpy as np
import pandas as pd

from btc_monitor.calendar import Scale
from btc_monitor.dataset import make_examples, make_features
from btc_monitor.evaluation import scores, training_rows, walk_forward
from btc_monitor.models import Experiment


def candles():
    index = pd.date_range("2022-01-01", "2024-06-30")
    price = np.linspace(20_000, 30_000, len(index))
    return pd.DataFrame({"close": price, "low": price - 150, "high": price + 170, "volume": 40}, index=index)


def test_features_and_labels_respect_utc_cutoffs():
    btc = candles()
    features = make_features(btc)
    origin = pd.Timestamp("2024-02-01")
    assert features.loc[origin, "reference_usd"] == btc.loc["2024-01-31", "close"]
    examples = make_examples(features, btc, Scale.MONTH)
    month = examples.loc[(examples["origin"] == origin) & (examples["lead"] == 1)].iloc[0]
    assert month["actual_low"] == btc.loc["2024-02-01":"2024-02-29", "low"].min()
    assert month["actual_high"] == btc.loc["2024-02-01":"2024-02-29", "high"].max()
    cutoff = pd.Timestamp("2024-02-28")
    train = training_rows(examples, cutoff)
    assert train["target_end"].max() <= cutoff
    assert train["origin"].max() < cutoff
    assert not examples.loc[examples["target_end"] > pd.Timestamp("2024-07-01"), "label_low"].notna().any()


def test_benchmark_scores_daily_weekly_and_monthly_periods():
    btc = candles()
    features = make_features(btc)
    for scale, count in ((Scale.DAY, 7), (Scale.WEEK, 4), (Scale.MONTH, 3)):
        examples = make_examples(features, btc, scale)
        records = walk_forward(examples, Experiment("benchmark", "baseline"), "2023-08-01", "2024-01-01")
        result = scores(records, 0.1)
        assert list(result.index) == list(range(1, count + 1))
        assert (records["forecast_low"] <= records["forecast_high"]).all()
        assert (records["trained_as_of"] <= records["origin"]).all()
        assert result["full_coverage"].between(0, 1).all()


def test_release_is_never_used_early_and_sparse_sources_are_aligned_independently():
    btc = candles()
    sentiment = pd.DataFrame({"sentiment_fng": [45, 50]}, index=pd.to_datetime(["2024-01-03", "2024-01-23"]))
    macro = pd.DataFrame({"macro_cpi": [3.1, 3.2]}, index=pd.to_datetime(["2024-01-04", "2024-02-04"]))
    features = make_features(btc, releases=(sentiment, macro))
    assert np.isnan(features.loc["2024-01-02", "sentiment_fng"])
    assert np.isnan(features.loc["2024-01-03", "macro_cpi"])
    assert features.loc["2024-01-23", "macro_cpi"] == 3.1
    assert features.loc["2024-02-04", "macro_cpi"] == 3.2
    assert np.isnan(features.loc["2024-03-01", "sentiment_fng"])

def test_halving_uses_only_already_mined_blocks():
    btc = candles()
    features = make_features(btc)
    assert features.loc["2024-04-20", "crypto_days_since_halving"] > 1400
    assert features.loc["2024-04-21", "crypto_days_since_halving"] == 0

def test_tree_training_drops_features_unavailable_before_fold():
    from btc_monitor.models import fit_model

    btc = candles()
    features = make_features(btc)
    features["derivatives_test"] = np.nan
    features["derivatives_constant"] = 1.0
    data = make_examples(features, btc, Scale.DAY)
    model = fit_model(
        training_rows(data, pd.Timestamp("2022-10-01")),
        Experiment("with-derivatives", "trees", ("derivatives",)),
    )
    assert all(not column.startswith("derivatives_") for column in model.columns)
    assert model.predict(data.tail(7)).notna().all().all()
