import pandas as pd
import numpy as np

from btc_monitor.calendar import Scale
from btc_monitor.dataset import make_examples, make_features
from btc_monitor.movement import enrich, fit_movement
from btc_monitor.movement_training import scheduled_cutoff
from test_evaluation import candles


def test_movement_models_ignore_unavailable_targets_and_predict_independent_close():
    btc = candles()
    # A varied price path exercises directional labels and nonconstant close estimates.
    i = np.arange(len(btc))
    btc['close'] *= np.exp(.08 * np.sin(i / 12) + .03 * np.cos(i / 4))
    btc['low'], btc['high'] = btc.close * .98, btc.close * 1.02
    features = enrich(make_features(btc), btc)
    cutoff = pd.Timestamp('2024-01-01')
    for scale in Scale:
        rows = make_examples(features, btc, scale)
        test = rows[rows.origin == cutoff]
        model = fit_movement(rows, scale, cutoff)
        altered = rows.copy()
        altered.loc[altered.target_end > cutoff, ['label_close','label_low','label_high','actual_close']] = 999
        other = fit_movement(altered, scale, cutoff)
        prediction = model.predict(test)
        pd.testing.assert_frame_equal(prediction, other.predict(test))
        assert prediction.forecast_close.between(prediction.forecast_low, prediction.forecast_high).all()
        assert prediction.forecast_close.nunique() > 1
        assert not np.allclose(prediction.forecast_close, (prediction.forecast_low + prediction.forecast_high)/2)


def test_refit_calendar_matches_experimental_folds():
    assert scheduled_cutoff(pd.Timestamp('2025-01-01'), 30) == pd.Timestamp('2025-01-01')
    assert scheduled_cutoff(pd.Timestamp('2025-02-01'), 30) == pd.Timestamp('2025-01-31')
    assert scheduled_cutoff(pd.Timestamp('2025-07-01'), 180) == pd.Timestamp('2025-06-30')
