import pandas as pd
import pytest

from btc_monitor.cloud import historical_prices


class HistorySession:
    def get(self, url, timeout):
        class Response:
            text = (
                '<table id="ohlc"><tbody>'
                '<tr><td data-sort="1609632000">January 3</td>'
                '<td data-sort="100.01"></td><td data-sort="110.02"></td>'
                '<td data-sort="90.03"></td><td data-sort="105.04"></td>'
                '<td data-sort="123456.78"></td><td data-sort="1000"></td>'
                '<td data-sort="1000000"></td></tr>'
                '<tr><td data-sort="1609459200">January 1</td>'
                '<td data-sort="100.01"></td><td data-sort="110.02"></td>'
                '<td data-sort="90.03"></td><td data-sort="105.04"></td>'
                '<td data-sort="123456.78"></td><td data-sort="1000"></td>'
                '<td data-sort="1000000"></td></tr></tbody></table>'
            )

            def raise_for_status(self):
                pass

        return Response()


def test_history_uses_exact_values_and_exclusive_end(monkeypatch):
    monkeypatch.setattr("btc_monitor.cloud.sleep", lambda _: None)
    start, end = pd.Timestamp("2021-01-01"), pd.Timestamp("2021-01-03")
    actual = historical_prices(HistorySession(), "bitcoin", start, end, required=False)
    assert list(actual.index) == [start]
    assert actual.at[start, "close"] == 105.04
    assert actual.at[start, "volume"] == 123456.78
    with pytest.raises(ValueError, match="Missing UTC dates"):
        historical_prices(HistorySession(), "bitcoin", start, end, required=True)


def test_refresh_accepts_one_trailing_day_of_provider_lag(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from btc_monitor import cloud

    monkeypatch.setattr(cloud, 'HISTORY_START', pd.Timestamp('2026-12-17'))
    monkeypatch.setattr(cloud, 'COINS', {'btc': 90, 'eth': 80})
    monkeypatch.setattr(cloud, 'sleep', lambda _: None)

    class Session:
        def get(self, *args, **kwargs):
            class Response:
                def raise_for_status(self):
                    pass

                def json(self):
                    return {'data': [{'time': f'2026-12-{day}T00:00:00Z', 'low': 90,
                                      'high': 110, 'open': 100, 'close': 105, 'volume': 1000}
                                     for day in (17,18)]}
            return Response()

    monkeypatch.setattr(cloud, 'http_session', lambda: nullcontext(Session()))
    prices = cloud.refresh_prices(tmp_path, pd.Timestamp('2026-12-20'))
    assert all(f.index.max() == pd.Timestamp('2026-12-18') for f in prices.values())
    with pytest.raises(ValueError, match='BTC source is stale'):
        cloud.refresh_prices(tmp_path, pd.Timestamp('2026-12-21'))
