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
