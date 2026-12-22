import numpy as np
import pandas as pd
import pytest

from optvol import data


def raw(**changes) -> pd.DataFrame:
    row = {"date": "2023-07-22", "hour": 11, "symbol": "BTC-230728-30000-P", "best_bid_price": 510.0,
           "best_ask_price": 530.0, "mark_price": 519.0, "mark_iv": 0.31, "delta": -0.53,
           "volume_contracts": 1.0, "openinterest_contracts": 2.0}
    return pd.DataFrame([{**row, **changes}])


def test_snapshot_is_stamped_at_the_end_of_its_hour():
    q = data.clean_options(raw()).iloc[0]
    assert q["ts"] == pd.Timestamp("2023-07-22 12:00")
    assert q["expiry"] == pd.Timestamp("2023-07-28 08:00")
    assert (q["strike"], q["is_call"], q["mid"]) == (30_000, False, 520)
    assert q["tau"] == pytest.approx((5 + 20 / 24) / 365.25)


@pytest.mark.parametrize("changes", [{"best_bid_price": 0.0}, {"best_ask_price": 1e8}, {"best_ask_price": 0.0},
                                     {"best_ask_price": 500.0}])
def test_one_sided_and_crossed_quotes_have_no_mid(changes):
    assert np.isnan(data.clean_options(raw(**changes))["mid"].iloc[0])


def test_rows_at_or_after_expiry_are_dropped():
    assert len(data.clean_options(raw(date="2023-07-28", hour=6))) == 1
    assert data.clean_options(raw(date="2023-07-28", hour=7)).empty  # taken at 08:00, the expiry itself


def test_corrupt_download_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "_get", lambda url: b"0" * 64 if url.endswith("CHECKSUM") else b"damaged")
    with pytest.raises(RuntimeError, match="checksum"):
        data._fetch("folder/file.zip", tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.data
@pytest.mark.skipif(not data.have_data(), reason="dataset absent")
def test_parity_forward_agrees_with_spot_at_the_stamped_time_only():
    from optvol.surface import implied_forwards

    q = data.load_options()
    f = implied_forwards(q[(q["tau"] * 365.25 < 4) & (q["ts"] < "2023-06-15")])
    close = data.load_spot()["close"]

    def gap_bps(hours: int) -> float:
        spot = close.reindex(f["ts"] + pd.Timedelta(hours=hours)).to_numpy()
        return 1e4 * np.nanmedian(np.abs(f["forward"] / spot - 1))

    assert gap_bps(0) < 5 < min(gap_bps(-1), gap_bps(1))
