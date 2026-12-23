from pathlib import Path

import zipfile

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


def write_bars(folder, month: str, open_times: list[pd.Timestamp], closes: list[float], unit: str) -> None:
    """One monthly zip in the archive's layout, with the header row that the newer files have."""
    folder.mkdir(parents=True, exist_ok=True)
    epoch = [int((t - pd.Timestamp(0)) / pd.Timedelta(1, unit)) for t in open_times]
    rows = [f"{t},1,1,1,{c},5,0,0,0,0,0,0" for t, c in zip(epoch, closes)]
    with zipfile.ZipFile(folder / f"BTCUSDT-5m-{month}.zip", "w") as z:
        z.writestr("bars.csv", "\n".join(["open_time,open,high,low,close,volume,a,b,c,d,e,f", *rows]))


@pytest.mark.parametrize("name, load, minutes",
                         [("spot_5m", data.load_spot_5m, 5), ("spot", data.load_spot, 60)])
def test_bars_are_stamped_at_their_end_in_both_time_units(monkeypatch, tmp_path, name, load, minutes):
    monkeypatch.setenv("OPTVOL_DATA", str(tmp_path))
    bar = pd.Timedelta(minutes=minutes)
    old, new = pd.Timestamp("2024-12-31 22:00"), pd.Timestamp("2025-01-01")
    folder = tmp_path / "raw" / name
    write_bars(folder, "2025-01", [new, new + 3 * bar], [30.0, 40.0], "us")  # two bars missing in between
    write_bars(folder, "2024-12", [old + bar, old, old], [20.0, 10.0, 99.0], "ms")  # unsorted, one duplicate
    bars = load()
    assert bars.index.tolist() == [old + bar, old + 2 * bar, new + bar, new + 4 * bar]
    assert bars["close"].tolist() == [10, 20, 30, 40]
    for f in folder.iterdir():
        f.unlink()
    pd.testing.assert_frame_equal(load(), bars)  # now read from the cache


def test_older_download_says_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("OPTVOL_DATA", str(tmp_path))
    for name in ("eoh", "spot"):
        assert not data.have_data()
        write_bars(tmp_path / "raw" / name, "2024-12", [pd.Timestamp("2024-12-31")], [1.0], "ms")
    assert data.have_data() and not data.have_spot_5m()
    with pytest.raises(FileNotFoundError, match="spot_5m.*optvol download"):
        data.load_spot_5m()
    write_bars(tmp_path / "raw" / "spot_5m", "2024-12", [pd.Timestamp("2024-12-31")], [1.0], "ms")
    assert data.have_spot_5m()


def test_download_takes_both_bar_sizes_up_to_the_pinned_month(monkeypatch, tmp_path):
    months = ("2026-11", "2026-12")
    monkeypatch.setattr(data, "_list_zip_keys", lambda prefix: [f"{prefix}BTCUSDT-x-{m}.zip" for m in months])
    fetched = []
    monkeypatch.setattr(data, "_fetch", lambda key, folder: fetched.append((folder.name, key)))
    data.download(tmp_path)
    assert {f for f in fetched if f[0] != "eoh"} == {
        ("spot", "data/spot/monthly/klines/BTCUSDT/1h/BTCUSDT-x-2026-11.zip"),
        ("spot_5m", "data/spot/monthly/klines/BTCUSDT/5m/BTCUSDT-x-2026-11.zip")}


@pytest.mark.data
@pytest.mark.skipif(not (data.have_data() and data.have_spot_5m()), reason="dataset absent")
def test_hourly_and_5_minute_closes_are_identical():
    hourly, fine = data.load_spot()["close"], data.load_spot_5m()["close"]
    both = pd.concat([hourly, fine], axis=1, join="inner")
    assert len(both) > 0.999 * len(hourly)
    assert (both.iloc[:, 0] == both.iloc[:, 1]).all()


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


def test_cache_is_never_visible_half_written(monkeypatch, tmp_path):
    cache = tmp_path / "x.parquet"

    def interrupted(self, path):
        Path(path).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    with pytest.raises(KeyboardInterrupt):
        data._write_cache(pd.DataFrame({"a": [1]}), cache)
    assert not cache.exists()
