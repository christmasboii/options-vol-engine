"""Download and clean the public Binance Vision files.

Three datasets are used:

* ``EOHSummary``: hourly snapshots of every listed BTC option, 2023-05-18 to 2023-10-23.
* hourly BTCUSDT spot bars, 2017-08 onwards;
* 5-minute BTCUSDT spot bars over the same months, used only as forecast inputs.

Raw files are never committed. They are cached under ``data/`` (or ``$OPTVOL_DATA``).

Timing: a row labelled ``hour = h`` is a snapshot taken at the END of that hour. The parity-implied
forward sits about 3 bps from the spot close at the end of hour h, and about 14 bps from the closes one
hour either side. ``ts`` below is therefore ``date + h + 1 hour``; using ``date + h`` would leak an hour.
"""

from __future__ import annotations

import hashlib
import os
import re
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
OPTIONS_PREFIX = "data/option/daily/EOHSummary/BTCUSDT/"
SPOT_PREFIX = "data/spot/monthly/klines/BTCUSDT/1h/"
SPOT_5M_PREFIX = "data/spot/monthly/klines/BTCUSDT/5m/"
SPOT_LAST_MONTH = "2026-11"  # pinned so that results do not move when new months appear
YEAR_SECONDS = 365.25 * 24 * 3600
MAX_ASK = 1e6  # the archive uses 1e8 as "no ask"


def data_dir() -> Path:
    return Path(os.environ.get("OPTVOL_DATA", Path(__file__).resolve().parents[2] / "data"))


def _get(url: str, attempts: int = 4) -> bytes:
    for i in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError:
            if i == attempts - 1:
                raise
    raise AssertionError("unreachable")


def _list_zip_keys(prefix: str) -> list[str]:
    xml = _get(f"{BUCKET}?prefix={prefix}&max-keys=1000").decode()
    if "<IsTruncated>true" in xml:
        raise RuntimeError(f"listing of {prefix} is truncated")
    return sorted(re.findall(r"<Key>([^<]+\.zip)</Key>", xml))


def _fetch(key: str, folder: Path) -> None:
    """Download one zip and verify it against the published SHA-256 checksum."""
    out = folder / key.rsplit("/", 1)[1]
    if out.exists():
        return
    body = _get(f"{BUCKET}/{key}")
    expected = _get(f"{BUCKET}/{key}.CHECKSUM").decode().split()[0]
    if hashlib.sha256(body).hexdigest() != expected:
        raise RuntimeError(f"checksum mismatch for {key}")
    tmp = out.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.rename(out)


def download(root: Path | None = None) -> None:
    """Fetch every raw file that is not there yet, so rerunning only adds what is missing."""
    root = root or data_dir()
    for prefix, name in ((OPTIONS_PREFIX, "eoh"), (SPOT_PREFIX, "spot"), (SPOT_5M_PREFIX, "spot_5m")):
        folder = root / "raw" / name
        folder.mkdir(parents=True, exist_ok=True)
        keys = _list_zip_keys(prefix)
        if name != "eoh":
            keys = [k for k in keys if k[-11:-4] <= SPOT_LAST_MONTH]
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda k: _fetch(k, folder), keys))


def _read_zip(path: Path, **kw) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        return pd.read_csv(f, **kw)


def _raw_files(name: str) -> list[Path]:
    files = sorted((data_dir() / "raw" / name).glob("*.zip"))
    if not files:
        raise FileNotFoundError(f"no {name} files in {data_dir() / 'raw'}; run `optvol download` "
                                "(it fetches only what is missing)")
    return files


def have_data() -> bool:
    """Options and hourly spot are here. An older download can lack 5-minute bars: see ``have_spot_5m``."""
    return all(any((data_dir() / "raw" / name).glob("*.zip")) for name in ("eoh", "spot"))


def have_spot_5m() -> bool:
    return any((data_dir() / "raw" / "spot_5m").glob("*.zip"))


def parse_symbol(symbols: pd.Series) -> pd.DataFrame:
    """``BTC-231229-20000-P`` -> expiry (08:00 UTC), strike, is_call."""
    parts = symbols.str.split("-", expand=True)
    return pd.DataFrame(
        {
            "expiry": pd.to_datetime(parts[1], format="%y%m%d") + pd.Timedelta(hours=8),
            "strike": parts[2].astype(float),
            "is_call": parts[3].eq("C"),
        }
    )


def clean_options(raw: pd.DataFrame) -> pd.DataFrame:
    """Tidy one or more raw daily files.

    Rows at or after expiry are dropped (the archive keeps some stale ones). Prices of 0 and the 1e8
    "no ask" marker become NaN, so ``mid`` exists only when there is a real two-sided quote.
    """
    raw = raw.reset_index(drop=True)
    df = parse_symbol(raw["symbol"])
    df.insert(0, "ts", pd.to_datetime(raw["date"]) + pd.to_timedelta(raw["hour"] + 1, unit="h"))
    df["symbol"] = raw["symbol"]
    bid, ask = raw["best_bid_price"], raw["best_ask_price"]
    df["bid"] = bid.where(bid > 0)
    df["ask"] = ask.where((ask > 0) & (ask < MAX_ASK))
    crossed = df["ask"] < df["bid"]
    df.loc[crossed, ["bid", "ask"]] = np.nan
    df["mid"] = (df["bid"] + df["ask"]) / 2
    for src, dst in (("mark_price", "mark"), ("mark_iv", "mark_iv"), ("delta", "mark_delta"),
                     ("volume_contracts", "volume"), ("openinterest_contracts", "open_interest")):
        df[dst] = raw[src]
    df["tau"] = (df["expiry"] - df["ts"]).dt.total_seconds() / YEAR_SECONDS
    df = df[df["tau"] > 0]
    return df.sort_values(["ts", "expiry", "strike", "is_call"], ignore_index=True)


def _write_cache(df: pd.DataFrame, cache: Path) -> None:
    """Write under a private name, then rename, so that a parallel reader never sees half a file."""
    tmp = cache.with_name(f"{cache.name}.{os.getpid()}.part")
    df.to_parquet(tmp)
    os.replace(tmp, cache)


def load_options() -> pd.DataFrame:
    """All option snapshots. Columns: ts, expiry, strike, is_call, symbol, bid, ask, mid, mark,
    mark_iv, mark_delta, volume, open_interest, tau (years)."""
    cache = data_dir() / "options.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = clean_options(pd.concat([_read_zip(f) for f in _raw_files("eoh")]))
    _write_cache(df, cache)
    return df


def _load_bars(name: str, length: pd.Timedelta) -> pd.DataFrame:
    """Bars of one length from ``raw/<name>``, indexed by END time, sorted, without duplicates.

    Missing bars stay missing: nothing is filled in, so callers must check the time between rows.
    """
    cache = data_dir() / f"{name}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    columns = ["open_time", "open", "high", "low", "close", "volume"]
    frames = []
    for f in _raw_files(name):
        x = _read_zip(f, header=None, usecols=range(6), names=columns)
        x = x.apply(pd.to_numeric, errors="coerce").dropna()  # drops the header row where there is one
        unit = "us" if x["open_time"].iloc[0] > 1e14 else "ms"  # the archive moved to microseconds in 2025
        x["ts"] = pd.to_datetime(x.pop("open_time").astype("int64"), unit=unit) + length
        frames.append(x)
    df = pd.concat(frames).set_index("ts").sort_index()
    df = df[~df.index.duplicated()]
    _write_cache(df, cache)
    return df


def load_spot() -> pd.DataFrame:
    """Hourly spot bars indexed by the bar's END time ``ts`` (when its close is known)."""
    return _load_bars("spot", pd.Timedelta(hours=1))


def load_spot_5m() -> pd.DataFrame:
    """5-minute spot bars indexed by the bar's END time ``ts``, like ``load_spot``."""
    return _load_bars("spot_5m", pd.Timedelta(minutes=5))
