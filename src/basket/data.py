"""Data access: constituent prices, CBOE correlation index history, option chains.

Prices go through yfinance and are mirrored to data/prices.csv. The CBOE implied correlation
indices come straight from the CBOE public CSV endpoint.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from .universe import DATA_DIR

CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{index}_History.csv"


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    return df.droplevel(1, axis=1) if isinstance(df.columns, pd.MultiIndex) else df


SESSION_FINAL = "16:30"  # New York time: the VIX trades until 16:15 and Yahoo quotes it 15 minutes late


def completed_sessions(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop the bar of a US session that has not closed yet. Yahoo serves it like any other day, and the
    scheduled runs can start hours late, in the middle of the next session."""
    if df.empty:
        return df
    now = now if now is not None else pd.Timestamp.now(tz="America/New_York")
    last = now.tz_localize(None).normalize()
    if now.strftime("%H:%M") < SESSION_FINAL:
        last -= pd.Timedelta(days=1)
    return df[df.index <= last]


def _read_mirror(path: Path) -> pd.DataFrame:
    return completed_sessions(pd.read_csv(path, index_col=0, parse_dates=True))


def load_prices(tickers: list[str], start: str = "2010-01-01", offline: bool = False) -> pd.DataFrame:
    """Adjusted closes, one column per ticker. Cached per start date in data/prices_<start>.csv so a
    short request (the daily snapshot needs 2024+) never clobbers the long history."""
    path = DATA_DIR / f"prices_{start}.csv"
    if offline and path.exists():
        cached = _read_mirror(path)
        have = [t for t in tickers if t in cached]
        return cached[have]
    try:
        raw = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=True)
    except Exception:
        raw = pd.DataFrame()
    if raw.empty:
        return _read_mirror(path) if path.exists() else pd.DataFrame()
    close = raw["Close"] if "Close" in raw else _flatten(raw)
    close = close.dropna(how="all")
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.index.name = "Date"
    close = completed_sessions(close)
    close.to_csv(path)
    return close


def load_cboe_index(index: str = "COR1M", offline: bool = False) -> pd.Series:
    """Daily close of a CBOE index (COR1M, COR3M, VIX...) since inception."""
    path = DATA_DIR / f"cboe_{index}.csv"
    if not offline or not path.exists():
        try:
            r = requests.get(CBOE_URL.format(index=index), timeout=30, allow_redirects=True)
            r.raise_for_status()
            path.write_bytes(r.content)
        except Exception:
            pass
    if not path.exists():
        return pd.Series(dtype=float, name=index)
    df = pd.read_csv(path)
    df["DATE"] = pd.to_datetime(df["DATE"])
    close = df.set_index("DATE")["CLOSE"].rename(index)
    return close if offline else _add_latest_close(close, index)


def _add_latest_close(close: pd.Series, index: str) -> pd.Series:
    """CBOE publishes its file a day late: add the sessions closed since then from Yahoo."""
    try:
        raw = _flatten(yf.download(f"^{index}", start=close.index[-1], auto_adjust=False, progress=False))
        new = raw["Close"].dropna()
        new.index = pd.to_datetime(new.index).tz_localize(None)
        new = completed_sessions(new[new.index > close.index[-1]])
    except Exception:
        return close
    return close if new.empty else pd.concat([close, new]).rename(close.name)


def option_chain(ticker: str, target_days: int = 30) -> tuple[pd.DataFrame, pd.Timestamp, float]:
    """Calls and puts for the listed expiry closest to `target_days`, with spot.
    Same layout as the vol-dashboard project: strike, type, last, iv_yahoo, bid, ask, volume, openInterest."""
    tk = yf.Ticker(ticker)
    expiries = tk.options
    if not expiries:
        return pd.DataFrame(), pd.NaT, float("nan")
    today = pd.Timestamp.today().normalize()
    exp_dates = [pd.Timestamp(e) for e in expiries]
    candidates = [e for e in exp_dates if (e - today).days >= 7] or exp_dates
    expiry = min(candidates, key=lambda e: abs((e - today).days - target_days))
    chain = tk.option_chain(expiry.strftime("%Y-%m-%d"))
    cols = ["strike", "lastPrice", "impliedVolatility", "bid", "ask", "volume", "openInterest"]
    df = pd.concat([chain.calls[cols].assign(type="call"), chain.puts[cols].assign(type="put")], ignore_index=True)
    df = df.rename(columns={"impliedVolatility": "iv_yahoo", "lastPrice": "last"})
    hist = tk.history(period="5d")
    spot = float(hist["Close"].iloc[-1]) if not hist.empty else float("nan")
    return df, expiry, spot


def next_earnings(ticker: str) -> pd.Timestamp | None:
    """Next earnings date if Yahoo knows it. Single-name IV is inflated into earnings, which matters for dispersion."""
    try:
        cal = yf.Ticker(ticker).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if dates:
            d = pd.Timestamp(dates[0])
            return d if d >= pd.Timestamp.today().normalize() else None
    except Exception:
        return None
    return None


def load_pit_prices(tickers: list[str], start: str = "2005-01-01", offline: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split-adjusted closes (for market caps) and total-return closes (for returns) of the candidate universe,
    mirrored to data/pit_close.csv.gz and data/pit_adj.csv.gz."""
    from .universe import PIT_ADJ, PIT_CLOSE

    def cached():
        return (_read_mirror(PIT_CLOSE), _read_mirror(PIT_ADJ))

    if offline and PIT_CLOSE.exists() and PIT_ADJ.exists():
        return cached()
    try:
        raw = yf.download(tickers, start=start, auto_adjust=False, progress=False, threads=True)
        close, adj = raw["Close"].dropna(how="all"), raw["Adj Close"].dropna(how="all")
        if len(close) < 1000 or close.shape[1] < 0.9 * len(tickers):
            raise ValueError("incomplete download")
    except Exception:  # rate-limited or offline: fall back to the committed mirror
        if PIT_CLOSE.exists() and PIT_ADJ.exists():
            return cached()
        raise
    for df in (close, adj):
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "Date"
    close, adj = completed_sessions(close), completed_sessions(adj)
    close.round(4).to_csv(PIT_CLOSE)
    adj.round(4).to_csv(PIT_ADJ)
    return close, adj


def point_in_time_universe(offline: bool = False, top_n: int = 50) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Returns of the candidate universe, approximate point-in-time top-N weights and SPY, ready for
    `realized_correlation_history` and `decomposition.decompose`. Returns (prices, weights, spy), prices
    total-return adjusted. See `universe.point_in_time_weights` for how membership is approximated."""
    from .universe import PIT_SHARES, load_candidates, point_in_time_weights
    shares = (pd.read_csv(PIT_SHARES) if PIT_SHARES.exists() else load_candidates()).set_index("ticker")["shares"]
    close, adj = load_pit_prices(list(shares.index) + ["SPY"], offline=offline)
    spy = adj["SPY"]
    close, adj = close.drop(columns=["SPY"], errors="ignore"), adj.drop(columns=["SPY"], errors="ignore")
    return adj, point_in_time_weights(close, shares, top_n), spy
