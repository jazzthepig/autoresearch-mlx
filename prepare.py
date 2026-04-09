"""
GP Historical Data Preparation for autoresearch-mlx-gp.

Fetches historical GP data from DeFiLlama + Dune Analytics,
computes 5-pillar CIS scores retroactively, and saves GP_HISTORY.pkl.

Usage:
    python prepare.py        # full prep (fetch + compute)
    python prepare.py --dry-run  # test without fetching

Data output: data/GP_HISTORY.pkl
Panel data: GP × date × 5-pillar scores × returns
"""

import json
import math
import os
import pickle
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

MAX_SEQ_LEN = 2048  # kept for compatibility with AutoResearch structure
TIME_BUDGET = 300   # 5-minute budget per screening run

# Data directories
CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch-gp")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
GP_HISTORY_PATH = os.path.join(DATA_DIR, "GP_HISTORY.pkl")

# 5-Pillar CIS weights (defaults — screen.py will tune these)
DEFAULT_WEIGHTS = {
    "f": 0.25,   # Fundamental: TVL/FDV + revenue stability (Sharpe 1992)
    "m": 0.20,   # Momentum: 12mo momentum z-score (Carhart 1997)
    "o": 0.20,   # On-chain Risk: TVL stability (PStore 2003)
    "s": 0.15,   # Sentiment: DXY/VIX/10Y betas
    "a": 0.20,   # Alpha Independence: BTC/ETH residual R²
}

# Lookback windows (literature-backed)
LOOKBACK_FUNDAMENTAL = 252   # trading days (Sharpe 1992: 36mo style analysis)
LOOKBACK_MOMENTUM = 252      # trading days (Carhart 1997: 12mo momentum)
LOOKBACK_ALPHA = 252         # trading days (Sharpe 1992: 36mo)
LOOKBACK_ONCHAIN = 90        # days (TVL stability)
LOOKBACK_MACRO = 90          # days for DXY/VIX/10Y betas

# Thresholds
MIN_TVL_USD = 5_000_000


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class CISPillarScores:
    """5-pillar CIS scores for one GP at one point in time."""
    f: float   # Fundamental 0-100
    m: float   # Momentum 0-100
    o: float   # On-chain Risk 0-100
    s: float   # Sentiment 0-100
    a: float   # Alpha Independence 0-100

    # Sub-scores for debugging/transparency
    tvl_ratio: float = 0.0        # TVL/FDV ratio
    tvl_volatility: float = 0.0   # 30d TVL volatility
    momentum_z: float = 0.0       # 12mo momentum z-score
    cycle_accel: float = 0.0      # TVL trend acceleration
    macro_beta: float = 0.0       # SPY cross-asset beta
    btc_beta: float = 0.0         # BTC beta
    eth_beta: float = 0.0         # ETH beta
    dxy_beta: float = 0.0         # DXY beta proxy (via TLT)
    spy_beta: float = 0.0         # SPY beta
    qqq_beta: float = 0.0         # QQQ beta
    residual_r2: float = 0.0      # residual R² from 4-factor model
    strategy_independence: float = 0.0  # 1 - BTC/ETH explained variance


@dataclass
class GPDataPoint:
    """One GP's data at one timestamp."""
    gp_id: str
    timestamp: str  # ISO date
    pillars: CISPillarScores
    tvl_usd: float
    fdv_usd: float = 0.0
    returns: list[float] = field(default_factory=list)
    btc_returns: list[float] = field(default_factory=list)
    eth_returns: list[float] = field(default_factory=list)
    # EODHD TradFi returns (aligned to same period as returns)
    spy_returns: list[float] = field(default_factory=list)
    qqq_returns: list[float] = field(default_factory=list)
    gld_returns: list[float] = field(default_factory=list)
    tlt_returns: list[float] = field(default_factory=list)

    # --- Smart Money Signal Layer fields (Phase 1) ---
    # These are fetched from whale_tracker.py and added during data prep
    cex_net_flow_7d: float = 0.0         # CEX net flow (positive = net outflow from CEX = bullish)
    whale_tx_count_7d: int = 0           # 7d whale tx count (>$1M)
    whale_cex_deposit_7d: float = 0.0    # Whale → CEX volume (positive = selling pressure)
    whale_protocol_deposit_7d: float = 0.0  # Whale → Protocol volume (positive = accumulating)
    funding_rate_spread: float = 0.0     # Binance - Bybit funding rate differential
    token_unlock_pressure: float = 0.0   # Upcoming 30d unlocks / FDV ratio


@dataclass
class GPHierarchy:
    """Full historical dataset."""
    gps: dict[str, dict]  # gp_id -> metadata (name, strategy_type, chain)
    data: dict[str, list[GPDataPoint]]  # gp_id -> list of data points
    btc_price_history: list[float]
    eth_price_history: list[float]
    spy_price_history: list[float]  # EODHD SPY.US
    qqq_price_history: list[float]  # EODHD QQQ.US
    gld_price_history: list[float]  # EODHD GLD.US
    tlt_price_history: list[float]  # EODHD TLT.US
    timestamps: list[str]


# ---------------------------------------------------------------------------
# Data Fetching (DeFiLlama + Dune)
# ---------------------------------------------------------------------------

def fetch_defillama_protocols():
    """Fetch list of DeFi protocols with TVL from DeFiLlama."""
    import requests

    url = "https://api.llama.fi/protocols"
    max_retries = 5
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            protocols = resp.json()

            # Filter to protocols with meaningful TVL and identifiable strategy type
            filtered = []
            for p in protocols:
                tvl = p.get("tvl") or 0
                if tvl >= MIN_TVL_USD:
                    category = p.get("category", "").lower()
                    chains = p.get("chains", [])
                    filtered.append({
                        "id": p["slug"],
                        "name": p["name"],
                        "category": category,
                        "chains": chains,
                        "tvl": tvl,
                        "symbol": p.get("symbol", ""),
                    })
            print(f"  DeFiLlama: {len(filtered)} protocols with TVL >= ${MIN_TVL_USD/1e6:.0f}M")
            return filtered
        except Exception as e:
            print(f"  DeFiLlama attempt {attempt+1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt + 5)
    print("  DeFiLlama: all retries exhausted — using mock data")
    return []


def fetch_protocol_tvl_history(protocol_slug: str, days: int = 730):
    """Fetch TVL history for one protocol."""
    import requests

    url = f"https://api.llama.fi/protocol/{protocol_slug}"
    max_retries = 5
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            tvl_history = data.get("tvl", [])
            if not tvl_history:
                return []
            return tvl_history[-days:]
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt + 2)
    return []


def fetch_protocol_details(protocol_slug: str) -> dict:
    """
    Fetch protocol metadata including fees/revenue from DeFiLlama.
    Returns: {fees_24h, revenue_24h, mcap, fdv, ...}
    """
    import requests

    url = f"https://api.llama.fi/protocol/{protocol_slug}"
    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            return {
                "fees_24h": data.get("fees_24h") or data.get("fee_24h") or 0,
                "revenue_24h": data.get("revenue_24h") or 0,
                "mcap": data.get("mcap") or 0,
                "fdv": data.get("fdv") or 0,
                "symbol": data.get("symbol", ""),
                "name": data.get("name", ""),
            }
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    return {}


def fetch_binance_klines(symbol: str, interval: str = "1h", days: int = 30) -> list[dict]:
    """
    Fetch OHLCV candlestick data from Binance public API (no API key required).

    Args:
        symbol: Trading pair symbol (e.g., "BTCUSDT", "ETHUSDT")
        interval: Kline interval (1m, 5m, 15m, 1h, 4h, 1d, 1w)
        days: Number of days of history to fetch

    Returns:
        List of dicts: [{open_time, open, high, low, close, volume, close_time}, ...]
    """
    import requests

    url = "https://api.binance.com/api/v3/klines"
    interval_limits = {
        "1m": 1440, "5m": 1440, "15m": 960, "1h": 720, "4h": 720, "1d": 365, "1w": 520
    }
    max_per_request = 1000
    limit = min(interval_limits.get(interval, 1000), max_per_request)

    start_time_ms = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)

    all_klines = []
    params = {
        "symbol": symbol.upper(),
        "interval": interval,
        "limit": limit,
    }

    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        klines_raw = resp.json()

        for k in klines_raw:
            all_klines.append({
                "open_time": k[0],
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
                "close_time": k[6],
            })

        return all_klines
    except Exception as e:
        print(f"  Binance klines fetch failed for {symbol}: {e}")
        return []


def fetch_coingecko_token_data(coin_id: str, days: int = 30) -> dict:
    """Fetch enhanced token data from CoinGecko (Analyst/Pro tier: 300 req/min)."""
    import requests

    cg_key = os.environ.get("COINGECKO_API_KEY", "")
    base_url = "https://pro-api.coingecko.com/api/v3" if cg_key else "https://api.coingecko.com/api/v3"

    url = f"{base_url}/coins/{coin_id}"
    params = {
        "localization": False,
        "tickers": False,
        "market_data": True,
        "community_data": False,
        "developer_data": False,
        "sparkline": False,
    }
    headers = {"x-cg-pro-api-key": cg_key} if cg_key else {}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        md = data.get("market_data", {})
        return {
            "market_cap": md.get("market_cap", {}).get("usd", 0),
            "total_volume": md.get("total_volume", {}).get("usd", 0),
            "price_change_24h": md.get("price_change_24h", 0),
            "price_change_percentage_24h": md.get("price_change_percentage_24h", 0),
            "fdv": md.get("fully_diluted_valuation", {}).get("usd", 0),
            "current_price": md.get("current_price", {}).get("usd", 0),
        }
    except Exception as e:
        print(f"  CoinGecko fetch failed for {coin_id}: {e}")
        return {}


def fetch_coingecko_ohlc(coin_id: str, days: int = 7) -> list[dict]:
    """Fetch OHLC data from CoinGecko (Analyst tier: 300 req/min)."""
    import requests

    cg_key = os.environ.get("COINGECKO_API_KEY", "")
    base_url = "https://pro-api.coingecko.com/api/v3" if cg_key else "https://api.coingecko.com/api/v3"

    url = f"{base_url}/coins/{coin_id}/ohlc"
    params = {"vs_currency": "usd", "days": days}
    headers = {"x-cg-pro-api-key": cg_key} if cg_key else {}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return [{"timestamp": d[0], "open": d[1], "high": d[2], "low": d[3], "close": d[4]} for d in data]
    except Exception as e:
        print(f"  CoinGecko OHLC failed for {coin_id}: {e}")
        return []


def fetch_coingecko_market_chart(coin_id: str, days: int = 30) -> dict:
    """Fetch full market chart from CoinGecko (Analyst tier: 300 req/min)."""
    import requests

    cg_key = os.environ.get("COINGECKO_API_KEY", "")
    base_url = "https://pro-api.coingecko.com/api/v3" if cg_key else "https://api.coingecko.com/api/v3"

    url = f"{base_url}/coins/{coin_id}/market_chart"
    params = {"vs_currency": "usd", "days": days, "interval": "daily"}
    headers = {"x-cg-pro-api-key": cg_key} if cg_key else {}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"  CoinGecko market_chart failed for {coin_id}: {e}")
        return {}


# =============================================================================
# EODHD API (Paid - Historical TradFi Data)
# =============================================================================
# EODHD provides full historical daily candles for US stocks/ETFs/commodities.
# Format: "AAPL.US" for US stocks, "SPY.US" for ETFs, "GLD.US" for commodities.
# Docs: https://eodhd.com/api

EODHD_API_KEY = os.environ.get("EODHD_API_KEY", "")
EODHD_BASE_URL = "https://eodhd.com/api"


def fetch_eodhd_historical(symbol: str, period_days: int = 90) -> list[dict]:
    """
    Fetch historical daily OHLCV from EODHD (no rate limit on paid tier).
    """
    if not EODHD_API_KEY:
        print(f"  EODHD_API_KEY not set — skipping {symbol}")
        return []

    eodhd_symbol = symbol.upper()
    if not eodhd_symbol.endswith(".US"):
        eodhd_symbol = f"{eodhd_symbol}.US"

    try:
        import requests
        from datetime import datetime as _dt, timedelta as _td
        end_date = _dt.utcnow().strftime("%Y-%m-%d")
        start_date = (_dt.utcnow() - _td(days=period_days)).strftime("%Y-%m-%d")

        url = f"{EODHD_BASE_URL}/eod/{eodhd_symbol}"
        params = {
            "api_token": EODHD_API_KEY,
            "from": start_date,
            "to": end_date,
            "fmt": "json",
            "limit": period_days + 10,
        }
        resp = requests.get(url, params=params, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code == 401:
            print(f"  EODHD authentication failed for {eodhd_symbol}")
            return []
        elif resp.status_code != 200:
            print(f"  EODHD HTTP {resp.status_code} for {eodhd_symbol}")
            return []

        data = resp.json()
        if isinstance(data, list) and len(data) >= 2:
            return data
        return []
    except Exception as e:
        print(f"  EODHD failed for {eodhd_symbol}: {e}")
        return []


def compute_returns_from_prices(prices: list[float]) -> list[float]:
    """Compute daily returns from price series."""
    if len(prices) < 2:
        return []
    returns = []
    for i in range(1, len(prices)):
        pct = (prices[i] - prices[i-1]) / (prices[i-1] + 1e-10)
        returns.append(pct)
    return returns


def fetch_eodhd_returns(symbol: str, period_days: int = 90) -> list[float]:
    """Fetch daily returns from EODHD for a given symbol."""
    data = fetch_eodhd_historical(symbol, period_days)
    if not data:
        return []
    prices = [d.get("adjusted_close") or d.get("close") for d in data]
    prices = [p for p in prices if p is not None]
    return compute_returns_from_prices(prices)


# ---------------------------------------------------------------------------
# 5-Pillar CIS Scoring Functions
# ---------------------------------------------------------------------------


def _ols_beta(y: np.ndarray, x: np.ndarray) -> float:
    """Simple OLS beta: slope of y on x."""
    if len(y) < 10 or len(x) < 10 or len(y) != len(x):
        return 0.0
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    x_arr = np.array(x, dtype=np.float64)
    y_arr = np.array(y, dtype=np.float64)
    # Remove any NaN/inf
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if mask.sum() < 10:
        return 0.0
    x_arr = x_arr[mask]
    y_arr = y_arr[mask]
    try:
        cov = np.cov(y_arr, x_arr)
        if cov.shape != (2, 2) or cov[1, 1] == 0:
            return 0.0
        beta = cov[0, 1] / cov[1, 1]
        return float(beta) if np.isfinite(beta) else 0.0
    except:
        return 0.0


def compute_fundamental_score(
    tvl_usd: float,
    fdv_usd: float,
    tvl_series: list[float],
    returns_series: list[float],
) -> tuple[float, float, float]:
    """
    Compute F pillar (Fundamental) score.

    Components:
    - TVL/FDV ratio (higher = better, cap at 1.0)
    - TVL stability (30d volatility of daily % changes)

    Literature: Sharpe 1992 (36mo lookback for style analysis)

    Returns: (f_score, tvl_ratio, tvl_volatility)
    """
    # TVL/FDV ratio
    if fdv_usd > 0:
        tvl_ratio = min(tvl_usd / fdv_usd, 1.0)
    else:
        tvl_ratio = 0.0

    # TVL stability: vol of daily % changes over 30d (or available history)
    tvl_volatility = 0.0
    if len(tvl_series) >= 7:
        # Use last 30 days or available history
        window = min(30, len(tvl_series) - 1)
        tvl_chunk = tvl_series[-window:]
        pcts = []
        for i in range(1, len(tvl_chunk)):
            pct = abs((tvl_chunk[i] - tvl_chunk[i-1]) / (tvl_chunk[i-1] + 1e-10))
            pcts.append(pct)
        if pcts:
            tvl_volatility = np.mean(pcts)

    # Score: TVL/FDV contributes 60%, stability contributes 40%
    ratio_score = tvl_ratio * 60
    stability_score = max(0, 1 - tvl_volatility * 10) * 40
    f_score = float(np.clip(ratio_score + stability_score, 0, 100))

    return f_score, float(tvl_ratio), float(tvl_volatility)


def compute_momentum_score(returns_series: list[float]) -> tuple[float, float, float]:
    """
    Compute M pillar (Momentum) score.

    Components:
    - 12mo momentum z-score (Carhart): cumulative return over 252d normalized by vol
    - Cycle acceleration: TVL trend change (computed separately in screen.py)

    Literature: Carhart 1997 (12mo momentum with 1-month skip)

    Returns: (m_score, momentum_z, cycle_accel)
    """
    if len(returns_series) < 60:
        return 50.0, 0.0, 0.0

    # 12mo momentum (252 trading days, or available)
    lookback = min(LOOKBACK_MOMENTUM, len(returns_series))
    rets = np.array(returns_series[-lookback:])

    # Cumulative return
    cum_return = float(np.sum(rets))

    # Volatility (annualized)
    vol = float(np.std(rets)) * np.sqrt(252) if len(rets) > 0 else 1.0

    # Z-score: how many standard deviations from zero
    momentum_z = cum_return / (vol + 1e-10)

    # Map z-score to 0-100 (z=0 -> 50, z=2 -> 80, z=-2 -> 20)
    m_score = 50 + momentum_z * 15
    m_score = float(np.clip(m_score, 0, 100))

    # Cycle acceleration (trend change) — use returns variance as proxy
    # High variance in returns = regime change = lower momentum score
    ret_var = np.var(rets)
    cycle_accel = float(ret_var)

    return m_score, float(momentum_z), cycle_accel


def compute_onchain_score(
    tvl_series: list[float],
    returns_series: list[float],
    days: int = 90,
) -> tuple[float, float]:
    """
    Compute O pillar (On-chain Risk) score.

    Components:
    - TVL stability: low volatility of daily % changes over `days`
    - Active address proxy: based on TVL consistency

    Literature: PStore 2003 (60mo liquidity beta)

    Returns: (o_score, tvl_volatility)
    """
    if len(tvl_series) < 7:
        return 50.0, 0.0

    window = min(days, len(tvl_series) - 1)
    tvl_chunk = tvl_series[-window:]

    pcts = []
    for i in range(1, len(tvl_chunk)):
        pct = (tvl_chunk[i] - tvl_chunk[i-1]) / (tvl_chunk[i-1] + 1e-10)
        pcts.append(pct)

    if not pcts:
        return 50.0, 0.0

    # Volatility of daily % changes
    tvl_volatility = float(np.std(pcts))

    # Score: lower volatility = higher score
    # Typical DeFi TVL daily % change std is ~0.02-0.05
    o_score = max(0, 1 - tvl_volatility * 20) * 100
    o_score = float(np.clip(o_score, 0, 100))

    return o_score, tvl_volatility


def compute_sentiment_score(
    gp_returns: list[float],
    dxy_returns: list[float],
    spy_returns: list[float],
    qqq_returns: list[float],
    tlt_returns: list[float],
    gld_returns: list[float],
) -> tuple[float, float, float, float, float]:
    """
    Compute S pillar (Sentiment) score.

    Components:
    - DXY beta: sensitivity to US dollar strength (via TLT as proxy)
    - VIX beta proxy: sensitivity to volatility (via GLD inverse)
    - 10Y beta proxy: sensitivity to rates (via TLT)
    - SPY beta: sensitivity to equity market
    - QQQ beta: sensitivity to tech/Nasdaq

    Literature: Carhart momentum + macro sentiment factors

    Returns: (s_score, dxy_beta, spy_beta, qqq_beta, macro_beta)
    """
    if len(gp_returns) < 30:
        return 50.0, 0.0, 0.0, 0.0, 0.0

    gp_arr = np.array(gp_returns[-LOOKBACK_MACRO:])
    min_len = len(gp_arr)

    # DXY beta: use TLT returns as DXY proxy (inverted: TLT up when DXY weak)
    dxy_beta = 0.0
    if len(tlt_returns) >= min_len:
        tlt_arr = np.array(tlt_returns[-min_len:])
        dxy_beta = _ols_beta(gp_arr, -tlt_arr)  # invert TLT for DXY direction

    # SPY beta
    spy_beta = 0.0
    if len(spy_returns) >= min_len:
        spy_arr = np.array(spy_returns[-min_len:])
        spy_beta = _ols_beta(gp_arr, spy_arr)

    # QQQ beta
    qqq_beta = 0.0
    if len(qqq_returns) >= min_len:
        qqq_arr = np.array(qqq_returns[-min_len:])
        qqq_beta = _ols_beta(gp_arr, qqq_arr)

    # VIX proxy: GLD inverse (gold up when VIX up, roughly)
    vix_beta = 0.0
    if len(gld_returns) >= min_len:
        gld_arr = np.array(gld_returns[-min_len:])
        vix_beta = _ols_beta(gp_arr, gld_arr)

    # Macro beta: average absolute beta to SPY + QQQ (cross-asset exposure)
    macro_beta = (abs(spy_beta) + abs(qqq_beta)) / 2

    # Score: lower macro correlation/beta = higher sentiment independence
    # Penalize high SPY/QQQ betas (more traditional market tied = less crypto-native)
    beta_penalty = min(abs(spy_beta) + abs(qqq_beta), 2.0) / 2.0
    s_score = max(0, 1 - beta_penalty) * 100
    s_score = float(np.clip(s_score, 0, 100))

    return s_score, float(dxy_beta), float(spy_beta), float(qqq_beta), float(macro_beta)


def compute_alpha_score(
    gp_returns: list[float],
    btc_returns: list[float],
    eth_returns: list[float],
    spy_returns: list[float],
    qqq_returns: list[float],
) -> tuple[float, float, float, float, float]:
    """
    Compute A pillar (Alpha Independence) score.

    Uses 4-factor model (BTC, ETH, SPY_ortho, QQQ_ortho) to measure
    residual variance not explained by market factors.

    Literature: Carhart 4-factor model, Sharpe style analysis

    Returns: (a_score, btc_beta, eth_beta, spy_beta, residual_r2)
    """
    if len(gp_returns) < 30 or len(btc_returns) < 30:
        return 50.0, 0.0, 0.0, 0.0, 0.0

    lookback = min(LOOKBACK_ALPHA, len(gp_returns), len(btc_returns), len(eth_returns))
    ret_arr = np.array(gp_returns[-lookback:])
    btc_arr = np.array(btc_returns[-lookback:])
    eth_arr = np.array(eth_returns[-lookback:])

    if len(ret_arr) < 30 or len(btc_arr) < 30 or len(eth_arr) < 30:
        return 50.0, 0.0, 0.0, 0.0, 0.0

    # 2-factor model: r = alpha + beta_btc * btc + beta_eth * eth + epsilon
    X_2f = np.column_stack([np.ones(len(ret_arr)), btc_arr, eth_arr])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(X_2f, ret_arr, rcond=None)
        y_mean = np.mean(ret_arr)
        ss_tot = np.sum((ret_arr - y_mean) ** 2)
        ss_res = np.sum((ret_arr - X_2f @ coeffs) ** 2)
        r2_2f = 1 - (ss_res / (ss_tot + 1e-10))
        btc_beta = float(coeffs[1]) if len(coeffs) > 1 else 0.0
        eth_beta = float(coeffs[2]) if len(coeffs) > 2 else 0.0
    except:
        return 50.0, 0.0, 0.0, 0.0, 0.0

    # 4-factor model: add SPY_ortho, QQQ_ortho
    spy_beta = 0.0
    qqq_beta = 0.0
    residual_r2 = float(np.clip(r2_2f, 0, 1))

    if spy_returns and qqq_returns and len(spy_returns) >= lookback and len(qqq_returns) >= lookback:
        spy_arr = np.array(spy_returns[-lookback:])
        qqq_arr = np.array(qqq_returns[-lookback:])

        if not (np.any(np.isnan(spy_arr)) or np.any(np.isnan(qqq_arr))):
            # Orthogonalize SPY vs QQQ to avoid multicollinearity
            try:
                qqq_reshaped = np.column_stack([np.ones(len(qqq_arr)), qqq_arr])
                spy_coeffs, _, _, _ = np.linalg.lstsq(qqq_reshaped, spy_arr, rcond=None)
                spy_ortho = spy_arr - (qqq_reshaped @ spy_coeffs)

                X_4f = np.column_stack([np.ones(len(ret_arr)), btc_arr, eth_arr, spy_ortho])
                coeffs_4f, _, _, _ = np.linalg.lstsq(X_4f, ret_arr, rcond=None)
                ss_res_4f = np.sum((ret_arr - X_4f @ coeffs_4f) ** 2)
                r2_4f = 1 - (ss_res_4f / (ss_tot + 1e-10))

                # Residual R² from 4-factor = strategy independence
                residual_r2 = float(np.clip(r2_4f, 0, 1))
                spy_beta = float(coeffs_4f[3]) if len(coeffs_4f) > 3 else 0.0
            except:
                pass

    # Alpha independence score: residual R² * 100
    # Higher residual = more independent from BTC/ETH/SPY/QQQ
    strategy_independence = residual_r2
    a_score = residual_r2 * 100
    a_score = float(np.clip(a_score, 0, 100))

    return a_score, float(btc_beta), float(eth_beta), float(spy_beta), float(residual_r2)


def compute_cis_pillars(
    tvl_usd: float,
    fdv_usd: float,
    tvl_series: list[float],
    returns_series: list[float],
    btc_returns: list[float],
    eth_returns: list[float],
    spy_returns: list[float],
    qqq_returns: list[float],
    tlt_returns: list[float],
    gld_returns: list[float],
    days: int = 90,
) -> CISPillarScores:
    """
    Compute all 5 CIS pillars for a GP data point.

    Literature basis:
    - F (Fundamental): Sharpe 1992 (36mo lookback)
    - M (Momentum): Carhart 1997 (12mo momentum)
    - O (On-chain Risk): PStore 2003 (60mo liq beta)
    - S (Sentiment): Carhart momentum + macro betas
    - A (Alpha Independence): Carhart 4-factor, Sharpe style purity
    """
    f_score, tvl_ratio, tvl_vol = compute_fundamental_score(tvl_usd, fdv_usd, tvl_series, returns_series)
    m_score, momentum_z, cycle_accel = compute_momentum_score(returns_series)
    o_score, o_tvl_vol = compute_onchain_score(tvl_series, returns_series, days=days)
    s_score, dxy_beta, spy_beta_s, qqq_beta, macro_beta = compute_sentiment_score(
        returns_series, tlt_returns, spy_returns, qqq_returns, tlt_returns, gld_returns
    )
    a_score, btc_beta, eth_beta, spy_beta_a, residual_r2 = compute_alpha_score(
        returns_series, btc_returns, eth_returns, spy_returns, qqq_returns
    )

    return CISPillarScores(
        f=f_score,
        m=m_score,
        o=o_score,
        s=s_score,
        a=a_score,
        tvl_ratio=tvl_ratio,
        tvl_volatility=o_tvl_vol,
        momentum_z=momentum_z,
        cycle_accel=cycle_accel,
        macro_beta=macro_beta,
        btc_beta=btc_beta,
        eth_beta=eth_beta,
        dxy_beta=dxy_beta,
        spy_beta=spy_beta_a,
        qqq_beta=qqq_beta,
        residual_r2=residual_r2,
        strategy_independence=residual_r2,
    )


# ---------------------------------------------------------------------------
# Main Data Preparation
# ---------------------------------------------------------------------------


def build_gp_history(force_refresh: bool = False) -> GPHierarchy:
    """Build full GP historical dataset."""

    if not force_refresh and os.path.exists(GP_HISTORY_PATH):
        print(f"Loading cached GP history from {GP_HISTORY_PATH}")
        with open(GP_HISTORY_PATH, "rb") as f:
            return pickle.load(f)

    print("Building GP history dataset...")
    os.makedirs(DATA_DIR, exist_ok=True)

    # Fetch protocols
    protocols = fetch_defillama_protocols()
    if not protocols:
        print("  WARNING: No protocols fetched. Using fallback mock data.")
        return _build_mock_history()

    # Build BTC/ETH price history (for correlation calculations)
    btc_price = fetch_btc_price_history()
    eth_price = fetch_eth_price_history()

    # Build EODHD TradFi price histories (SPY, QQQ, GLD, TLT)
    def fetch_eodhd_prices(symbol: str, days: int = 730) -> list[float]:
        """Fetch adjusted close prices from EODHD."""
        raw = fetch_eodhd_historical(symbol, period_days=days)
        if not raw:
            return []
        prices = [d.get("adjusted_close") or d.get("close") for d in raw]
        return [p for p in prices if p is not None]

    spy_prices = fetch_eodhd_prices("SPY", days=730)
    qqq_prices = fetch_eodhd_prices("QQQ", days=730)
    gld_prices = fetch_eodhd_prices("GLD", days=730)
    tlt_prices = fetch_eodhd_prices("TLT", days=730)

    def align_macro_returns(macro_prices: list[float], timestamps: list) -> list[float]:
        """Align macro asset prices to GP timestamps and compute returns."""
        if len(macro_prices) < 2:
            return [0.0] * len(timestamps)
        returns = []
        ratio = len(macro_prices) / max(len(timestamps), 1)
        for i in range(len(timestamps)):
            idx = int(i * ratio)
            if idx >= len(macro_prices) - 1:
                idx = len(macro_prices) - 2
            pct = (macro_prices[idx + 1] - macro_prices[idx]) / (macro_prices[idx] + 1e-10)
            returns.append(pct)
        return returns

    # DeFi protocol categories to include (fixed: removed " stableswap" leading space bug)
    DEFI_CATEGORIES = {
        "lending", "dexes", "derivatives", "yield", "stableswap", "yieldaggregator",
        "liquidstaking", "nft", "options", "perpetuals", "insurance"
    }

    defi_protocols = [p for p in protocols if p.get("category", "").lower() in DEFI_CATEGORIES]
    defi_protocols = defi_protocols[:50]  # Limit to top 50 DeFi protocols
    print(f"  Filtered to {len(defi_protocols)} DeFi protocols (from {len(protocols)} total)")

    # Process each DeFi protocol
    gps = {}
    data = {}

    for protocol in defi_protocols:
        slug = protocol["id"]
        category = protocol.get("category", "").lower()
        print(f"  Processing {slug} ({category})...")

        # Fetch TVL history
        tvl_history = fetch_protocol_tvl_history(slug, days=730)
        if not tvl_history:
            continue

        # Fetch FDV from protocol details
        details = fetch_protocol_details(slug)
        fdv = details.get("fdv", 0) or 0

        # Convert TVL history to returns — handle both formats
        tvl_values = []
        tvl_timestamps = []
        for entry in tvl_history:
            if isinstance(entry, dict):
                ts = entry.get("date") or entry.get("timestamp")
                val = entry.get("totalLiquidityUSD") or entry.get("tvl")
                if ts and val:
                    tvl_timestamps.append(ts)
                    tvl_values.append(val)
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                tvl_timestamps.append(entry[0])
                tvl_values.append(entry[1])

        if len(tvl_values) < 30:
            print(f"    → Insufficient TVL history ({len(tvl_values)} points)")
            continue

        # Compute daily returns
        returns = []
        for i in range(1, len(tvl_values)):
            pct = (tvl_values[i] - tvl_values[i-1]) / (tvl_values[i-1] + 1e-10)
            returns.append(pct)

        # Align BTC/ETH returns
        btc_rets = compute_btc_aligned_returns(btc_price, tvl_timestamps)
        eth_rets = compute_eth_aligned_returns(eth_price, tvl_timestamps)
        spy_rets = align_macro_returns(spy_prices, tvl_timestamps)
        qqq_rets = align_macro_returns(qqq_prices, tvl_timestamps)
        gld_rets = align_macro_returns(gld_prices, tvl_timestamps)
        tlt_rets = align_macro_returns(tlt_prices, tvl_timestamps)

        # Store GP metadata
        gps[slug] = {
            "name": protocol["name"],
            "category": protocol["category"],
            "chains": protocol["chains"],
            "symbol": protocol.get("symbol", ""),
        }

        # Compute pillar scores at each timestamp (monthly sampling)
        monthly_data_points = []
        sample_interval = 30  # one data point per 30 days

        for i in range(0, len(tvl_values) - sample_interval, sample_interval):
            tvl_chunk = tvl_values[i:i+sample_interval]
            ret_chunk = returns[i:i+sample_interval] if i < len(returns) else []

            if len(ret_chunk) < 10:
                continue

            btc_chunk = btc_rets[i:i+sample_interval] if i < len(btc_rets) else []
            eth_chunk = eth_rets[i:i+sample_interval] if i < len(eth_rets) else []
            spy_chunk = spy_rets[i:i+sample_interval] if i < len(spy_rets) else []
            qqq_chunk = qqq_rets[i:i+sample_interval] if i < len(qqq_rets) else []
            gld_chunk = gld_rets[i:i+sample_interval] if i < len(gld_rets) else []
            tlt_chunk = tlt_rets[i:i+sample_interval] if i < len(tlt_rets) else []

            ts = tvl_timestamps[i] if i < len(tvl_timestamps) else 0
            ts_str = datetime.fromtimestamp(ts).isoformat() if isinstance(ts, (int, float)) else str(ts)

            pillars = compute_cis_pillars(
                tvl_usd=tvl_values[-1] if tvl_values else 0,
                fdv_usd=fdv,
                tvl_series=tvl_chunk,
                returns_series=ret_chunk,
                btc_returns=btc_chunk,
                eth_returns=eth_chunk,
                spy_returns=spy_chunk,
                qqq_returns=qqq_chunk,
                tlt_returns=tlt_chunk,
                gld_returns=gld_chunk,
                days=30,
            )

            monthly_data_points.append(GPDataPoint(
                gp_id=slug,
                timestamp=ts_str,
                pillars=pillars,
                tvl_usd=tvl_values[-1] if tvl_values else 0,
                fdv_usd=fdv,
                returns=ret_chunk,
                btc_returns=btc_chunk,
                eth_returns=eth_chunk,
                spy_returns=spy_chunk,
                qqq_returns=qqq_chunk,
                gld_returns=gld_chunk,
                tlt_returns=tlt_chunk,
            ))

        if monthly_data_points:
            data[slug] = monthly_data_points

    # Build hierarchy
    history = GPHierarchy(
        gps=gps,
        data=data,
        btc_price_history=btc_price,
        eth_price_history=eth_price,
        spy_price_history=spy_prices,
        qqq_price_history=qqq_prices,
        gld_price_history=gld_prices,
        tlt_price_history=tlt_prices,
        timestamps=sorted(set(ts for pts in data.values() for ts in [p.timestamp for p in pts])),
    )

    # Save
    with open(GP_HISTORY_PATH, "wb") as f:
        pickle.dump(history, f)
    print(f"  Saved GP history to {GP_HISTORY_PATH}")
    print(f"  {len(gps)} GPs, {len(history.timestamps)} timestamps")

    return history


def _build_mock_history() -> GPHierarchy:
    """Fallback mock data when API is unavailable."""
    print("  Using mock data for testing")

    gps = {
        "aave": {"name": "Aave", "category": "lending", "chains": ["Ethereum"], "symbol": "AAVE"},
        "compound": {"name": "Compound", "category": "lending", "chains": ["Ethereum"], "symbol": "COMP"},
        "uniswap": {"name": "Uniswap", "category": "dexes", "chains": ["Ethereum"], "symbol": "UNI"},
        "curve": {"name": "Curve", "category": "stableswap", "chains": ["Ethereum"], "symbol": "CRV"},
        "lido": {"name": "Lido", "category": "yield", "chains": ["Ethereum"], "symbol": "LDO"},
    }

    data = {}
    now = datetime.now()
    for gp_id, meta in gps.items():
        points = []
        for month_offset in range(24):  # 24 months of history
            ts = (now - timedelta(days=30 * (23 - month_offset))).isoformat()
            seed = abs(hash(gp_id)) % (2**32) + month_offset
            rng = np.random.RandomState(seed)

            # Generate realistic pillar scores for mock GP
            f_score = 40 + rng.rand() * 45        # F: 40-85
            m_score = 30 + rng.rand() * 50         # M: 30-80
            o_score = 50 + rng.rand() * 40         # O: 50-90
            s_score = 35 + rng.rand() * 40         # S: 35-75
            a_score = 25 + rng.rand() * 45         # A: 25-70

            # Sub-scores
            btc_beta = -0.2 + rng.rand() * 0.8     # BTC beta: -0.2 to 0.6
            eth_beta = 0.0 + rng.rand() * 0.7      # ETH beta: 0.0 to 0.7
            spy_beta = -0.1 + rng.rand() * 0.3    # SPY beta: -0.1 to 0.2
            qqq_beta = -0.05 + rng.rand() * 0.2   # QQQ beta: -0.05 to 0.15
            dxy_beta = -0.2 + rng.rand() * 0.4    # DXY beta: -0.2 to 0.2
            residual_r2 = 0.1 + rng.rand() * 0.4  # Residual R²: 0.1 to 0.5
            momentum_z = -1.5 + rng.rand() * 3.0  # momentum z-score: -1.5 to 1.5
            tvl_ratio = 0.05 + rng.rand() * 0.45   # TVL/FDV: 0.05 to 0.5
            tvl_vol = 0.01 + rng.rand() * 0.04    # TVL volatility: 0.01 to 0.05
            cycle_accel = 0.0 + rng.rand() * 0.1   # cycle acceleration

            pillars = CISPillarScores(
                f=f_score, m=m_score, o=o_score, s=s_score, a=a_score,
                tvl_ratio=tvl_ratio, tvl_volatility=tvl_vol,
                momentum_z=momentum_z, cycle_accel=cycle_accel,
                macro_beta=abs(spy_beta) + abs(qqq_beta),
                btc_beta=btc_beta, eth_beta=eth_beta,
                dxy_beta=dxy_beta, spy_beta=spy_beta, qqq_beta=qqq_beta,
                residual_r2=residual_r2,
                strategy_independence=residual_r2,
            )

            daily_rets = (rng.rand(30) - 0.48) * 0.05
            btc_rets = (rng.rand(30) - 0.48) * 0.08
            eth_rets = (rng.rand(30) - 0.48) * 0.08
            spy_rets = (rng.rand(30) - 0.48) * 0.02
            qqq_rets = (rng.rand(30) - 0.48) * 0.03
            gld_rets = (rng.rand(30) - 0.48) * 0.015
            tlt_rets = (rng.rand(30) - 0.48) * 0.02

            points.append(GPDataPoint(
                gp_id=gp_id,
                timestamp=ts,
                pillars=pillars,
                tvl_usd=1e8 + rng.rand() * 1e9,
                fdv_usd=1e9 + rng.rand() * 5e9,
                returns=daily_rets.tolist(),
                btc_returns=btc_rets.tolist(),
                eth_returns=eth_rets.tolist(),
                spy_returns=spy_rets.tolist(),
                qqq_returns=qqq_rets.tolist(),
                gld_returns=gld_rets.tolist(),
                tlt_returns=tlt_rets.tolist(),
            ))
        data[gp_id] = points

    btc_price = (1 + (np.random.rand(730) - 0.48) * 0.1).cumprod() * 50000
    eth_price = (1 + (np.random.rand(730) - 0.48) * 0.1).cumprod() * 3000
    spy_price = (1 + (np.random.rand(730) - 0.48) * 0.015).cumprod() * 450
    qqq_price = (1 + (np.random.rand(730) - 0.48) * 0.02).cumprod() * 380
    gld_price = (1 + (np.random.rand(730) - 0.48) * 0.01).cumprod() * 180
    tlt_price = (1 + (np.random.rand(730) - 0.48) * 0.015).cumprod() * 95

    return GPHierarchy(
        gps=gps, data=data,
        btc_price_history=btc_price.tolist(),
        eth_price_history=eth_price.tolist(),
        spy_price_history=spy_price.tolist(),
        qqq_price_history=qqq_price.tolist(),
        gld_price_history=gld_price.tolist(),
        tlt_price_history=tlt_price.tolist(),
        timestamps=sorted(set(p.timestamp for pts in data.values() for p in pts)),
    )


def fetch_btc_price_history(days: int = 730) -> list:
    """Fetch BTC price history from CoinGecko (uses COINGECKO_API_KEY for Analyst tier)."""
    import requests
    cg_key = os.environ.get("COINGECKO_API_KEY", "")
    base_url = "https://pro-api.coingecko.com/api/v3" if cg_key else "https://api.coingecko.com/api/v3"

    try:
        url = f"{base_url}/coins/bitcoin/market_chart"
        params = {"vs_currency": "usd", "days": days, "interval": "daily"}
        headers = {"x-cg-pro-api-key": cg_key} if cg_key else {}
        resp = requests.get(url, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        prices = resp.json().get("prices", [])
        print(f"  BTC: {len(prices)} data points from CoinGecko {'Pro' if cg_key else 'free'}")
        return [p[1] for p in prices]
    except Exception as e:
        print(f"  BTC price fetch failed: {e}, using mock")
        return (1 + (np.random.rand(days) - 0.48) * 0.1).cumprod() * 50000


def fetch_eth_price_history(days: int = 730) -> list:
    """Fetch ETH price history from CoinGecko (uses COINGECKO_API_KEY for Analyst tier)."""
    import requests
    cg_key = os.environ.get("COINGECKO_API_KEY", "")
    base_url = "https://pro-api.coingecko.com/api/v3" if cg_key else "https://api.coingecko.com/api/v3"

    try:
        url = f"{base_url}/coins/ethereum/market_chart"
        params = {"vs_currency": "usd", "days": days, "interval": "daily"}
        headers = {"x-cg-pro-api-key": cg_key} if cg_key else {}
        resp = requests.get(url, params=params, headers=headers, timeout=30)
        resp.raise_for_status()
        prices = resp.json().get("prices", [])
        print(f"  ETH: {len(prices)} data points from CoinGecko {'Pro' if cg_key else 'free'}")
        return [p[1] for p in prices]
    except Exception as e:
        print(f"  ETH price fetch failed: {e}, using mock")
        return (1 + (np.random.rand(days) - 0.48) * 0.1).cumprod() * 3000


def compute_btc_aligned_returns(btc_prices: list, timestamps: list) -> list:
    """Align BTC prices to GP timestamps and compute returns."""
    if len(btc_prices) < 2:
        return [0.0] * len(timestamps)

    returns = []
    ratio = len(btc_prices) / max(len(timestamps), 1)
    for i in range(len(timestamps)):
        idx = int(i * ratio)
        if idx >= len(btc_prices) - 1:
            idx = len(btc_prices) - 2
        pct = (btc_prices[idx + 1] - btc_prices[idx]) / (btc_prices[idx] + 1e-10)
        returns.append(pct)
    return returns


def compute_eth_aligned_returns(eth_prices: list, timestamps: list) -> list:
    """Align ETH prices to GP timestamps and compute returns."""
    if len(eth_prices) < 2:
        return [0.0] * len(timestamps)

    returns = []
    ratio = len(eth_prices) / max(len(timestamps), 1)
    for i in range(len(timestamps)):
        idx = int(i * ratio)
        if idx >= len(eth_prices) - 1:
            idx = len(eth_prices) - 2
        pct = (eth_prices[idx + 1] - eth_prices[idx]) / (eth_prices[idx] + 1e-10)
        returns.append(pct)
    return returns


# ---------------------------------------------------------------------------
# Smart Money Signal Layer — Market Context Fetching
# ---------------------------------------------------------------------------

def fetch_market_context(gp_id: str, days: int = 7) -> dict:
    """
    Fetch market context data for a GP (whale flows, CEX flows, funding rates).

    This function tries to use whale_tracker.py if available, otherwise returns
    zeros. The real data is fetched by whale_tracker.py and passed to signals.

    Args:
        gp_id: Protocol slug (e.g., "uniswap", "aave")
        days: Lookback window

    Returns:
        dict with keys: cex_net_flow_7d, whale_tx_count_7d, whale_cex_deposit_7d,
                       whale_protocol_deposit_7d, funding_rate_spread, token_unlock_pressure,
                       stablecoin_supply_change_7d
    """
    try:
        from data.whale_tracker import fetch_market_context as _fetch_ctx
        ctx = _fetch_ctx(asset="BTC", protocol_id=gp_id)
        return {
            "cex_net_flow_7d": ctx.cex_net_flow_7d,
            "whale_tx_count_7d": ctx.whale_tx_count_7d,
            "whale_cex_deposit_7d": ctx.whale_cex_deposit_7d,
            "whale_protocol_deposit_7d": ctx.whale_protocol_deposit_7d,
            "funding_rate_spread": ctx.funding_rate_spread,
            "token_unlock_pressure": ctx.token_unlock_pressure,
            "stablecoin_supply_change_7d": ctx.stablecoin_supply_change_7d,
        }
    except Exception:
        # whale_tracker not available or API call failed — return zeros
        return {
            "cex_net_flow_7d": 0.0,
            "whale_tx_count_7d": 0,
            "whale_cex_deposit_7d": 0.0,
            "whale_protocol_deposit_7d": 0.0,
            "funding_rate_spread": 0.0,
            "token_unlock_pressure": 0.0,
            "stablecoin_supply_change_7d": 0.0,
        }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare GP historical data")
    parser.add_argument("--dry-run", action="store_true", help="Test without fetching")
    parser.add_argument("--refresh", action="store_true", help="Force refresh cache")
    args = parser.parse_args()

    if args.dry_run:
        print("Dry run — testing with mock data")
        history = _build_mock_history()
        # Save mock data for screen.py to use
        os.makedirs(os.path.dirname(GP_HISTORY_PATH), exist_ok=True)
        with open(GP_HISTORY_PATH, "wb") as f:
            pickle.dump(history, f)
        print(f"  Saved mock data to {GP_HISTORY_PATH}")
    else:
        history = build_gp_history(force_refresh=args.refresh)

    print(f"\nDataset ready: {len(history.gps)} GPs")
    print(f"Time range: {min(history.timestamps)[:10]} → {max(history.timestamps)[:10]}")
    print(f"Output: {GP_HISTORY_PATH}")
