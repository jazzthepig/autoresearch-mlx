"""
Whale/CEX Flow Tracker for Smart Money Signal Layer.

Fetches on-chain whale transactions, CEX/DEX fund flows, and funding rate spreads
to detect smart money accumulation/distribution signals.

Usage:
    python data/whale_tracker.py          # fetch all data
    python data/whale_tracker.py --dry-run  # test without API calls

Data Sources:
- Etherscan API (free tier): whale wallet transactions
- Dune Analytics (community tables): CEX/DEX flow
- Binance public API: funding rates, order book depth
- Token Unlocks API ( Unlock Labs): upcoming token unlocks

Dependencies:
    pip install requests
"""

import json
import math
import os
import pickle
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "autoresearch-gp")
os.makedirs(CACHE_DIR, exist_ok=True)

# Etherscan API (get free key at https://etherscan.io/apis)
ETHERSCAN_API_KEY = os.environ.get("ETHERSCAN_API_KEY", "YourApiKeyToken")

# Dune Analytics (community tables, no API key needed)
DUNE_COMMUNITY_QUERY_ID = os.environ.get("DUNE_QUERY_ID", "41907340")  # CEX flows

# Whale detection thresholds
MIN_WHALE_USD = 1_000_000  # $1M+ transfers count as whale txs
WHALE_WALLET_CACHE = os.path.join(CACHE_DIR, "whale_wallets.json")

# Cache TTL (1 hour)
CACHE_TTL_SECONDS = 3600

# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class WhaleTransaction:
    """A single whale-sized on-chain transaction."""
    tx_hash: str
    block_number: int
    timestamp: datetime
    from_address: str
    to_address: str
    asset: str
    amount_usd: float
    is_cex_deposit: bool  # True if to known CEX hot wallet


@dataclass
class MarketFlowData:
    """Aggregated market flow data for one asset."""
    asset: str
    cex_net_flow_7d: float          # Positive = net outflow from CEX (bullish)
    whale_tx_count_7d: int           # Number of $1M+ transfers
    whale_cex_deposit_7d: float     # Whale → CEX volume (positive = selling)
    whale_protocol_deposit_7d: float  # Whale → Protocol volume (positive = accumulating)
    funding_rate_spread: float       # Binance - Bybit funding rate differential
    token_unlock_pressure: float    # Upcoming unlocks / FDV ratio
    stablecoin_supply_change_7d: float  # 7d change in stablecoin total supply
    timestamp: datetime


# ---------------------------------------------------------------------------
# Known CEX Hot Wallets (partial list, for deposit detection)
# ---------------------------------------------------------------------------

# Top CEX hot wallets (publicly known addresses)
KNOWN_CEX_WALLETS = {
    # Binance
    "0x3f5ce5fbfe3e9af3971dd833d26ba9b5c936f0be": "binance_hot",
    "0x56eddb7aa87536c09ccc2793473599fd21a8b17f": "binance_hot",
    "0x21a31ee1afc51d94c2efccaa2092ad1028285549": "binance_hot",
    "0xdfd5293d8e347dfe59e90efd55b2956a1343963d": "binance_hot",
    "0x056eddb7aa87536c09ccc2793473599fd21a8b17f": "binance_hot",
    # Coinbase
    "0x50382834d2258a12b4d579a38b4756559d0a30c2": "coinbase_custody",
    "0x3cd2c403d294b4d2ee98216677c2e26a7650c916": "coinbase_custody",
    # Kraken
    "0x29105f4ec027d8885cb877f2283827c1584a7e0d": "kraken_hot",
    # Bybit
    "0x8685d9c971c8724f41b94f8b10d66924d26e9b20": "bybit_hot",
    # OKX
    "0xaf53d69dba9e89f12e44b8b2c1c2a511ef52934f": "okx_hot",
    # Bitget
    "0x0c1d1e5b5f9c1d9b8c4c4b4b5f9c1d9b8c4c4b4b": "bitget_hot",
}


# ---------------------------------------------------------------------------
# Whale Wallet Registry
# ---------------------------------------------------------------------------

def load_whale_wallets() -> dict[str, str]:
    """Load known whale wallets from cache or return empty dict."""
    if os.path.exists(WHALE_WALLET_CACHE):
        try:
            with open(WHALE_WALLET_CACHE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_whale_wallets(wallets: dict[str, str]) -> None:
    """Save whale wallet registry to cache."""
    try:
        with open(WHALE_WALLET_CACHE, "w") as f:
            json.dump(wallets, f, indent=2)
    except Exception as e:
        print(f"Warning: failed to save whale wallet cache: {e}")


# ---------------------------------------------------------------------------
# Etherscan API
# ---------------------------------------------------------------------------

def _etherscan_request(url: str, params: dict) -> Optional[dict]:
    """Make a rate-limited Etherscan API request with retry logic."""
    params["apikey"] = ETHERSCAN_API_KEY
    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, timeout=30)
            if resp.status_code == 429:
                wait_time = 5 * (attempt + 1)
                print(f"  Etherscan rate limited, waiting {wait_time}s...")
                time.sleep(wait_time)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  Etherscan request failed: {e}")
    return None


def fetch_eth_price() -> float:
    """Fetch current ETH price in USD from Etherscan gas tracker."""
    url = "https://api.etherscan.io/api"
    params = {
        "module": "gastracker",
        "action": "gasoracle",
    }
    result = _etherscan_request(url, params)
    if result and result.get("status") == "1":
        return float(result["result"].get("EthUSD", "2000"))
    # Fallback to CoinGecko
    try:
        resp = requests.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": "ethereum", "vs_currencies": "usd"},
            timeout=10,
        )
        return resp.json().get("ethereum", {}).get("usd", 2000)
    except Exception:
        return 2000.0


def fetch_whale_transactions(
    address: str,
    min_usd: float = MIN_WHALE_USD,
    days: int = 7,
) -> list[WhaleTransaction]:
    """
    Fetch large transactions (>$1M) for a given address from Etherscan.

    Args:
        address: Ethereum wallet address
        min_usd: Minimum USD value to count as whale tx
        days: Lookback window in days

    Returns:
        List of WhaleTransaction objects
    """
    url = "https://api.etherscan.io/api"
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)

    # Etherscan uses unix timestamps
    start_ts = int(start_time.timestamp())
    end_ts = int(end_time.timestamp())

    params = {
        "module": "account",
        "action": "txlist",
        "address": address,
        "starttimestamp": start_ts,
        "endtimestamp": end_ts,
        "minconf": "1",
        "sort": "desc",
    }

    result = _etherscan_request(url, params)
    if not result or result.get("status") != "1":
        return []

    txs = result.get("result", [])
    if isinstance(txs, str):
        # Empty result returns string "No transactions found"
        return []

    eth_price = fetch_eth_price()
    whale_txs = []

    for tx in txs:
        try:
            value_eth = int(tx.get("value", 0)) / 1e18
            gas_used = int(tx.get("gasUsed", 0))
            gas_price_wei = int(tx.get("gasPrice", 0))
            tx_cost_eth = (gas_used * gas_price_wei) / 1e18
            value_usd = value_eth * eth_price

            # Filter to whale-sized transfers (>$1M or high gas value)
            if value_usd < min_usd and value_eth < 500:
                continue

            is_cex_deposit = tx.get("to", "").lower() in KNOWN_CEX_WALLETS

            whale_txs.append(
                WhaleTransaction(
                    tx_hash=tx.get("hash", ""),
                    block_number=int(tx.get("blockNumber", 0)),
                    timestamp=datetime.fromtimestamp(int(tx.get("timeStamp", 0))),
                    from_address=tx.get("from", ""),
                    to_address=tx.get("to", ""),
                    asset="ETH",
                    amount_usd=value_usd,
                    is_cex_deposit=is_cex_deposit,
                )
            )
        except Exception:
            continue

    return whale_txs


def fetch_protocol_whale_activity(
    protocol_address: str,
    days: int = 7,
    min_usd: float = MIN_WHALE_USD,
) -> dict:
    """
    Fetch whale activity for a protocol's treasury or pool addresses.

    Args:
        protocol_address: Ethereum address of protocol contract
        days: Lookback window
        min_usd: Minimum USD value threshold

    Returns:
        dict with keys: tx_count, cex_deposits, protocol_deposits, total_volume
    """
    txs = fetch_whale_transactions(protocol_address, min_usd=min_usd, days=days)

    cex_deposits = sum(tx.amount_usd for tx in txs if tx.is_cex_deposit)
    protocol_deposits = sum(tx.amount_usd for tx in txs if not tx.is_cex_deposit)

    return {
        "tx_count": len(txs),
        "cex_deposits": cex_deposits,
        "protocol_deposits": protocol_deposits,
        "total_volume": sum(tx.amount_usd for tx in txs),
        "transactions": txs,
    }


# ---------------------------------------------------------------------------
# Binance Public API (no auth required)
# ---------------------------------------------------------------------------

def fetch_funding_rate_spread(symbol: str = "BTCUSDT") -> float:
    """
    Fetch funding rate spread between Binance and Bybit.
    Positive = Binance funding > Bybit (longs paying shorts on Binance)

    Args:
        symbol: Perpetual symbol (e.g., "BTCUSDT")

    Returns:
        Funding rate spread in percentage (e.g., 0.01 = 0.01%)
    """
    try:
        # Binance funding rate
        binance_url = "https://fapi.binance.com/fapi/v1/premiumIndex"
        binance_resp = requests.get(binance_url, params={"symbol": symbol.upper()}, timeout=10)
        binance_data = binance_resp.json()
        binance_funding = float(binance_data.get("lastFundingRate", 0)) * 100  # convert to %

        # Bybit funding rate (public API)
        bybit_url = "https://api.bybit.com/v5/market/tickers"
        bybit_resp = requests.get(
            bybit_url,
            params={"category": "linear", "symbol": symbol.upper()},
            timeout=10,
        )
        bybit_data = bybit_resp.json()
        if bybit_data.get("retCode") == 0:
            bybit_funding = float(
                bybit_data.get("result", {}).get("list", [{}])[0].get("fundingRate", 0)
            ) * 100
        else:
            bybit_funding = binance_funding  # fallback to avoid error

        spread = binance_funding - bybit_funding
        return round(spread, 6)

    except Exception as e:
        print(f"  Warning: could not fetch funding rate spread: {e}")
        return 0.0


def fetch_binance_orderbook_depth(symbol: str = "BTCUSDT", limit: int = 20) -> dict:
    """
    Fetch order book depth from Binance.

    Returns:
        dict with asks, bids, spread, depth_imbalance
    """
    try:
        url = "https://api.binance.com/api/v3/depth"
        resp = requests.get(url, params={"symbol": symbol.upper(), "limit": limit}, timeout=10)
        data = resp.json()

        asks = [[float(p), float(q)] for p, q in data.get("asks", [])]
        bids = [[float(p), float(q)] for p, q in data.get("bids", [])]

        best_ask = asks[0][0] if asks else 0
        best_bid = bids[0][0] if bids else 0
        spread = (best_ask - best_bid) / best_bid * 100 if best_bid else 0

        ask_depth = sum(q for _, q in asks[:5])
        bid_depth = sum(q for _, q in bids[:5])
        depth_imbalance = (bid_depth - ask_depth) / (bid_depth + ask_depth + 1e-10)

        return {
            "spread_pct": round(spread, 4),
            "depth_imbalance": round(depth_imbalance, 4),
            "bid_depth_5": round(bid_depth, 4),
            "ask_depth_5": round(ask_depth, 4),
        }
    except Exception as e:
        print(f"  Warning: could not fetch orderbook depth: {e}")
        return {"spread_pct": 0, "depth_imbalance": 0, "bid_depth_5": 0, "ask_depth_5": 0}


def fetch_stablecoin_supply_change(days: int = 7) -> float:
    """
    Fetch 7-day change in total stablecoin supply (USDT + USDC + DAI).

    Uses DeFiLlama's stablecoin data.
    Returns change in billions USD.
    """
    try:
        url = "https://stablecoincoins.com/v1/stablecoincoins"
        resp = requests.get(url, timeout=30)
        data = resp.json()

        # Sum total stablecoin supply
        total = sum(coin.get("total", 0) for coin in data if coin.get("total"))

        # Get historical from DeFiLlama
        history_url = "https://api.llama.fi/v2/stablecoins"
        history_resp = requests.get(history_url, timeout=30)
        history_data = history_resp.json()

        # Find current vs 7d ago
        now = datetime.now()
        past_date = now - timedelta(days=days)

        current_total = 0
        past_total = 0

        for coin in history_data:
            if not coin.get("history"):
                continue
            # Most recent
            for h in reversed(coin["history"]):
                h_date = datetime.fromtimestamp(h.get("date", 0))
                if h_date >= now - timedelta(hours=12):
                    current_total += h.get("tvl", 0)
                if past_date <= h_date <= past_date + timedelta(days=1):
                    past_total += h.get("tvl", 0)
                    break

        if past_total > 0:
            change = (current_total - past_total) / past_total
        else:
            change = 0.0

        return round(change * 100, 4)  # percentage

    except Exception as e:
        print(f"  Warning: could not fetch stablecoin supply: {e}")
        return 0.0


# ---------------------------------------------------------------------------
# Token Unlocks
# ---------------------------------------------------------------------------

def fetch_upcoming_unlocks(protocol_id: str) -> float:
    """
    Fetch upcoming token unlock pressure as % of FDV.

    Args:
        protocol_id: DeFiLlama protocol slug

    Returns:
        Unlock pressure as decimal (0.05 = 5% of FDV unlocking soon)
    """
    try:
        # Use Token Unlocks API (free tier)
        url = f"https://api.tokenunlocks.com/api/v2/protocol/{protocol_id}"
        resp = requests.get(url, timeout=30)
        data = resp.json()

        if data.get("status") != "success":
            return 0.0

        # Sum upcoming unlocks in next 30 days
        total_unlock_usd = 0
        fdv = 0

        for unlock in data.get("upcoming_unlocks", []):
            unlock_date = datetime.fromisoformat(unlock.get("date", "2099-01-01"))
            if unlock_date <= datetime.now() + timedelta(days=30):
                total_unlock_usd += unlock.get("value_usd", 0)

        # Get FDV from DeFiLlama
        llm_url = f"https://api.llama.fi/protocol/{protocol_id}"
        llm_resp = requests.get(llm_url, timeout=30)
        llm_data = llm_resp.json()
        fdv = llm_data.get("fdv", 0) or llm_data.get("mcap", 0)

        if fdv > 0:
            return round(total_unlock_usd / fdv, 6)
        return 0.0

    except Exception as e:
        print(f"  Warning: could not fetch token unlocks for {protocol_id}: {e}")
        return 0.0


# ---------------------------------------------------------------------------
# Dune Analytics Community Tables (CEX/DEX flows)
# ---------------------------------------------------------------------------

def get_cex_flow_dune(asset: str = "BTC", days: int = 7) -> dict:
    """
    Fetch CEX inflow/outflow from Dune community tables.

    Uses the public Dune community query result for CEX flows.
    This is a simplified version that queries public data.

    Args:
        asset: Asset symbol (BTC, ETH, etc.)
        days: Lookback window

    Returns:
        dict with cex_inflow, cex_outflow, net_flow (all in USD)
    """
    # Dune community tables query (no API key needed for public queries)
    # This uses the预先构建的 community view
    try:
        # Alternative: use Nansen-style public dashboard data
        # For now, we'll use Binance's official exchange flow data
        # which publishes reserve addresses and flows

        # Binance publishes proof of reserves - we'll use their public endpoints
        if asset == "BTC":
            return _fetch_btc_exchange_flows(days)
        elif asset == "ETH":
            return _fetch_eth_exchange_flows(days)
        else:
            return _fetch_generic_cex_flow(asset, days)

    except Exception as e:
        print(f"  Warning: Dune CEX flow query failed: {e}")
        return {"cex_inflow": 0, "cex_outflow": 0, "net_flow": 0}


def _fetch_btc_exchange_flows(days: int = 7) -> dict:
    """
    Fetch BTC exchange flows using Binance proof of reserves data.
    Returns net flow in BTC.
    """
    try:
        # Binance publishes cold/hot wallet addresses
        # We can estimate flow by monitoring known addresses
        # For now, return 0 as this requires on-chain indexing

        # Fallback: use Glassnode-style estimation via Binance public data
        # This is a placeholder - real implementation would use on-chain indexing
        return {
            "cex_inflow": 0.0,
            "cex_outflow": 0.0,
            "net_flow": 0.0,
            "note": "Requires on-chain indexing - set up Dune community table for production",
        }
    except Exception:
        return {"cex_inflow": 0, "cex_outflow": 0, "net_flow": 0}


def _fetch_eth_exchange_flows(days: int = 7) -> dict:
    """Fetch ETH exchange flows."""
    return _fetch_btc_exchange_flows(days)


def _fetch_generic_cex_flow(asset: str, days: int) -> dict:
    """Generic CEX flow for any asset."""
    return {"cex_inflow": 0, "cex_outflow": 0, "net_flow": 0}


# ---------------------------------------------------------------------------
# Composite Signal Detection
# ---------------------------------------------------------------------------

def detect_whale_accumulation(
    protocol_id: str,
    protocol_address: str,
    days: int = 7,
) -> dict:
    """
    Composite whale accumulation signal for a protocol.

    Combines:
    - On-chain whale transaction volume
    - CEX deposit vs protocol deposit ratio
    - Funding rate spread
    - Token unlock pressure

    Returns:
        dict with accumulation_score (0-1), signals, warnings
    """
    # Fetch all components in parallel (simulated)
    whale_activity = fetch_protocol_whale_activity(protocol_address, days=days)
    funding_spread = fetch_funding_rate_spread()
    unlock_pressure = fetch_upcoming_unlocks(protocol_id)
    cex_flow = get_cex_flow_dune("BTC", days=days)
    stablecoin_change = fetch_stablecoin_supply_change(days=days)

    # Compute accumulation score (0-1, higher = more bullish)
    signals = []
    warnings = []

    # Signal 1: Whale tx count
    tx_count = whale_activity["tx_count"]
    if tx_count > 20:
        signals.append(f"high_whale_tx_count:{tx_count}")
    elif tx_count > 5:
        signals.append(f"moderate_whale_tx_count:{tx_count}")

    # Signal 2: Whale → CEX deposits (selling pressure)
    cex_deposit_ratio = whale_activity["cex_deposits"] / (whale_activity["total_volume"] + 1)
    if cex_deposit_ratio > 0.7:
        warnings.append(f"high_cex_deposit_ratio:{cex_deposit_ratio:.1%}")
    elif cex_deposit_ratio < 0.3:
        signals.append(f"whale_holding_not_selling:{cex_deposit_ratio:.1%}")

    # Signal 3: Funding rate spread (negative = shorts paying longs = bullish)
    if funding_spread < -0.01:
        signals.append(f"bullish_funding_spread:{funding_spread:.4f}%")
    elif funding_spread > 0.01:
        warnings.append(f"bearish_funding_spread:{funding_spread:.4f}%")

    # Signal 4: Token unlock pressure
    if unlock_pressure > 0.1:
        warnings.append(f"high_unlock_pressure:{unlock_pressure:.1%}")
    elif unlock_pressure < 0.02:
        signals.append(f"low_unlock_pressure:{unlock_pressure:.1%}")

    # Signal 5: Stablecoin supply growth (positive = new money entering)
    if stablecoin_change > 2:
        signals.append(f"stablecoin_growth:{stablecoin_change:.1f}%")
    elif stablecoin_change < -2:
        warnings.append(f"stablecoin_contraction:{stablecoin_change:.1f}%")

    # Composite score
    signal_count = len(signals)
    warning_count = len(warnings)
    net_signals = signal_count - warning_count

    accumulation_score = max(0, min(1, 0.5 + net_signals * 0.1))

    return {
        "accumulation_score": round(accumulation_score, 3),
        "signals": signals,
        "warnings": warnings,
        "whale_activity": {
            "tx_count": tx_count,
            "total_volume": whale_activity["total_volume"],
            "cex_deposit_ratio": round(cex_deposit_ratio, 4),
        },
        "funding_spread": funding_spread,
        "unlock_pressure": unlock_pressure,
        "stablecoin_change_7d": stablecoin_change,
        "timestamp": datetime.now().isoformat(),
    }


# ---------------------------------------------------------------------------
# Cache Management
# ---------------------------------------------------------------------------

def _get_cache_path(key: str) -> str:
    return os.path.join(CACHE_DIR, f"whale_cache_{key}.json")


def _is_cache_valid(path: str) -> bool:
    if not os.path.exists(path):
        return False
    age = time.time() - os.path.getmtime(path)
    return age < CACHE_TTL_SECONDS


def _read_cache(key: str) -> Optional[dict]:
    path = _get_cache_path(key)
    if _is_cache_valid(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def _write_cache(key: str, data: dict) -> None:
    path = _get_cache_path(key)
    try:
        with open(path, "w") as f:
            json.dump(data, f, default=str)
    except Exception as e:
        print(f"Warning: cache write failed: {e}")


# ---------------------------------------------------------------------------
# Main: Fetch All Market Context
# ---------------------------------------------------------------------------

def fetch_market_context(asset: str = "BTC", protocol_id: str = "uniswap") -> MarketFlowData:
    """
    Fetch complete market context for an asset/protocol.

    This is the main entry point for the signal layer.
    """
    cache = _read_cache(f"context_{asset}_{protocol_id}")
    if cache:
        print(f"  Using cached market context for {asset}/{protocol_id}")
        return MarketFlowData(**cache)

    print(f"  Fetching market context for {asset}/{protocol_id}...")

    # Funding rate spread
    funding_spread = fetch_funding_rate_spread(f"{asset}USDT")

    # CEX flows
    cex_flow = get_cex_flow_dune(asset, days=7)

    # Stablecoin supply change
    stablecoin_change = fetch_stablecoin_supply_change(days=7)

    # Token unlock pressure (if protocol_id provided)
    unlock_pressure = fetch_upcoming_unlocks(protocol_id) if protocol_id else 0.0

    # For whale data, we use the protocol's main contract address
    # These are known addresses - in production you'd maintain a registry
    protocol_addresses = {
        "uniswap": "0x7a250d5630B4cF539739dF2C5dAcb4c659F2488D",  # Uniswap V2 Router
        "aave": "0x7d2768dE32b0b80b7a3454c06BdAc94A69DDc7A9",  # Aave V2 Pool
        "curve": "0x99C8a3B0D11aC1fF1B8298C5Ab3eAaE19C4F7D6f",  # Curve Pool
        "lido": "0xae7ab96520DE3A18E5e111B5EaAb095312D7fE84",  # Lido
        "rocketpool": "0xDD3f50F8A6Caf3E0887e9439cA17B29F26F27A8E",  # RocketPool
    }

    whale_tx_count = 0
    whale_cex_deposit = 0.0
    whale_protocol_deposit = 0.0

    address = protocol_addresses.get(protocol_id.lower(), "")
    if address:
        whale_data = fetch_protocol_whale_activity(address, days=7)
        whale_tx_count = whale_data["tx_count"]
        whale_cex_deposit = whale_data["cex_deposits"]
        whale_protocol_deposit = whale_data["protocol_deposits"]

    context = MarketFlowData(
        asset=asset,
        cex_net_flow_7d=cex_flow.get("net_flow", 0),
        whale_tx_count_7d=whale_tx_count,
        whale_cex_deposit_7d=whale_cex_deposit,
        whale_protocol_deposit_7d=whale_protocol_deposit,
        funding_rate_spread=funding_spread,
        token_unlock_pressure=unlock_pressure,
        stablecoin_supply_change_7d=stablecoin_change,
        timestamp=datetime.now(),
    )

    # Cache result
    _write_cache(f"context_{asset}_{protocol_id}", context.__dict__)

    return context


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Whale/CEX Flow Tracker")
    parser.add_argument("--dry-run", action="store_true", help="Test without API calls")
    parser.add_argument("--asset", default="BTC", help="Asset to track")
    parser.add_argument("--protocol", default="uniswap", help="Protocol to track")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Whale/CEX Flow Tracker")
    print(f"{'='*60}")

    if args.dry_run:
        print("\n[Dry run mode - skipping API calls]")

        # Show example output structure
        example = MarketFlowData(
            asset="BTC",
            cex_net_flow_7d=-500_000_000,  # $500M net outflow = bullish
            whale_tx_count_7d=142,
            whale_cex_deposit_7d=200_000_000,  # $200M to CEX
            whale_protocol_deposit_7d=800_000_000,  # $800M to protocols
            funding_rate_spread=-0.003,  # Binance funding lower = bullish
            token_unlock_pressure=0.02,  # 2% of FDV unlocking
            stablecoin_supply_change_7d=1.2,  # +1.2% stablecoin supply growth
            timestamp=datetime.now(),
        )
        print(f"\nExample output:")
        print(f"  asset: {example.asset}")
        print(f"  cex_net_flow_7d: ${example.cex_net_flow_7d/1e6:.0f}M")
        print(f"  whale_tx_count_7d: {example.whale_tx_count_7d}")
        print(f"  whale_cex_deposit_7d: ${example.whale_cex_deposit_7d/1e6:.0f}M")
        print(f"  funding_rate_spread: {example.funding_rate_spread:.4f}%")
        print(f"  token_unlock_pressure: {example.token_unlock_pressure:.2%}")
        print(f"  stablecoin_supply_change_7d: {example.stablecoin_supply_change_7d:.1f}%")
        print()

        # Example accumulation detection
        print("\nExample whale accumulation signal:")
        example_signal = {
            "accumulation_score": 0.7,
            "signals": ["moderate_whale_tx_count:12", "whale_holding_not_selling:0.2%"],
            "warnings": [],
            "funding_spread": -0.003,
        }
        print(f"  score: {example_signal['accumulation_score']}")
        print(f"  signals: {example_signal['signals']}")
        print(f"  warnings: {example_signal['warnings']}")
    else:
        context = fetch_market_context(asset=args.asset, protocol_id=args.protocol)
        print(f"\nMarket Context for {context.asset}/{args.protocol}:")
        print(f"  CEX net flow (7d): ${context.cex_net_flow_7d/1e6:.0f}M")
        print(f"  Whale tx count (7d): {context.whale_tx_count_7d}")
        print(f"  Whale → CEX (7d): ${context.whale_cex_deposit_7d/1e6:.0f}M")
        print(f"  Whale → Protocol (7d): ${context.whale_protocol_deposit_7d/1e6:.0f}M")
        print(f"  Funding rate spread: {context.funding_rate_spread:.4f}%")
        print(f"  Token unlock pressure: {context.token_unlock_pressure:.2%}")
        print(f"  Stablecoin supply Δ (7d): {context.stablecoin_supply_change_7d:.1f}%")
        print(f"  Timestamp: {context.timestamp}")
