"""
prepare_funds.py — AutoResearch-MLX-GP
=======================================
数据收集模块：扩展真实基金/协议数据

数据源状态（2026-04-02）：
✅ DeFiLlama TVL     - 完全可用，历史 TVL 数据
✅ Etherscan API     - 已集成（需 API key，免费 tier 可申请）
⚠️ Dune Analytics    - 免费 tier 无法执行查询（需 Pro $420/月）
❌ Framework Mirror  - Cloudflare 拦截
⚠️ DeFiLlama Fees   - feesByDate 端点返回空

主要功能：
1. DeFiLlama TVL → 计算 7 维度（TVL 稳定性、TVL 变化趋势）
2. Etherscan API → 真实链上活动数据（tx count, unique interactors）
3. Dune → 等待 Dune Pro 升级后启用自定义查询

环境变量:
    ETHERSCAN_API_KEY - Etherscan API key（免费申请：https://etherscan.io/apis）
    DUNE_API_KEY     - Dune API key（需要 Pro plan）

用法:
    cp .env.example .env  # 编辑并填入 API keys
    python3 prepare_funds.py           # 运行 TVL 数据收集
    python3 prepare_funds.py --refresh  # 强制刷新缓存
"""

import os
import json
import time
import math
import requests
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
import pickle
from pathlib import Path

# Load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# =============================================================================
# Config
# =============================================================================

DUNE_API_KEY = os.environ.get("DUNE_API_KEY", "")
DEFLLAMA_BASE_URL = "https://api.llama.fi"

CACHE_DIR = Path(__file__).parent / "data"
CACHE_DIR.mkdir(exist_ok=True)

FUND_HISTORY_PATH = CACHE_DIR / "FUND_HISTORY.pkl"

# =============================================================================
# Data Classes (compatible with prepare.py's GPDataPoint)
# =============================================================================

@dataclass
class FundDimensionScores:
    """7-dimension scores for a fund at one point in time."""
    cycle_position: float        # 0-100 (early→late cycle)
    deviation: float             # sigma from historical baseline
    strategy_independence: float # 0-1 (alpha ratio)
    onchain_health: float       # 0-100 (on-chain activity score)
    liquidity: float            # 0-100 (AUM-based)
    capacity: float             # 0-100 (headroom to category max)
    compliance: float           # 0-100 (transparency score)


@dataclass
class FundDataPoint:
    """One fund's data at one timestamp."""
    fund_id: str
    timestamp: str
    dimensions: FundDimensionScores
    tvl_usd: float
    returns: list[float]
    btc_returns: list[float]
    eth_returns: list[float]


@dataclass
class FundHistory:
    """Full historical dataset for real funds."""
    funds: dict[str, dict]
    data: dict[str, list[FundDataPoint]]
    btc_price_history: list[float]
    eth_price_history: list[float]
    timestamps: list[str]


# =============================================================================
# DeFiLlama TVL Data (✅ Working)
# =============================================================================

def fetch_defillama_protocols(category: Optional[str] = None) -> list[dict]:
    """Fetch all DeFi protocols from DeFiLlama."""
    url = f"{DEFLLAMA_BASE_URL}/protocols"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    protocols = [p for p in data if p.get("tvl", 0) > 0]
    if category:
        protocols = [p for p in protocols if p.get("category", "").lower() == category.lower()]
    return protocols


def fetch_protocol_tvl_history(slug: str, days: int = 730) -> list[dict]:
    """
    Fetch TVL history for a protocol.
    Returns: [{"date": unix_ts, "totalLiquidityUSD": value}, ...]
    """
    url = f"{DEFLLAMA_BASE_URL}/protocol/{slug}"
    resp = requests.get(url, timeout=30)
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    data = resp.json()
    tvl_array = data.get("tvl", [])
    if not tvl_array:
        return []

    # Filter to last N days
    cutoff_ts = int((time.time() - days * 86400))
    recent = [entry for entry in tvl_array if entry.get("date", 0) >= cutoff_ts]
    return recent[-days:] if len(recent) > days else recent


def compute_tvl_deviation(tvl_series: list[dict]) -> float:
    """
    Compute deviation from TVL series.
    deviation = standard deviation of daily percentage changes (relative volatility).
    Higher std of % changes = more volatile TVL = potentially more active protocol.

    Uses % changes (not absolute), normalized by average TVL level.
    This is more robust than CV which fails when mean_change ≈ 0 or negative.
    Scale: 0-3 range (daily % std × 100, capped at 3)
    """
    if len(tvl_series) < 2:
        return 0.0

    values = [entry["totalLiquidityUSD"] for entry in tvl_series]

    # Daily percentage changes (relative, not absolute)
    pct_changes = [(values[i] - values[i-1]) / values[i-1]
                   for i in range(1, len(values)) if values[i-1] > 0]
    if not pct_changes:
        return 0.0

    mean_pct = sum(pct_changes) / len(pct_changes)
    variance = sum((p - mean_pct) ** 2 for p in pct_changes) / len(pct_changes)
    std_pct = math.sqrt(variance)

    # Scale: daily % std × 100 → roughly 0-3 range for crypto
    # e.g., 2% daily std → 2.0 deviation
    deviation = std_pct * 100
    return min(deviation, 3.0)


def compute_tvl_cycle_position(tvl_series: list[dict]) -> float:
    """
    Compute cycle position (0-100) from TVL trend.
    - If TVL trending up strongly → early cycle (momentum building) → low value
    - If TVL trending down → late cycle → high value
    - TVL stable → mid cycle → 50
    """
    if len(tvl_series) < 7:
        return 50.0

    values = [entry["totalLiquidityUSD"] for entry in tvl_series]

    # Compare last 30d avg vs prior 30d avg
    mid = len(values) // 2
    recent_avg = sum(values[-mid:]) / mid if mid > 0 else values[-1]
    older_avg = sum(values[:mid]) / mid if mid > 0 else values[0]

    if older_avg == 0:
        return 50.0

    change_pct = (recent_avg - older_avg) / older_avg
    # Map: strongly declining → 80-100, stable → 40-60, strongly rising → 0-20
    # clip change_pct to [-0.5, 0.5] range
    clipped = max(-0.5, min(0.5, change_pct))
    position = 50 - clipped * 100  # rising → low, declining → high
    return max(0, min(100, position))


def compute_tvl_liquidity_score(tvl_usd: float) -> float:
    """Compute liquidity score from TVL (log scale)."""
    if tvl_usd <= 0:
        return 0.0
    # $5M → 50, $1B → 100
    log_tvl = math.log10(tvl_usd)
    score = (log_tvl - 6.7) / 3.3 * 100  # 10^6.7 ≈ $5M, 10^10 ≈ $10B
    return max(0, min(100, score))


# =============================================================================
# Dune Analytics (⚠️ Needs Pro plan)
# =============================================================================

def fetch_dune_fund_activity(address: str, days: int = 30) -> dict:
    """
    Fetch Ethereum activity for an address via Dune (⚠️ requires Pro plan).

    Dune free tier CANNOT execute queries via API.
    With Pro plan, you can:
    1. Create a query in Dune UI: SELECT * FROM ethereum.transactions
       WHERE to = LOWER('0x...') AND block_time > NOW() - INTERVAL '30 days'
    2. Get the query ID from the URL
    3. Execute via: POST /api/v1/query/{query_id}/execute

    This function will attempt to call Dune API if query_id is configured.
    """
    # Placeholder - requires Pro plan Dune
    return {
        "error": "Dune free tier cannot execute queries. Need Pro plan.",
        "address": address,
        "tx_count": 0,
        "onchain_health": None,
    }


def compute_dune_activity_score(activity: dict) -> float:
    """Compute On-Chain Health score from Dune activity data."""
    if "error" in activity or activity.get("tx_count", 0) == 0:
        return 50.0  # Unknown = neutral

    tx_count = activity.get("tx_count", 0)
    unique_senders = activity.get("unique_senders", 0)

    tx_score = min(tx_count / 500 * 100, 80)
    diversity_score = min(unique_senders / 50 * 20, 20)
    return min(tx_score + diversity_score, 100)


# =============================================================================
# Etherscan API (Free tier available)
# =============================================================================

ETHERSCAN_BASE_URL = "https://api.etherscan.io/api"
ETHERSCAN_API_KEY = os.environ.get("ETHERSCAN_API_KEY", "")


def fetch_etherscan_txlist(address: str, startblock: int = 0, endblock: int = 99999999,
                            page: int = 1, offset: int = 100) -> dict:
    """
    Fetch transaction list for an address via Etherscan API.

    Free tier: 5 req/sec, 3M req/month
    Requires ETHERSCAN_API_KEY env var.

    Returns: {"status", "message", "result": [...]}
    """
    if not ETHERSCAN_API_KEY:
        return {"error": "No ETHERSCAN_API_KEY set", "txlist": []}

    params = {
        "module": "account",
        "action": "txlist",
        "address": address,
        "startblock": startblock,
        "endblock": endblock,
        "page": page,
        "offset": offset,
        "sort": "desc",
        "apikey": ETHERSCAN_API_KEY,
    }
    try:
        resp = requests.get(ETHERSCAN_BASE_URL, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e), "txlist": []}


def compute_etherscan_activity_score(address: str, days: int = 30) -> float:
    """
    Compute On-Chain Health score from Etherscan transaction data.

    Uses tx count + unique interacting addresses as proxies for protocol activity.
    Scale: 0-100
    """
    if not ETHERSCAN_API_KEY:
        return 50.0  # Unknown = neutral

    # Calculate block range (avg block time ~12s)
    blocks_per_day = 86400 // 12
    end_block = 99999999
    start_block = end_block - (blocks_per_day * days)

    data = fetch_etherscan_txlist(address, startblock=start_block, endblock=end_block, offset=100)

    if "error" in data:
        return 50.0

    txs = data.get("result", [])
    if not txs or data.get("status") != "1":
        return 30.0  # Low activity

    # Count unique "from" addresses (interactors)
    unique_from = set(tx.get("from", "").lower() for tx in txs if tx.get("from"))

    tx_count = len(txs)
    unique_interactors = len(unique_from)

    # Score: tx volume (40%) + diversity of interactors (60%)
    tx_score = min(tx_count / 200 * 100, 60)  # 200 txs/day = max
    diversity_score = min(unique_interactors / 30 * 40, 40)  # 30 unique = max

    return min(tx_score + diversity_score, 100)


# =============================================================================
# Crypto Fund Registry
# =============================================================================

CRYPTO_FUNDS = {
    # Crypto VC/Hedge Funds - no public NAV, use DeFiLlama TVL proxy where applicable
    "pantera": {
        "name": "Pantera Capital",
        "category": "crypto_vc",
        "strategy_type": "Early-stage VC, Liquid Crypto",
        "aum_est": 4.5e9,
        "note": "LP-private. Dune Pro needed for on-chain tracking.",
    },
    "paradigm": {
        "name": "Paradigm",
        "category": "crypto_vc",
        "strategy_type": "Early-stage VC, Quant",
        "aum_est": 3.0e9,
        "note": "LP-private. Dune Pro needed for on-chain tracking.",
    },
    "multicoin": {
        "name": "Multicoin Capital",
        "category": "crypto_hf",
        "strategy_type": "Thesis-driven, Liquid",
        "aum_est": 2.0e9,
        "note": "LP-private. Dune Pro needed for on-chain tracking.",
    },
    "a16z_crypto": {
        "name": "a16z Crypto",
        "category": "crypto_vc",
        "strategy_type": "Early-stage VC",
        "aum_est": 4.0e9,
        "note": "LP-private via Juniper Square.",
    },
    "framework": {
        "name": "Framework Ventures",
        "category": "crypto_vc",
        "strategy_type": "Early-stage VC, DeFi",
        "aum_est": 1.0e9,
        "note": "Publishes quarterly on Mirror (cloudflare blocked).",
    },
}


# =============================================================================
# DeFi Protocols to Track
# =============================================================================

DEFI_PROTOCOLS = {
    # Slugs match DeFiLlama's actual protocol slugs
    # Etherscan addresses from official protocol docs
    "uniswap-v3": {
        "name": "Uniswap V3",
        "category": "dexes",
        "tvl_est": 10e9,
        "chains": ["ethereum"],
        "etherscan_addr": "0xC36442b4a4522E871399CD717aBDD847Ab11FE88",  # Uniswap V3: NFT Position Manager
    },
    "aave-v3": {
        "name": "Aave V3",
        "category": "lending",
        "tvl_est": 7e9,
        "chains": ["ethereum"],
        "etherscan_addr": "0x87870Bca3F3fD6335C3F4ce8392D69350B4fA4E2",  # Aave V3 Pool
    },
    "curve-dex": {
        "name": "Curve DEX",
        "category": "stableswap",
        "tvl_est": 3e9,
        "chains": ["ethereum"],
        "etherscan_addr": "0x99a58482BD75cbabef2a053E5979D3F41d9dE76a",  # Curve DAO
    },
    "compound-finance": {
        "name": "Compound",
        "category": "lending",
        "tvl_est": 2e9,
        "chains": ["ethereum"],
        "etherscan_addr": "0x3d9819210A31b4961b30EF54bE2aeD4B5B4B4455",  # Compound Comptroller
    },
    "lido": {
        "name": "Lido",
        "category": "liquid_staking",
        "tvl_est": 15e9,
        "chains": ["ethereum"],
        "etherscan_addr": "0xae7ab96520DE3A18E5e111B5EaAb095312D7fE84",  # Lido DAO
    },
}


# =============================================================================
# Traditional Hedge Funds
# Note: No on-chain data available for traditional funds.
# We record their metadata for qualitative assessment.
# =============================================================================

TRAD_FUNDS = {
    "bridgewater": {"name": "Bridgewater", "aum": 124e9, "strategy": "Pure Alpha, All Weather"},
    "aqr": {"name": "AQR Capital", "aum": 99e9, "strategy": "Systematic, Risk Parity"},
    "two_sigma": {"name": "Two Sigma", "aum": 60e9, "strategy": "Quantitative, ML"},
    "millennium": {"name": "Millennium Management", "aum": 58e9, "strategy": "Multi-strategy"},
    "citadel": {"name": "Citadel", "aum": 50e9, "strategy": "Market Making, Quant"},
    "de_shaw": {"name": "D.E. Shaw", "aum": 45e9, "strategy": "Computational Finance"},
    "balyon": {"name": "Balyon Asset", "aum": 40e9, "strategy": "Systematic Macro"},
    "soros": {"name": "Soros Fund", "aum": 28e9, "strategy": "Global Macro"},
    "point72": {"name": "Point72", "aum": 26e9, "strategy": "Long/Short Equity"},
    "schonfeld": {"name": "Schonfeld", "aum": 22e9, "strategy": "Multi-Strategy"},
}


# =============================================================================
# Main Data Collection
# =============================================================================

def collect_all(force_refresh: bool = False) -> FundHistory:
    """
    Collect all fund/protocol data.
    Primary source: DeFiLlama TVL data.
    """
    if not force_refresh and FUND_HISTORY_PATH.exists():
        print(f"Loading cached data from {FUND_HISTORY_PATH}")
        with open(FUND_HISTORY_PATH, "rb") as f:
            return pickle.load(f)

    results = {
        "defillama_tvl": {},
        "timestamp": datetime.now().isoformat(),
    }

    # DeFiLlama TVL for DeFi protocols
    print("\n=== DeFiLlama TVL → 7 Dimensions ===")
    for slug, proto_info in DEFI_PROTOCOLS.items():
        print(f"\nFetching {slug}...")
        tvl_history = fetch_protocol_tvl_history(slug, days=180)

        if not tvl_history:
            print(f"  → No TVL data for {slug}")
            continue

        # Current TVL
        current_tvl = tvl_history[-1]["totalLiquidityUSD"] if tvl_history else 0

        # Compute dimensions from TVL
        deviation = compute_tvl_deviation(tvl_history)
        cycle_pos = compute_tvl_cycle_position(tvl_history)
        liquidity_score = compute_tvl_liquidity_score(current_tvl)

        # TVL stability as on-chain health proxy
        tvl_onchain = min(current_tvl / 1e9 * 10, 100) if current_tvl > 0 else 30

        # Etherscan on-chain activity (if API key available)
        etherscan_addr = proto_info.get("etherscan_addr", "")
        if etherscan_addr and ETHERSCAN_API_KEY:
            etherscan_score = compute_etherscan_activity_score(etherscan_addr, days=30)
            # Blend: 60% Etherscan (real activity) + 40% TVL proxy
            onchain_health = 0.6 * etherscan_score + 0.4 * tvl_onchain
            print(f"  → Etherscan on-chain score: {etherscan_score:.1f}")
        else:
            onchain_health = tvl_onchain
            if not ETHERSCAN_API_KEY:
                print(f"  → No ETHERSCAN_API_KEY (using TVL proxy for on-chain)")

        results["defillama_tvl"][slug] = {
            "tvl_history": tvl_history,
            "current_tvl": current_tvl,
            "deviation": deviation,
            "cycle_position": cycle_pos,
            "onchain_health": onchain_health,
            "liquidity_score": liquidity_score,
            "category": proto_info["category"],
            "chains": proto_info.get("chains", []),
            "etherscan_addr": etherscan_addr,
        }
        print(f"  → TVL=${current_tvl/1e9:.2f}B, deviation={deviation:.3f}, "
              f"cycle={cycle_pos:.1f}, onchain={onchain_health:.1f}")

        time.sleep(0.3)  # Rate limit

    # Dune On-Chain Activity (⚠️ requires Pro plan for API execution)
    print("\n=== Dune On-Chain Activity ⚠️ ===")
    if ETHERSCAN_API_KEY:
        print("Etherscan API: ✅ Active (real transaction data)")
    else:
        print("Etherscan API: ⚠️ No API key (set ETHERSCAN_API_KEY in .env)")
        print("Dune Analytics: ⚠️ Free tier cannot execute queries via API")
        print("  → Upgrade to Dune Pro ($420/mo) for custom queries")
        print("  → Or use community query IDs (no API key needed)")

    # Build FundHistory
    history = _build_fund_history(results)

    with open(FUND_HISTORY_PATH, "wb") as f:
        pickle.dump(history, f)
    print(f"\n✅ Saved to {FUND_HISTORY_PATH}")
    print(f"   Protocols tracked: {len([k for k in history.funds if k.startswith('defi_')])}")
    print(f"   Crypto funds tracked: {len([k for k in history.funds if k.startswith('crypto_')])}")

    return history


def _build_fund_history(results: dict) -> FundHistory:
    """Build FundHistory object from collected results."""
    funds = {}
    data = {}
    timestamp = results["timestamp"]

    # Add DeFi protocols
    for slug, tvl_data in results["defillama_tvl"].items():
        fund_id = f"defi_{slug}"
        proto_info = DEFI_PROTOCOLS.get(slug, {})

        dims = FundDimensionScores(
            cycle_position=tvl_data["cycle_position"],
            deviation=tvl_data["deviation"],
            strategy_independence=0.3,  # DeFi protocols correlated with ETH
            onchain_health=tvl_data["onchain_health"],
            liquidity=tvl_data["liquidity_score"],
            capacity=50.0,  # Unknown
            compliance=65.0,  # Most DeFi protocols have some audit
        )

        dp = FundDataPoint(
            fund_id=fund_id,
            timestamp=timestamp,
            dimensions=dims,
            tvl_usd=tvl_data["current_tvl"],
            returns=[],
            btc_returns=[],
            eth_returns=[],
        )

        funds[fund_id] = {
            "name": proto_info.get("name", slug),
            "category": proto_info.get("category", "unknown"),
            "chains": proto_info.get("chains", []),
            "strategy_type": "DeFi Protocol",
            "source": "DeFiLlama TVL",
        }
        data[fund_id] = [dp]

    # Add crypto funds (no TVL data - qualitative only)
    for fund_id, fund_info in CRYPTO_FUNDS.items():
        full_id = f"crypto_{fund_id}"
        dims = FundDimensionScores(
            cycle_position=50.0,  # Unknown
            deviation=0.0,         # Unknown
            strategy_independence=0.5,  # Estimated
            onchain_health=50.0,   # Unknown (needs Dune Pro)
            liquidity=50.0,         # AUM proxy
            capacity=50.0,          # Unknown
            compliance=50.0,        # Mixed transparency
        )

        dp = FundDataPoint(
            fund_id=full_id,
            timestamp=timestamp,
            dimensions=dims,
            tvl_usd=fund_info["aum_est"],
            returns=[],
            btc_returns=[],
            eth_returns=[],
        )

        funds[full_id] = {
            "name": fund_info["name"],
            "category": fund_info["category"],
            "chains": [],
            "strategy_type": fund_info["strategy_type"],
            "aum_est": fund_info["aum_est"],
            "source": "Manual (no public NAV)",
        }
        data[full_id] = [dp]

    # Add traditional funds (qualitative)
    for fund_id, fund_info in TRAD_FUNDS.items():
        full_id = f"trad_{fund_id}"
        dims = FundDimensionScores(
            cycle_position=50.0,
            deviation=0.0,
            strategy_independence=0.5,
            onchain_health=0.0,  # No on-chain data
            liquidity=100.0,      # Large AUM = high liquidity
            capacity=50.0,
            compliance=80.0,  # Traditional funds highly regulated
        )

        dp = FundDataPoint(
            fund_id=full_id,
            timestamp=timestamp,
            dimensions=dims,
            tvl_usd=fund_info["aum"],
            returns=[],
            btc_returns=[],
            eth_returns=[],
        )

        funds[full_id] = {
            "name": fund_info["name"],
            "category": "traditional_hf",
            "chains": [],
            "strategy_type": fund_info["strategy"],
            "aum_est": fund_info["aum"],
            "source": "Public AUM estimates",
        }
        data[full_id] = [dp]

    return FundHistory(
        funds=funds,
        data=data,
        btc_price_history=[],
        eth_price_history=[],
        timestamps=[timestamp],
    )


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Collect fund/protocol data")
    parser.add_argument("--refresh", action="store_true", help="Force refresh cache")
    args = parser.parse_args()

    history = collect_all(force_refresh=args.refresh)
    print(f"\nCollected: {len(history.funds)} funds/protocols")
