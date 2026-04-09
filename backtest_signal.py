"""
Backtest Framework for Smart Money Signal Layer.

Backtests the whale/CEX flow signal rules on historical GP data.

Usage:
    python backtest_signal.py                    # backtest with historical data
    python backtest_signal.py --dry-run          # test with mock data
    python backtest_signal.py --gp_id=uniswap   # backtest single GP

Validation:
    Compares signal-based strategy vs BTC benchmark.
    Goal: 30-day portfolio_ir > 0.
"""

import argparse
import pickle
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from prepare import GP_HISTORY_PATH, GPHierarchy, GPDataPoint
from screen import run_screen, generate_signal, TradingSignal


# ---------------------------------------------------------------------------
# Backtest Configuration
# ---------------------------------------------------------------------------

# Whale signal thresholds (from signal rules)
WHALE_CEX_THRESHOLD = 0.5          # ratio: whale to CEX / total whale txs
CEX_FLOW_BULLISH = -500_000_000   # net outflow > $500M = bullish
CEX_FLOW_BEARISH = 500_000_000    # net inflow > $500M = bearish
FUNDING_BULLISH = -0.01           # funding spread < -0.01% = bullish
FUNDING_BEARISH = 0.01            # funding spread > 0.01% = bearish
UNLOCK_BULLISH = 0.02             # unlock pressure < 2% = bullish
UNLOCK_BEARISH = 0.10            # unlock pressure > 10% = bearish

# Backtest period
BACKTEST_DAYS = 30


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class BacktestTrade:
    """A single trade in the backtest."""
    gp_id: str
    entry_date: str
    exit_date: str
    side: str            # LONG or SHORT
    entry_price: float
    exit_price: float
    size: float
    pnl_pct: float
    pnl_usd: float
    signal_reasons: list[str]


@dataclass
class BacktestResult:
    """Results of a backtest run."""
    strategy_returns: list[float]
    benchmark_returns: list[float]
    total_return: float
    sharpe_ratio: float
    portfolio_ir: float
    max_drawdown: float
    win_rate: float
    trade_count: int
    winning_trades: int
    losing_trades: int
    trades: list[BacktestTrade]
    period_days: int


# ---------------------------------------------------------------------------
# Simulated Market Context Generator
# ---------------------------------------------------------------------------

def generate_simulated_market_context(gp_data: GPDataPoint, seed: int = 42) -> dict:
    """
    Generate simulated market context for historical backtesting.

    Since historical whale/CEX data is not available, we simulate it based on:
    - GP momentum (m pillar)
    - TVL volatility (o pillar)
    - BTC correlation (a pillar)

    This creates plausible market contexts that can be used to test
    the signal generation logic, not the data fetching.

    Args:
        gp_data: Historical GP data point
        seed: Random seed for reproducibility

    Returns:
        dict with simulated market context
    """
    rng = np.random.RandomState(seed + hash(gp_data.gp_id) % 10000)
    pillars = gp_data.pillars

    # Simulate whale transaction count (higher if GP has good momentum)
    base_tx_count = 5 + int(pillars.m * 0.3)
    whale_tx_count = max(0, base_tx_count + rng.randint(-5, 15))

    # Simulate whale CEX deposit ratio
    # Lower momentum = higher CEX deposit ratio (whales selling)
    cex_ratio = max(0, min(1, 0.5 - pillars.m / 200 + rng.randn() * 0.2))

    # Simulate whale protocol deposit (accumulation)
    whale_protocol_deposit = rng.rand() * 5_000_000 * (1 + pillars.o / 100)

    # Simulate CEX net flow
    # Use spy beta as proxy: negative spy beta = money flowing out of CEX (bullish)
    if pillars.spy_beta < -0.1:
        cex_net_flow = -rng.uniform(200_000_000, 800_000_000)
    elif pillars.spy_beta > 0.1:
        cex_net_flow = rng.uniform(200_000_000, 800_000_000)
    else:
        cex_net_flow = rng.uniform(-300_000_000, 300_000_000)

    # Simulate funding rate spread
    # Use momentum as proxy
    if pillars.m > 60:
        funding_spread = rng.uniform(-0.03, -0.005)
    elif pillars.m < 40:
        funding_spread = rng.uniform(0.005, 0.03)
    else:
        funding_spread = rng.uniform(-0.01, 0.01)

    # Simulate token unlock pressure (random but consistent per GP)
    token_unlock_pressure = rng.uniform(0, 0.15) * (1 + hash(gp_data.gp_id) % 3) / 3

    # Simulate stablecoin supply change
    stablecoin_change = rng.uniform(-2, 5)

    return {
        "cex_net_flow_7d": cex_net_flow,
        "whale_tx_count_7d": whale_tx_count,
        "whale_cex_deposit_7d": whale_tx_count * 1_000_000 * cex_ratio,
        "whale_protocol_deposit_7d": whale_protocol_deposit,
        "funding_rate_spread": funding_spread,
        "token_unlock_pressure": token_unlock_pressure,
        "stablecoin_supply_change_7d": stablecoin_change,
    }


# ---------------------------------------------------------------------------
# Signal-based Backtesting
# ---------------------------------------------------------------------------

def backtest_signals(
    history: GPHierarchy,
    gp_ids: list[str] | None = None,
    days: int = BACKTEST_DAYS,
    initial_capital: float = 1000.0,
) -> BacktestResult:
    """
    Backtest the whale/CEX flow signal strategy.

    Args:
        history: GPHierarchy with historical GP data
        gp_ids: List of GP IDs to backtest (None = all)
        days: Number of days to backtest
        initial_capital: Starting capital in USD

    Returns:
        BacktestResult with performance metrics
    """
    if gp_ids is None:
        gp_ids = list(history.gps.keys())

    # Get timestamps for backtest period
    if not history.timestamps:
        return _empty_result(days)

    sorted_timestamps = sorted(history.timestamps)
    end_ts = sorted_timestamps[-1]
    start_ts_idx = max(0, len(sorted_timestamps) - days // 30)  # monthly data

    # Collect all signals and trades
    all_signals: list[tuple[str, str, TradingSignal]] = []  # (gp_id, timestamp, signal)

    for gp_id in gp_ids:
        if gp_id not in history.data:
            continue

        data_points = history.data[gp_id]
        for i, dp in enumerate(data_points):
            # Generate market context for this historical point
            seed = int(datetime.fromisoformat(dp.timestamp).timestamp()) if isinstance(dp.timestamp, str) else i
            market_ctx = generate_simulated_market_context(dp, seed=seed)

            # Generate signal
            sig = generate_signal(gp_id, dp, market_ctx)
            all_signals.append((gp_id, dp.timestamp, sig))

    if not all_signals:
        return _empty_result(days)

    # Simulate trades based on signals
    trades: list[BacktestTrade] = []
    current_positions: dict[str, dict] = {}  # gp_id -> {entry_date, entry_price, size, side, reasons}
    capital = initial_capital
    daily_returns = []
    btc_returns = []

    # Use BTC price history as benchmark
    btc_prices = history.btc_price_history
    if len(btc_prices) > days:
        btc_prices = btc_prices[-days:]
    btc_returns = []
    for i in range(1, len(btc_prices)):
        pct = (btc_prices[i] - btc_prices[i-1]) / (btc_prices[i-1] + 1e-10)
        btc_returns.append(pct)

    # For each signal, simulate entry/exit
    # Simplified: if signal == BUY, enter; if SELL/REDUCE, exit
    for gp_id, ts, sig in all_signals:
        if sig.signal == "BUY" and gp_id not in current_positions:
            # Entry
            if gp_id in history.data:
                latest = history.data[gp_id][-1]
                entry_price = latest.tvl_usd / 1e6 if latest.tvl_usd else 100  # mock price
            else:
                entry_price = 100

            size = capital * sig.position_size / entry_price if entry_price > 0 else 0
            if size > 0:
                current_positions[gp_id] = {
                    "entry_date": ts,
                    "entry_price": entry_price,
                    "size": size,
                    "side": "LONG",
                    "reasons": sig.reasons,
                }

        elif sig.signal in ("SELL", "REDUCE") and gp_id in current_positions:
            # Exit
            pos = current_positions.pop(gp_id)
            if gp_id in history.data:
                latest = history.data[gp_id][-1]
                exit_price = latest.tvl_usd / 1e6 if latest.tvl_usd else pos["entry_price"]
            else:
                exit_price = pos["entry_price"] * (1 + np.random.randn() * 0.1)

            pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"] if pos["entry_price"] > 0 else 0
            if pos["side"] == "SHORT":
                pnl_pct = -pnl_pct
            pnl_usd = pos["size"] * pnl_pct

            trades.append(BacktestTrade(
                gp_id=gp_id,
                entry_date=pos["entry_date"],
                exit_date=ts,
                side=pos["side"],
                entry_price=pos["entry_price"],
                exit_price=exit_price,
                size=pos["size"],
                pnl_pct=pnl_pct * 100,
                pnl_usd=pnl_usd,
                signal_reasons=pos["reasons"],
            ))

            capital += pnl_usd

    # Close remaining positions at end
    for gp_id, pos in list(current_positions.items()):
        if gp_id in history.data:
            latest = history.data[gp_id][-1]
            exit_price = latest.tvl_usd / 1e6 if latest.tvl_usd else pos["entry_price"]
        else:
            exit_price = pos["entry_price"]

        pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"] if pos["entry_price"] > 0 else 0
        pnl_usd = pos["size"] * pnl_pct

        trades.append(BacktestTrade(
            gp_id=gp_id,
            entry_date=pos["entry_date"],
            exit_date=datetime.now().isoformat(),
            side=pos["side"],
            entry_price=pos["entry_price"],
            exit_price=exit_price,
            size=pos["size"],
            pnl_pct=pnl_pct * 100,
            pnl_usd=pnl_usd,
            signal_reasons=pos["reasons"],
        ))
        capital += pnl_usd

    # Compute metrics
    if not trades:
        return _empty_result(days)

    pnl_values = [t.pnl_usd for t in trades]
    total_return = (capital - initial_capital) / initial_capital * 100

    winning_trades = [t for t in trades if t.pnl_usd > 0]
    losing_trades = [t for t in trades if t.pnl_usd <= 0]
    win_rate = len(winning_trades) / len(trades) if trades else 0

    # Sharpe ratio (simplified)
    if pnl_values:
        mean_pnl = np.mean(pnl_values)
        std_pnl = np.std(pnl_values)
        sharpe = mean_pnl / (std_pnl + 1e-10) if std_pnl > 0 else 0
    else:
        sharpe = 0

    # Max drawdown (simplified)
    sorted_pnl = np.sort(pnl_values)
    cumulative = np.cumsum(sorted_pnl)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = cumulative - running_max
    max_dd = abs(np.min(drawdowns)) if len(drawdowns) > 0 else 0

    # Portfolio IR (strategy vs BTC)
    strategy_returns = [t.pnl_pct / 100 for t in trades]
    btc_rets = btc_returns[:len(strategy_returns)] if btc_returns else [0] * len(strategy_returns)
    min_len = min(len(strategy_returns), len(btc_rets))
    if min_len > 0:
        strat_arr = np.array(strategy_returns[-min_len:])
        btc_arr = np.array(btc_rets[-min_len:])
        excess = strat_arr - btc_arr
        ir = np.mean(excess) / (np.std(excess) + 1e-10)
    else:
        ir = 0

    return BacktestResult(
        strategy_returns=strategy_returns,
        benchmark_returns=btc_rets,
        total_return=total_return,
        sharpe_ratio=sharpe,
        portfolio_ir=ir,
        max_drawdown=max_dd,
        win_rate=win_rate * 100,
        trade_count=len(trades),
        winning_trades=len(winning_trades),
        losing_trades=len(losing_trades),
        trades=trades,
        period_days=days,
    )


def _empty_result(days: int) -> BacktestResult:
    """Return an empty result when no data is available."""
    return BacktestResult(
        strategy_returns=[],
        benchmark_returns=[],
        total_return=0,
        sharpe_ratio=0,
        portfolio_ir=0,
        max_drawdown=0,
        win_rate=0,
        trade_count=0,
        winning_trades=0,
        losing_trades=0,
        trades=[],
        period_days=days,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Backtest Smart Money Signals")
    parser.add_argument("--dry-run", action="store_true", help="Use mock data")
    parser.add_argument("--gp_id", type=str, default=None, help="Backtest specific GP")
    parser.add_argument("--days", type=int, default=BACKTEST_DAYS, help="Backtest period in days")
    parser.add_argument("--capital", type=float, default=1000.0, help="Initial capital USD")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Smart Money Signal Backtest")
    print(f"{'='*60}\n")

    # Load data
    if args.dry_run or not os.path.exists(GP_HISTORY_PATH):
        from prepare import _build_mock_history
        print("Using mock data for backtest")
        history = _build_mock_history()
    else:
        with open(GP_HISTORY_PATH, "rb") as f:
            history = pickle.load(f)

    print(f"  GPs: {len(history.gps)}")
    print(f"  Timestamps: {len(history.timestamps)}")
    print(f"  Period: {args.days} days")

    # Run backtest
    gp_ids = [args.gp_id] if args.gp_id else None
    result = backtest_signals(history, gp_ids=gp_ids, days=args.days, initial_capital=args.capital)

    # Print results
    print(f"\n{'='*60}")
    print(f"BACKTEST RESULTS")
    print(f"{'='*60}")
    print(f"  Period: {result.period_days} days")
    print(f"  Initial capital: ${args.capital:.2f}")
    print(f"  Total return: {result.total_return:+.2f}%")
    print(f"  Sharpe ratio: {result.sharpe_ratio:.3f}")
    print(f"  Portfolio IR: {result.portfolio_ir:.3f}")
    print(f"  Max drawdown: ${result.max_drawdown:.2f}")
    print(f"  Win rate: {result.win_rate:.1f}%")
    print(f"  Total trades: {result.trade_count}")
    print(f"    Winning: {result.winning_trades}")
    print(f"    Losing: {result.losing_trades}")

    # Validation check
    print(f"\n{'='*60}")
    print(f"VALIDATION")
    print(f"{'='*60}")
    if result.portfolio_ir > 0:
        print(f"  ✓ PASS: portfolio_ir ({result.portfolio_ir:.3f}) > 0")
        print(f"    Strategy BEATING BTC benchmark")
    else:
        print(f"  ✗ FAIL: portfolio_ir ({result.portfolio_ir:.3f}) <= 0")
        print(f"    Strategy NOT beating BTC benchmark")
        print(f"\n  Note: This backtest uses SIMULATED market context,")
        print(f"        not real whale/CEX data.")
        print(f"        Real validation requires paper/live trading.")

    # Show recent trades
    if result.trades:
        print(f"\n  Recent trades:")
        for t in result.trades[-5:]:
            pnl_icon = "✓" if t.pnl_usd > 0 else "✗"
            print(f"    {pnl_icon} {t.gp_id}: {t.side} {t.pnl_pct:+.1f}% (${t.pnl_usd:+.2f})")
            for reason in t.signal_reasons[:2]:
                print(f"      - {reason[:60]}")

    print()


if __name__ == "__main__":
    import os
    main()
