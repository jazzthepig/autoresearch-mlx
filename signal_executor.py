"""
Signal Executor for Smart Money Signal Layer.

Converts trading signals from screen.py into Hyperliquid orders.

Modes:
  manual (default): Prints order suggestions for user to execute manually
  auto: Executes orders automatically via Hyperliquid API (requires wallet)

Usage:
    # Manual mode (default)
    python signal_executor.py --mode=manual

    # Auto mode (requires wallet)
    python signal_executor.py --mode=auto --max_position=100 --private_key=0x...

    # With screen.py output
    python signal_executor.py --signals_file=data/signals.json --mode=manual

Validation:
    30-day goal: portfolio_ir > 0 (beat BTC)
"""

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Callable

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from prepare import (
    GP_HISTORY_PATH,
    GPHierarchy,
    GPDataPoint,
    fetch_market_context,
)
from screen import run_screen, generate_signal, TradingSignal
from data.hyperliquid_client import HyperliquidTrader, create_signature_fn


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Default max position in USD for auto mode
DEFAULT_MAX_POSITION_USD = 100  # $100 per signal (conservative for testing)

# Minimum confidence to auto-execute
MIN_CONFIDENCE_AUTO = 0.60

# Minimum strength to auto-execute
MIN_STRENGTH_AUTO = 0.50


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class ExecutionResult:
    """Result of attempting to execute a signal."""
    gp_id: str
    signal: str
    order_suggestion: dict
    execution_status: str  # "manual_pending" | "executed" | "rejected" | "error"
    execution_details: Optional[dict] = None
    timestamp: str = ""


@dataclass
class PortfolioState:
    """Current portfolio state."""
    total_value_usd: float
    positions: dict  # gp_id -> {size, entry_price, current_price, pnl}
    cash_usd: float
    realized_pnl: float
    unrealized_pnl: float
    timestamp: str


# ---------------------------------------------------------------------------
# Signal Executor
# ---------------------------------------------------------------------------


class SignalExecutor:
    """
    Executes trading signals either manually (print suggestions)
    or automatically via Hyperliquid API.
    """

    def __init__(
        self,
        mode: str = "manual",
        max_position_usd: float = DEFAULT_MAX_POSITION_USD,
        wallet_address: Optional[str] = None,
        signature_fn: Optional[callable] = None,
        dry_run: bool = False,
    ):
        """
        Args:
            mode: "manual" or "auto"
            max_position_usd: Max position size in USD for auto mode
            wallet_address: Hyperliquid wallet address (required for auto mode)
            signature_fn: Function to sign messages (required for auto mode)
            dry_run: If True, don't actually execute orders
        """
        self.mode = mode
        self.max_position_usd = max_position_usd
        self.wallet_address = wallet_address
        self.signature_fn = signature_fn
        self.dry_run = dry_run

        self.trader: Optional[HyperliquidTrader] = None
        if mode == "auto":
            if not wallet_address:
                raise ValueError("wallet_address required for auto mode")
            if not signature_fn:
                raise ValueError("signature_fn required for auto mode")
            self.trader = HyperliquidTrader(
                wallet_address=wallet_address,
                signature_fn=signature_fn,
            )

        self.execution_log: list[ExecutionResult] = []

    def generate_order_suggestion(
        self,
        signal: TradingSignal,
        market_price: float,
    ) -> dict:
        """
        Convert a TradingSignal into an order suggestion.

        Returns:
            dict with keys: action, symbol, side, size, price, notional_value, reasoning
        """
        # Map GP IDs to trading pairs (simplified — assumes BTC quote)
        GP_TO_SYMBOL = {
            "uniswap": "UNI",
            "aave": "AAVE",
            "compound": "COMP",
            "curve": "CRV",
            "lido": "LDO",
            "rocketpool": "RPL",
            "maker": "MKR",
            "synthetix": "SNX",
            "balancer": "BAL",
            "yearn": "YFI",
        }

        symbol = GP_TO_SYMBOL.get(signal.gp_id, signal.gp_id.upper())
        notional = market_price * signal.position_size

        # Adjust size based on max position
        if notional > self.max_position_usd and self.mode == "auto":
            adjusted_size = self.max_position_usd / market_price
        else:
            adjusted_size = signal.position_size

        notional_adjusted = adjusted_size * market_price

        return {
            "gp_id": signal.gp_id,
            "action": signal.signal,  # BUY / SELL / HOLD / REDUCE
            "symbol": symbol,
            "side": "BUY" if signal.signal == "BUY" else "SELL",
            "size": round(adjusted_size, 6),
            "price": round(market_price, 2),
            "notional_usd": round(notional_adjusted, 2),
            "confidence": signal.confidence,
            "strength": signal.strength,
            "reasons": signal.reasons,
            "timestamp": signal.timestamp,
        }

    def execute_order(self, suggestion: dict) -> ExecutionResult:
        """Execute an order based on a suggestion."""
        if self.dry_run:
            return ExecutionResult(
                gp_id=suggestion["gp_id"],
                signal=suggestion["action"],
                order_suggestion=suggestion,
                execution_status="dry_run",
                execution_details={"note": "Dry run — no order placed"},
                timestamp=datetime.now().isoformat(),
            )

        if self.mode == "manual":
            return ExecutionResult(
                gp_id=suggestion["gp_id"],
                signal=suggestion["action"],
                order_suggestion=suggestion,
                execution_status="manual_pending",
                timestamp=datetime.now().isoformat(),
            )

        # Auto mode
        if not self.trader:
            return ExecutionResult(
                gp_id=suggestion["gp_id"],
                signal=suggestion["action"],
                order_suggestion=suggestion,
                execution_status="error",
                execution_details={"error": "No trader configured"},
                timestamp=datetime.now().isoformat(),
            )

        # Check if we should execute
        if suggestion["action"] in ("HOLD", "REDUCE"):
            # For HOLD, we don't place new orders
            return ExecutionResult(
                gp_id=suggestion["gp_id"],
                signal=suggestion["action"],
                order_suggestion=suggestion,
                execution_status="skipped",
                execution_details={"reason": f"Action {suggestion['action']} — no order"},
                timestamp=datetime.now().isoformat(),
            )

        if suggestion["action"] == "SELL":
            # Check existing position
            pos = self.trader.get_position(suggestion["symbol"])
            if not pos or pos.size <= 0:
                return ExecutionResult(
                    gp_id=suggestion["gp_id"],
                    signal=suggestion["action"],
                    order_suggestion=suggestion,
                    execution_status="skipped",
                    execution_details={"reason": "No long position to sell"},
                    timestamp=datetime.now().isoformat(),
                )

        # Place the order
        order_resp = self.trader.place_order(
            symbol=suggestion["symbol"],
            side=suggestion["side"],
            size=suggestion["size"],
            price=suggestion["price"],
        )

        return ExecutionResult(
            gp_id=suggestion["gp_id"],
            signal=suggestion["action"],
            order_suggestion=suggestion,
            execution_status="executed" if order_resp.success else "rejected",
            execution_details={
                "order_id": order_resp.order_id,
                "status": order_resp.status,
                "message": order_resp.message,
            },
            timestamp=datetime.now().isoformat(),
        )

    def process_signals(
        self,
        signals: list[TradingSignal],
        prices: dict[str, float],
    ) -> list[ExecutionResult]:
        """
        Process a list of trading signals and execute them.

        Args:
            signals: List of TradingSignal objects
            prices: Dict mapping symbol -> current price

        Returns:
            List of ExecutionResult objects
        """
        results = []

        for sig in signals:
            if sig.signal not in ("BUY", "SELL"):
                # Skip HOLD/REDUCE for now in auto mode
                continue

            # Check minimum thresholds for auto mode
            if self.mode == "auto":
                if sig.confidence < MIN_CONFIDENCE_AUTO:
                    print(f"  SKIP {sig.gp_id}: confidence {sig.confidence:.2f} < {MIN_CONFIDENCE_AUTO}")
                    continue
                if sig.strength < MIN_STRENGTH_AUTO:
                    print(f"  SKIP {sig.gp_id}: strength {sig.strength:.2f} < {MIN_STRENGTH_AUTO}")
                    continue

            # Get market price
            symbol = sig.gp_id.upper()
            # Try to find the actual trading symbol
            GP_TO_SYMBOL = {
                "uniswap": "UNI", "aave": "AAVE", "compound": "COMP",
                "curve": "CRV", "lido": "LDO", "rocketpool": "RPL",
            }
            trading_symbol = GP_TO_SYMBOL.get(sig.gp_id, symbol)

            price = prices.get(trading_symbol)
            if price is None:
                try:
                    if self.trader:
                        price = self.trader.get_market_price(trading_symbol)
                    else:
                        print(f"  SKIP {sig.gp_id}: no price for {trading_symbol}")
                        continue
                except Exception as e:
                    print(f"  SKIP {sig.gp_id}: could not get price: {e}")
                    continue

            # Generate and execute order
            suggestion = self.generate_order_suggestion(sig, price)
            result = self.execute_order(suggestion)
            results.append(result)

            # Log
            self.execution_log.append(result)

            status_icon = "✓" if result.execution_status == "executed" else "✗"
            print(f"  {status_icon} {sig.gp_id}: {sig.signal} {suggestion['size']} {suggestion['symbol']} @ ${suggestion['price']} -> {result.execution_status}")

        return results

    def print_manual_instructions(self, results: list[ExecutionResult]) -> None:
        """Print instructions for manually executing orders in Hyperliquid UI."""
        pending = [r for r in results if r.execution_status == "manual_pending"]
        if not pending:
            print("\nNo pending orders to execute.")
            return

        print(f"\n{'='*60}")
        print(f"MANUAL EXECUTION INSTRUCTIONS")
        print(f"{'='*60}")
        print(f"\nExecute the following orders on Hyperliquid:\n")

        for i, result in enumerate(pending, 1):
            s = result.order_suggestion
            print(f"  {i}. {s['action']} {s['size']} {s['symbol']} @ ${s['price']}")
            print(f"     Notional: ${s['notional_usd']}")
            print(f"     Reasons:")
            for reason in s.get("reasons", []):
                print(f"       - {reason}")
            print()

        print(f"Total pending orders: {len(pending)}")
        print(f"\nAfter executing, record results in execution_log.json")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------


def load_signals_from_screen() -> list[TradingSignal]:
    """Load and run screen to get current signals."""
    if not os.path.exists(GP_HISTORY_PATH):
        print(f"ERROR: GP_HISTORY not found at {GP_HISTORY_PATH}")
        print("Run 'python prepare.py --dry-run' first to generate mock data.")
        sys.exit(1)

    with open(GP_HISTORY_PATH, "rb") as f:
        history: GPHierarchy = pickle.load(f)

    print("Running screen to generate signals...")
    results = run_screen(history, generate_signals=True)

    signals = []
    for gp_id, sig_data in results.get("signals", {}).items():
        # Reconstruct TradingSignal from dict
        sig = TradingSignal(
            gp_id=gp_id,
            signal=sig_data["signal"],
            strength=sig_data["strength"],
            confidence=sig_data["confidence"],
            position_size=sig_data["position_size"],
            market_context={},
            reasons=sig_data["reasons"],
            timestamp=datetime.now().isoformat(),
        )
        signals.append(sig)

    return signals


def get_current_prices(signals: list[TradingSignal]) -> dict[str, float]:
    """Get current market prices for all signals."""
    GP_TO_SYMBOL = {
        "uniswap": "UNI", "aave": "AAVE", "compound": "COMP",
        "curve": "CRV", "lido": "LDO", "rocketpool": "RPL",
        "maker": "MKR", "synthetix": "SNX", "balancer": "BAL", "yearn": "YFI",
    }

    prices = {}
    for sig in signals:
        symbol = GP_TO_SYMBOL.get(sig.gp_id, sig.gp_id.upper())
        try:
            # Use requests directly for Binance price
            import requests
            url = f"https://api.binance.com/api/v3/ticker/price"
            params = {"symbol": f"{symbol}USDT"}
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code == 200:
                prices[symbol] = float(resp.json()["price"])
                print(f"  {symbol}: ${prices[symbol]:.2f}")
        except Exception as e:
            print(f"  Could not fetch price for {symbol}: {e}")

    return prices


def save_execution_log(log: list[ExecutionResult], path: str = "execution_log.json") -> None:
    """Save execution log to JSON."""
    serializable = []
    for r in log:
        serializable.append({
            "gp_id": r.gp_id,
            "signal": r.signal,
            "order_suggestion": r.order_suggestion,
            "execution_status": r.execution_status,
            "execution_details": r.execution_details,
            "timestamp": r.timestamp,
        })

    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nExecution log saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="Signal Executor for Hyperliquid")
    parser.add_argument("--mode", default="manual", choices=["manual", "auto"],
                        help="Execution mode: manual (print) or auto (execute)")
    parser.add_argument("--max_position", type=float, default=DEFAULT_MAX_POSITION_USD,
                        help=f"Max position size in USD (default: ${DEFAULT_MAX_POSITION_USD})")
    parser.add_argument("--private_key", type=str, default=None,
                        help="Wallet private key (required for auto mode)")
    parser.add_argument("--wallet_address", type=str, default=None,
                        help="Wallet address (required for auto mode)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Test mode — don't execute orders")
    parser.add_argument("--signals_file", type=str, default=None,
                        help="Load signals from a JSON file instead of running screen")
    parser.add_argument("--frequency", type=str, default="6h",
                        help="How often to run (for scheduling)")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"Signal Executor — Smart Money Layer")
    print(f"Mode: {args.mode.upper()} {'[DRY RUN]' if args.dry_run else ''}")
    print(f"{'='*60}\n")

    # Load signals
    if args.signals_file:
        with open(args.signals_file, "r") as f:
            signals_data = json.load(f)
            signals = [TradingSignal(**s) for s in signals_data]
            print(f"Loaded {len(signals)} signals from {args.signals_file}")
    else:
        signals = load_signals_from_screen()
        print(f"Generated {len(signals)} signals from screen")

    if not signals:
        print("No signals to execute.")
        sys.exit(0)

    # Get current prices
    print("\nFetching current market prices...")
    prices = get_current_prices(signals)
    if not prices:
        print("WARNING: Could not fetch any prices. Using mock prices.")
        # Fallback mock prices
        prices = {"UNI": 12.0, "AAVE": 85.0, "COMP": 45.0, "CRV": 0.55,
                  "LDO": 1.85, "MKR": 1800.0, "SNX": 2.5}

    # Initialize executor
    signature_fn = None
    if args.mode == "auto":
        if args.private_key:
            signature_fn = create_signature_fn(args.private_key)
        else:
            print("ERROR: --private_key required for auto mode")
            sys.exit(1)

    executor = SignalExecutor(
        mode=args.mode,
        max_position_usd=args.max_position,
        wallet_address=args.wallet_address,
        signature_fn=signature_fn,
        dry_run=args.dry_run,
    )

    # Process signals
    print(f"\nProcessing {len(signals)} signals...")
    results = executor.process_signals(signals, prices)

    # Print results summary
    print(f"\n{'='*60}")
    print(f"EXECUTION SUMMARY")
    print(f"{'='*60}")
    executed = [r for r in results if r.execution_status == "executed"]
    pending = [r for r in results if r.execution_status == "manual_pending"]
    rejected = [r for r in results if r.execution_status == "rejected"]
    skipped = [r for r in results if r.execution_status == "skipped"]

    print(f"  Executed: {len(executed)}")
    print(f"  Pending (manual): {len(pending)}")
    print(f"  Rejected: {len(rejected)}")
    print(f"  Skipped: {len(skipped)}")

    # Manual mode: print instructions
    if args.mode == "manual":
        executor.print_manual_instructions(results)

    # Save log
    save_execution_log(executor.execution_log)

    # Print validation reminder
    print(f"\n{'='*60}")
    print(f"VALIDATION")
    print(f"{'='*60}")
    print(f"  Goal: portfolio_ir > 0 (beat BTC)")
    print(f"  Timeframe: 30 days")
    print(f"  Tracking: execution_log.json")
    print(f"  Next run: python signal_executor.py --mode={args.mode}")
    print()


if __name__ == "__main__":
    main()
