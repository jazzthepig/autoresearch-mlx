"""
Hyperliquid Python Client for Smart Money Signal Layer.

Provides a simple interface for:
- Fetching market data (price, orderbook, funding rate)
- Placing orders (requires EOA wallet signature)
- Querying positions

Usage:
    from data.hyperliquid_client import HyperliquidTrader

    trader = HyperliquidTrader(
        wallet_address="0x...",
        signature_fn=lambda msg: web3.eth.account.sign_message(msg, private_key)
    )

    price = trader.get_market_price("BTC")
    order = trader.place_order("BTC", "BUY", size=0.01, price=95000)

API Reference:
    https://hyperliquid.gitbook.io/hyperliquid-docs/API
"""

import json
import time
from dataclasses import dataclass
from typing import Callable, Optional

import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

INFO_API = "https://api.hyperliquid.xyz/info"
EXCHANGE_API = "https://api.hyperliquid.xyz/exchange"

# Hyperliquid asset IDs (partial mapping)
ASSET_IDS = {
    "BTC": 1,
    "ETH": 2,
    "SOL": 3,
    "DOGE": 4,
    "XRP": 5,
    "ARB": 6,
    "OP": 7,
    "UNI": 8,
    "LINK": 9,
    "AVAX": 10,
    "MATIC": 11,
    "ADA": 12,
    "DOT": 13,
    "XLM": 14,
    "ATOM": 15,
    "FTM": 16,
    "ALGO": 17,
    "NEAR": 18,
    "APT": 19,
    "AR": 20,
    "CRO": 21,
    "SAND": 22,
    "MANA": 23,
    "AXS": 24,
    "AAVE": 25,
    "SNX": 26,
    "CRV": 27,
    "LDO": 28,
    "MKR": 29,
    "UNI": 8,  # Note: duplicate, keep for reference
}

# Reverse mapping
ID_TO_ASSET = {v: k for k, v in ASSET_IDS.items()}


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class OrderRequest:
    """A request to place an order on Hyperliquid."""
    asset: str          # Asset symbol (e.g., "BTC")
    side: str           # "BUY" or "SELL"
    price: float         # Limit price (None for market order)
    size: float          # Order size in units of asset
    order_type: str = "limit"  # "limit" or "market"


@dataclass
class OrderResponse:
    """Response from placing an order."""
    success: bool
    order_id: Optional[str] = None
    status: Optional[str] = None
    message: Optional[str] = None
    response: Optional[dict] = None


@dataclass
class Position:
    """A position in an asset."""
    asset: str
    size: float           # positive = long, negative = short
    entry_price: float
    unrealized_pnl: float
    realized_pnl: float
    margin_used: float
    leverage: int


# ---------------------------------------------------------------------------
# Hyperliquid Trader
# ---------------------------------------------------------------------------


class HyperliquidTrader:
    """
    Python client for Hyperliquid exchange.

    Args:
        wallet_address: EOA wallet address (0x...)
        signature_fn: Function that takes a message string and returns a signature.
                      For web3.py: lambda msg: web3.eth.account.sign_message(msg, private_key)
        testnet: If True, use testnet API URLs (not implemented yet)
    """

    def __init__(
        self,
        wallet_address: str,
        signature_fn: Optional[Callable[[str], str]] = None,
        testnet: bool = False,
    ):
        self.wallet_address = wallet_address.lower()
        self.signature_fn = signature_fn
        self.testnet = testnet

        # Track nonce for ordering
        self._nonce = None

    # -------------------------------------------------------------------------
    # Info API (no auth required)
    # -------------------------------------------------------------------------

    def _info_request(self, payload: dict) -> dict:
        """Make a request to the Info API."""
        headers = {"Content-Type": "application/json"}
        resp = requests.post(
            INFO_API,
            headers=headers,
            data=json.dumps(payload),
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()

    def get_market_price(self, symbol: str) -> float:
        """
        Get the current mid price for an asset.

        Args:
            symbol: Asset symbol (e.g., "BTC", "ETH")

        Returns:
            Current mid price in USD
        """
        payload = {
            "type": "meta",
        }
        meta = self._info_request(payload)

        # Get all asset info
        assets = meta.get("universe", [])
        asset_id = None
        for a in assets:
            if a.get("name", "").upper() == symbol.upper():
                asset_id = a.get("szDecimals")
                break

        if asset_id is None:
            # Fallback: try by ID
            asset_id = ASSET_IDS.get(symbol.upper(), 1)

        # Get orderbook
        ob_payload = {
            "type": "orderbook",
            "coin": symbol.upper(),
        }
        try:
            ob = self._info_request(ob_payload)
            asks = ob.get("asks", [])
            bids = ob.get("bids", [])
            if asks and bids:
                best_ask = float(asks[0][0])
                best_bid = float(bids[0][0])
                return (best_ask + best_bid) / 2
        except Exception:
            pass

        # Fallback: use ticker price
        ticker_payload = {
            "type": "ticker",
            "coin": symbol.upper(),
        }
        try:
            ticker = self._info_request(ticker_payload)
            last_price = ticker.get("lastPrice")
            if last_price:
                return float(last_price)
        except Exception:
            pass

        raise ValueError(f"Could not get price for {symbol}")

    def get_all_positions(self) -> list[Position]:
        """
        Get all open positions for the connected wallet.

        Returns:
            List of Position objects
        """
        payload = {
            "type": "positions",
            "user": self.wallet_address,
        }

        try:
            data = self._info_request(payload)
            positions = []

            for pos in data:
                asset = pos.get("coin", "UNKNOWN")
                size = float(pos.get("size", 0))
                entry_price = float(pos.get("entryPrice", 0))
                unrealized_pnl = float(pos.get("unrealizedPnl", 0))
                realized_pnl = float(pos.get("realizedPnl", 0))
                margin_used = float(pos.get("marginUsed", 0))
                leverage = int(pos.get("leverage", 1))

                positions.append(Position(
                    asset=asset,
                    size=size,
                    entry_price=entry_price,
                    unrealized_pnl=unrealized_pnl,
                    realized_pnl=realized_pnl,
                    margin_used=margin_used,
                    leverage=leverage,
                ))

            return [p for p in positions if p.size != 0]
        except Exception as e:
            print(f"Warning: could not fetch positions: {e}")
            return []

    def get_position(self, symbol: str) -> Optional[Position]:
        """Get position for a specific asset."""
        positions = self.get_all_positions()
        for pos in positions:
            if pos.asset.upper() == symbol.upper():
                return pos
        return None

    def get_funding_rate(self, symbol: str) -> float:
        """Get current funding rate for an asset."""
        payload = {
            "type": "ticker",
            "coin": symbol.upper(),
        }
        data = self._info_request(payload)
        return float(data.get("funding", 0))

    # -------------------------------------------------------------------------
    # Exchange API (requires signature)
    # -------------------------------------------------------------------------

    def _get_nonce(self) -> int:
        """Get a nonce for exchange requests."""
        payload = {"type": "nonce"}
        data = self._info_request(payload)
        return int(data["nonce"])

    def _sign_payload(self, payload: dict) -> dict:
        """
        Sign an exchange payload with the wallet.

        The Hyperliquid exchange API requires:
        1. A hash of the payload
        2. Signature from the EOA wallet using eth_personalSign

        Returns the payload with signature info attached.
        """
        if self.signature_fn is None:
            raise ValueError(
                "signature_fn is required for placing orders. "
                "Provide a function that signs messages with your wallet private key."
            )

        # Get nonce
        nonce = self._get_nonce()

        # Construct the message to sign (per Hyperliquid spec)
        # The message is the payload hash + nonce
        payload_json = json.dumps(payload, separators=(",", ":"))
        msg_hash = hash_payload(payload_json, nonce)

        # Sign the hash (EIP-191 format)
        signature = self.signature_fn(msg_hash)

        return {
            **payload,
            "signature": signature,
            "nonce": nonce,
        }

    def place_order(
        self,
        symbol: str,
        side: str,
        size: float,
        price: Optional[float] = None,
        order_type: str = "limit",
        reduce_only: bool = False,
    ) -> OrderResponse:
        """
        Place an order on Hyperliquid.

        Args:
            symbol: Asset symbol (e.g., "BTC")
            side: "BUY" or "SELL"
            size: Order size
            price: Limit price (required for limit orders)
            order_type: "limit" or "market"
            reduce_only: If True, order can only reduce position

        Returns:
            OrderResponse with success status and order details
        """
        if self.signature_fn is None:
            return OrderResponse(
                success=False,
                message="signature_fn not provided — cannot place orders",
            )

        # Get asset ID
        asset_id = ASSET_IDS.get(symbol.upper())
        if asset_id is None:
            return OrderResponse(
                success=False,
                message=f"Unknown asset: {symbol}",
            )

        # Build order payload
        is_buy = side.upper() == "BUY"

        if order_type == "market":
            order_payload = {
                "type": "market",
                "coin": symbol.upper(),
                "sz": str(size),
            }
        else:
            if price is None:
                return OrderResponse(
                    success=False,
                    message="price is required for limit orders",
                )
            order_payload = {
                "type": "limit",
                "coin": symbol.upper(),
                "sz": str(size),
                "px": str(price),
                "side": "B" if is_buy else "S",
                "reduceOnly": reduce_only,
            }

        # Build full exchange payload
        exchange_payload = {
            "type": "order",
            "groupId": 0,  # Standard group
            "opts": order_payload,
        }

        # Sign and submit
        try:
            signed_payload = self._sign_payload(exchange_payload)
            headers = {"Content-Type": "application/json"}
            resp = requests.post(
                EXCHANGE_API,
                headers=headers,
                data=json.dumps(signed_payload),
                timeout=30,
            )

            if resp.status_code != 200:
                return OrderResponse(
                    success=False,
                    message=f"HTTP {resp.status_code}: {resp.text}",
                    response=resp.json() if resp.text else None,
                )

            result = resp.json()

            if result.get("status") == "ok":
                order_id = result.get("response", {}).get("data", {}).get("oid")
                return OrderResponse(
                    success=True,
                    order_id=str(order_id) if order_id else None,
                    status="filled" if order_type == "market" else "open",
                    response=result,
                )
            else:
                return OrderResponse(
                    success=False,
                    status="rejected",
                    message=str(result),
                    response=result,
                )

        except Exception as e:
            return OrderResponse(
                success=False,
                message=f"Exception: {str(e)}",
            )

    def cancel_order(self, symbol: str, order_id: str) -> OrderResponse:
        """Cancel an open order."""
        if self.signature_fn is None:
            return OrderResponse(
                success=False,
                message="signature_fn not provided — cannot cancel orders",
            )

        cancel_payload = {
            "type": "cancel",
            "coin": symbol.upper(),
            "oid": int(order_id),
        }

        try:
            signed_payload = self._sign_payload(cancel_payload)
            headers = {"Content-Type": "application/json"}
            resp = requests.post(
                EXCHANGE_API,
                headers=headers,
                data=json.dumps(signed_payload),
                timeout=30,
            )
            result = resp.json()

            if result.get("status") == "ok":
                return OrderResponse(success=True, status="cancelled", response=result)
            else:
                return OrderResponse(success=False, message=str(result), response=result)

        except Exception as e:
            return OrderResponse(success=False, message=f"Exception: {str(e)}")

    def cancel_all_orders(self, symbol: Optional[str] = None) -> list[OrderResponse]:
        """Cancel all open orders, optionally filtered by symbol."""
        # First get open orders
        try:
            payload = {
                "type": "open_orders",
                "user": self.wallet_address,
            }
            open_orders = self._info_request(payload)
        except Exception as e:
            return [OrderResponse(success=False, message=f"Could not fetch orders: {e}")]

        results = []
        for order in open_orders:
            oid = order.get("oid")
            coin = order.get("coin", "")
            if symbol and coin.upper() != symbol.upper():
                continue
            if oid:
                result = self.cancel_order(coin, str(oid))
                results.append(result)

        return results

    # -------------------------------------------------------------------------
    # Wallet Info
    # -------------------------------------------------------------------------

    def get_balance(self) -> dict:
        """Get wallet balance information."""
        payload = {
            "type": "balance",
            "user": self.wallet_address,
        }
        data = self._info_request(payload)
        return data

    def get_order_history(self, symbol: Optional[str] = None, limit: int = 100) -> list[dict]:
        """Get historical orders."""
        payload = {
            "type": "order_history",
            "user": self.wallet_address,
            "limit": limit,
        }
        if symbol:
            payload["coin"] = symbol.upper()

        data = self._info_request(payload)
        return data if isinstance(data, list) else []


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------


def hash_payload(payload: str, nonce: int) -> str:
    """
    Compute the hash that Hyperliquid expects for signing.

    Per Hyperliquid spec, the message to sign is:
    keccak256(utf8_encode(payload + nonce))
    """
    import hashlib

    # This mimics what the Hyperliquid SDK does
    # In practice, use the SDK's utils for this
    msg = f"{payload}{nonce}"
    return hashlib.sha3_256(msg.encode("utf-8")).hexdigest()


def create_signature_fn(private_key: str) -> Callable[[str], str]:
    """
    Create a signature function from a private key.

    Requires web3.py:
        pip install web3

    Args:
        private_key: Hex string (0x...)

    Returns:
        A signature function compatible with HyperliquidTrader
    """
    try:
        from web3 import Account

        def sign_fn(msg_hash: str) -> str:
            account = Account.from_key(private_key)
            # Sign the message hash (EIP-191 format)
            signed = account.sign_message(msg_hash)
            return signed.signature.hex()

        return sign_fn
    except ImportError:
        raise ImportError(
            "web3.py is required for signing. "
            "Install it with: pip install web3"
        )
