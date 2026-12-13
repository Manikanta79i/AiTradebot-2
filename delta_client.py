import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import requests

from config import settings


class DeltaClient:
    """Delta Exchange India v2 REST API client with HMAC-SHA256 signing."""

    def __init__(
        self,
        api_key: str = settings.DELTA_API_KEY,
        api_secret: str = settings.DELTA_API_SECRET,
        base_url: str = settings.BASE_URL,
    ) -> None:
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def _generate_signature(
        self, method: str, path: str, query_string: str = "", payload: str = ""
    ) -> tuple[str, str]:
        timestamp = str(int(time.time()))
        signature_data = f"{method.upper()}{timestamp}{path}{query_string}{payload}"
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            signature_data.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return timestamp, signature

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
        auth: bool = True,
    ) -> Dict[str, Any]:
        query_string = f"?{urlencode(params)}" if params else ""
        payload = json.dumps(body, separators=(",", ":")) if body else ""
        url = f"{self.base_url}{path}{query_string}"

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "python-delta-bot",
        }
        if auth:
            timestamp, signature = self._generate_signature(
                method, path, query_string, payload
            )
            headers["api-key"] = self.api_key
            headers["timestamp"] = timestamp
            headers["signature"] = signature

        resp = self.session.request(
            method=method.upper(),
            url=url,
            data=payload if body else None,
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()

    def get_candles(
        self,
        symbol: str,
        resolution: str,
        start: Optional[int] = None,
        end: Optional[int] = None,
    ) -> Dict[str, Any]:
        end_ts = end if end is not None else int(time.time())
        if start is not None:
            start_ts = start
        elif resolution == "4h":
            start_ts = end_ts - (250 * 4 * 3600)
        else:
            start_ts = end_ts - 86400 * 7
        params = {
            "symbol": symbol,
            "resolution": resolution,
            "start": start_ts,
            "end": end_ts,
        }
        return self._request("GET", "/v2/history/candles", params=params, auth=False)

    def get_wallet_balance(self) -> Dict[str, Any]:
        return self._request("GET", "/v2/wallet/balances", auth=True)

    def get_open_position(self, product_id: int) -> Dict[str, Any]:
        return self._request(
            "GET", "/v2/positions", params={"product_id": product_id}, auth=True
        )

    def set_leverage(self, product_id: int, leverage: int) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/v2/products/{product_id}/orders/leverage",
            body={"leverage": str(leverage)},
            auth=True,
        )

    def set_product_leverage(self, product_id: int, leverage: float) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/v2/orders/leverage",
            body={"product_id": product_id, "leverage": str(leverage)},
            auth=True,
        )

    def get_product_leverage(self, product_id: int) -> float:
        if self.api_key and self.api_secret and "your_delta" not in self.api_key:
            try:
                resp = self._request("GET", "/v2/orders/leverage", params={"product_id": product_id}, auth=True)
                lev = resp.get("result", {}).get("leverage")
                if lev is not None:
                    return float(lev)
            except Exception:
                pass
        return float(settings.DEFAULT_LEVERAGE)

    def place_bracket_order(
        self,
        product_id: int,
        side: str,
        size: int,
        stop_loss_price: float,
        take_profit_price: float,
        order_type: str = "market_order",
        limit_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "product_id": product_id,
            "size": size,
            "side": side,
            "order_type": order_type,
            "bracket_stop_loss_price": str(round(stop_loss_price, 2)),
            "bracket_take_profit_price": str(round(take_profit_price, 2)),
            "bracket_stop_loss_limit_price": str(round(stop_loss_price, 2)),
            "bracket_take_profit_limit_price": str(round(take_profit_price, 2)),
        }
        if order_type == "limit_order" and limit_price is not None:
            body["limit_price"] = str(round(limit_price, 2))
        return self._request("POST", "/v2/orders", body=body, auth=True)

    def close_all_positions(self) -> Dict[str, Any]:
        return self._request(
            "POST",
            "/v2/positions/close_all",
            body={"close_all_portfolio": True, "close_all_isolated": True},
            auth=True,
        )

    def cancel_all_orders(self, product_id: int) -> Dict[str, Any]:
        return self._request(
            "DELETE",
            "/v2/orders/all",
            body={"product_id": product_id},
            auth=True,
        )

    def get_order_history(self, product_id: int, page_size: int = 20) -> Dict[str, Any]:
        return self._request(
            "GET",
            "/v2/orders/history",
            params={"product_id": product_id, "page_size": page_size},
            auth=True,
        )

    def place_market_entry_with_protection(
        self,
        product_id: int,
        side: str,
        size: int,
        sl_price: float,
        tp_price: float,
        leverage: int = settings.LEVERAGE,
    ) -> Dict[str, Any]:
        self.set_leverage(product_id, leverage)
        pos_resp = self.get_open_position(product_id)
        pos = pos_resp.get("result")
        if isinstance(pos, dict) and float(pos.get("size", 0)) != 0:
            raise RuntimeError(f"Open position already exists for product_id={product_id}")

        entry_resp = self._request(
            "POST",
            "/v2/orders",
            body={
                "product_id": product_id,
                "size": size,
                "side": side,
                "order_type": "market_order",
            },
            auth=True,
        )
        entry_res = entry_resp.get("result", {})
        fill_price = float(entry_res.get("average_fill_price") or entry_res.get("limit_price") or 0.0)

        opp_side = "sell" if side == "buy" else "buy"
        sl_resp = self._request(
            "POST",
            "/v2/orders",
            body={
                "product_id": product_id,
                "size": size,
                "side": opp_side,
                "order_type": "market_order",
                "stop_order_type": "stop_loss_order",
                "stop_price": str(round(sl_price, 2)),
                "reduce_only": True,
            },
            auth=True,
        )
        tp_resp = self._request(
            "POST",
            "/v2/orders",
            body={
                "product_id": product_id,
                "size": size,
                "side": opp_side,
                "order_type": "limit_order",
                "stop_order_type": "take_profit_order",
                "stop_price": str(round(tp_price, 2)),
                "limit_price": str(round(tp_price, 2)),
                "reduce_only": True,
            },
            auth=True,
        )
        return {
            "entry_order": entry_res,
            "fill_price": fill_price,
            "sl_order_id": sl_resp.get("result", {}).get("id"),
            "tp_order_id": tp_resp.get("result", {}).get("id"),
        }

    def update_trailing_sl(
        self,
        product_id: int,
        sl_order_id: int,
        new_sl_price: float,
        side: str = "sell",
        size: int = 1,
    ) -> Dict[str, Any]:
        try:
            return self._request(
                "PUT",
                "/v2/orders",
                body={
                    "id": sl_order_id,
                    "product_id": product_id,
                    "stop_price": str(round(new_sl_price, 2)),
                },
                auth=True,
            )
        except Exception:
            try:
                self._request("DELETE", "/v2/orders", body={"id": sl_order_id, "product_id": product_id}, auth=True)
            except Exception:
                pass
            return self._request(
                "POST",
                "/v2/orders",
                body={
                    "product_id": product_id,
                    "size": size,
                    "side": side,
                    "order_type": "market_order",
                    "stop_order_type": "stop_loss_order",
                    "stop_price": str(round(new_sl_price, 2)),
                    "reduce_only": True,
                },
                auth=True,
            )

