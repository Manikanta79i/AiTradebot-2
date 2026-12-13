import json
import os
from typing import Any, Dict, List

import requests

BASE_URL = "https://api.india.delta.exchange"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUT_PATH = os.path.join(DATA_DIR, "delta_markets.json")


def fetch_live_perpetuals() -> List[Dict[str, Any]]:
    products_resp = requests.get(f"{BASE_URL}/v2/products", timeout=15)
    products_resp.raise_for_status()
    products = products_resp.json().get("result", [])

    tickers_resp = requests.get(f"{BASE_URL}/v2/tickers", timeout=15)
    tickers_resp.raise_for_status()
    tickers = tickers_resp.json().get("result", [])

    ticker_map = {t.get("symbol"): t for t in tickers if t.get("symbol")}

    markets: List[Dict[str, Any]] = []
    for p in products:
        if p.get("state") == "live" and p.get("contract_type") == "perpetual_futures":
            symbol = p.get("symbol")
            t = ticker_map.get(symbol, {})
            turnover_usd = float(t.get("turnover_usd") or t.get("volume") or 0.0)
            markets.append(
                {
                    "symbol": symbol,
                    "product_id": p.get("id"),
                    "max_leverage": p.get("default_leverage") or p.get("max_leverage"),
                    "tick_size": p.get("tick_size"),
                    "contract_value": p.get("contract_value"),
                    "24h_volume_usd": round(turnover_usd, 2),
                }
            )

    markets.sort(key=lambda x: x["24h_volume_usd"], reverse=True)
    return markets


def main() -> None:
    markets = fetch_live_perpetuals()
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(markets, f, indent=2)

    print(
        f"{'SYMBOL':<14} {'ID':<8} {'MAX_LEV':<8} {'TICK_SIZE':<12} {'CONTRACT_VAL':<14} {'24H_VOL_USD':>16}"
    )
    print("-" * 78)
    for m in markets[:25]:
        print(
            f"{str(m['symbol']):<14} {str(m['product_id']):<8} {str(m['max_leverage']):<8} "
            f"{str(m['tick_size']):<12} {str(m['contract_value']):<14} {m['24h_volume_usd']:>16,.2f}"
        )
    print(f"\nSaved {len(markets)} live perpetual_futures markets to {OUT_PATH}")


if __name__ == "__main__":
    main()

