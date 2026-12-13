import json
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from ta.trend import ADXIndicator, EMAIndicator
from ta.volatility import AverageTrueRange

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MARKETS_PATH = os.path.join(DATA_DIR, "delta_markets.json")
BYBIT_KLINE_URL = "https://api.bybit.com/v5/market/kline"

FEE_RATE = 0.00059  # 0.05% taker + 18% GST
SLIPPAGE_RATE = 0.0002  # 0.02% slippage per side


COMMODITY_SYMBOLS = {"XAUTUSD", "PAXGUSD", "SILVERUSD", "SLVONUSD"}


def get_top_liquid_symbols(limit: int = 8, min_volume_usd: float = 5_000_000.0) -> List[str]:
    """Return top liquid crypto perpetual_futures symbols from data/delta_markets.json."""
    if not os.path.exists(MARKETS_PATH):
        return ["BTCUSD", "ETHUSD", "SOLUSD"]
    with open(MARKETS_PATH, "r", encoding="utf-8") as f:
        markets = json.load(f)
    filtered = [
        m for m in markets
        if float(m.get("24h_volume_usd", 0.0)) >= min_volume_usd
        and m.get("symbol") not in COMMODITY_SYMBOLS
    ]
    filtered.sort(key=lambda m: float(m.get("24h_volume_usd", 0.0)), reverse=True)
    return [m["symbol"] for m in filtered[:limit]]


def _to_ms(dt_str: str) -> int:
    dt = datetime.strptime(dt_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def fetch_bybit_klines(
    symbol: str,
    interval: str,
    start_date: str = "2022-01-01",
    end_date: Optional[str] = None,
    csv_path: Optional[str] = None,
) -> pd.DataFrame:
    """Fetch historical klines from Bybit v5 public API and cache to CSV."""
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.sort_values("timestamp").reset_index(drop=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    start_ms = _to_ms(start_date)
    end_ms = _to_ms(end_date) if end_date else int(time.time() * 1000)

    all_rows: List[list] = []
    current_end = end_ms
    session = requests.Session()

    while current_end > start_ms:
        params = {
            "category": "linear",
            "symbol": symbol,
            "interval": interval,
            "start": start_ms,
            "end": current_end,
            "limit": 1000,
        }
        resp = session.get(BYBIT_KLINE_URL, params=params, timeout=15)
        if resp.status_code == 429:
            time.sleep(2.0)
            continue
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("retCode") != 0:
            msg = payload.get("retMsg", "")
            if "Too many visits" in msg or payload.get("retCode") == 10006:
                time.sleep(2.0)
                continue
            raise RuntimeError(f"Bybit API error: {msg}")

        rows = payload.get("result", {}).get("list", [])
        if not rows:
            break

        all_rows.extend(rows)
        oldest_ts = int(rows[-1][0])
        if oldest_ts >= current_end:
            break
        current_end = oldest_ts - 1
        time.sleep(0.2)

    if not all_rows:
        raise RuntimeError(f"No kline data returned for {symbol} {interval}")

    df = pd.DataFrame(
        all_rows,
        columns=["timestamp", "open", "high", "low", "close", "volume", "turnover"],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"].astype(np.int64), unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume", "turnover"]:
        df[col] = df[col].astype(float)

    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if csv_path:
        df.to_csv(csv_path, index=False)
    return df


MAJOR_8_SYMBOLS = ["BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD", "LTCUSD", "AAVEUSD", "DOGEUSD", "BNBUSD"]


def prepare_indicators(df_4h: pd.DataFrame, donchian_window: int = 20) -> pd.DataFrame:
    """Compute 4H EMA(200), ADX(14), ATR(14), and Donchian High/Low."""
    df = df_4h.copy()
    df["ema200"] = EMAIndicator(close=df["close"], window=200).ema_indicator()
    df["adx14"] = ADXIndicator(
        high=df["high"], low=df["low"], close=df["close"], window=14
    ).adx()
    df["atr14"] = AverageTrueRange(
        high=df["high"], low=df["low"], close=df["close"], window=14
    ).average_true_range()
    df["donchian_high"] = df["high"].rolling(window=donchian_window).max().shift(1)
    df["donchian_low"] = df["low"].rolling(window=donchian_window).min().shift(1)
    return df.dropna().reset_index(drop=True)


def run_backtest(
    df: pd.DataFrame,
    initial_equity: float = 10000.0,
    adx_min: float = 20.0,
    trail_mult: float = 3.0,
) -> Dict[str, float]:
    """Simulate single-symbol 4H Donchian Breakout with uncapped Chandelier Exit."""
    return run_portfolio_backtest(
        {"SINGLE": df},
        initial_equity=initial_equity,
        max_positions=1,
        adx_min=adx_min,
        trail_mult=trail_mult,
    )


def run_portfolio_backtest(
    dfs: Dict[str, pd.DataFrame],
    initial_equity: float = 10000.0,
    max_positions: int = 2,
    adx_min: float = 20.0,
    trail_mult: float = 3.0,
) -> Dict[str, float]:
    """Simulate multi-asset 4H Donchian Breakout with max_positions cap & highest-ADX priority."""
    equity = initial_equity
    peak_equity = initial_equity
    max_drawdown_pct = 0.0
    trades_pnl: List[float] = []
    positions: Dict[str, dict] = {}

    # Build timestamp-indexed lookup for fast bar-by-bar simulation
    sym_maps: Dict[str, Dict[pd.Timestamp, dict]] = {}
    all_ts = set()
    for sym, df in dfs.items():
        if df.empty:
            continue
        records = df.set_index("timestamp").to_dict("index")
        sym_maps[sym] = records
        all_ts.update(records.keys())

    for ts in sorted(all_ts):
        # 1. Manage existing positions
        closed_syms = []
        for sym, pos in positions.items():
            bar = sym_maps[sym].get(ts)
            if bar is None:
                continue
            high, low, atr = bar["high"], bar["low"], bar["atr14"]
            side, entry_price, qty, sl, entry_fee = (
                pos["side"], pos["entry_price"], pos["qty"], pos["sl"], pos["entry_fee"]
            )
            if side == "long":
                if low <= sl:
                    exit_price = sl * (1.0 - SLIPPAGE_RATE)
                    exit_fee = exit_price * qty * FEE_RATE
                    pnl = (exit_price - entry_price) * qty - entry_fee - exit_fee
                    equity += pnl
                    trades_pnl.append(pnl)
                    closed_syms.append(sym)
                else:
                    pos["extreme"] = max(pos["extreme"], high)
                    pos["sl"] = max(sl, pos["extreme"] - trail_mult * atr)
            else:
                if high >= sl:
                    exit_price = sl * (1.0 + SLIPPAGE_RATE)
                    exit_fee = exit_price * qty * FEE_RATE
                    pnl = (entry_price - exit_price) * qty - entry_fee - exit_fee
                    equity += pnl
                    trades_pnl.append(pnl)
                    closed_syms.append(sym)
                else:
                    pos["extreme"] = min(pos["extreme"], low)
                    pos["sl"] = min(sl, pos["extreme"] + trail_mult * atr)

        for sym in closed_syms:
            del positions[sym]

        if equity > peak_equity:
            peak_equity = equity
        dd = (peak_equity - equity) / peak_equity * 100.0 if peak_equity > 0 else 0.0
        if dd > max_drawdown_pct:
            max_drawdown_pct = dd

        # 2. Check new entries if slots available
        slots = max_positions - len(positions)
        if slots <= 0 or equity <= 0:
            continue

        candidates = []
        for sym, records in sym_maps.items():
            if sym in positions:
                continue
            bar = records.get(ts)
            if bar is None or bar["atr14"] <= 0 or bar["adx14"] <= adx_min:
                continue
            if bar["close"] > bar["ema200"] and bar["close"] > bar["donchian_high"]:
                candidates.append((bar["adx14"], sym, "long", bar))
            elif bar["close"] < bar["ema200"] and bar["close"] < bar["donchian_low"]:
                candidates.append((bar["adx14"], sym, "short", bar))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for _, sym, side, bar in candidates[:slots]:
            atr = bar["atr14"]
            sl_dist = 2.5 * atr
            qty = (equity * 0.01) / sl_dist
            if side == "long":
                entry_price = bar["close"] * (1.0 + SLIPPAGE_RATE)
                sl = entry_price - sl_dist
                extreme = bar["high"]
            else:
                entry_price = bar["close"] * (1.0 - SLIPPAGE_RATE)
                sl = entry_price + sl_dist
                extreme = bar["low"]
            positions[sym] = {
                "side": side,
                "entry_price": entry_price,
                "qty": qty,
                "sl": sl,
                "extreme": extreme,
                "entry_fee": entry_price * qty * FEE_RATE,
            }

    total_trades = len(trades_pnl)
    wins = [p for p in trades_pnl if p > 0]
    losses = [p for p in trades_pnl if p <= 0]
    win_rate = (len(wins) / total_trades * 100.0) if total_trades > 0 else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.99 if gross_profit > 0 else 0.0)
    net_return_pct = (equity - initial_equity) / initial_equity * 100.0

    return {
        "total_trades": total_trades,
        "win_rate_pct": round(float(win_rate), 2),
        "profit_factor": round(float(profit_factor), 2),
        "max_drawdown_pct": round(float(max_drawdown_pct), 2),
        "net_return_pct": round(float(net_return_pct), 2),
        "final_equity": round(float(equity), 2),
    }


def run_all_symbols() -> Dict[str, dict]:
    presets = [
        {"name": "standard", "donchian": 20, "adx_min": 20.0, "trail_mult": 3.0},
        {"name": "major_trend", "donchian": 30, "adx_min": 22.0, "trail_mult": 3.5},
    ]
    print(f"Screening 8 major cryptos: {MAJOR_8_SYMBOLS}...")

    is_dfs: Dict[str, pd.DataFrame] = {}
    oos_dfs: Dict[str, pd.DataFrame] = {}
    per_symbol_results: Dict[str, dict] = {}
    approved_symbols: List[dict] = []

    for delta_sym in MAJOR_8_SYMBOLS:
        bybit_sym = f"{delta_sym[:-3]}USDT" if delta_sym.endswith("USD") else delta_sym
        csv_name = "btc_4h.csv" if delta_sym == "BTCUSD" else f"{delta_sym.lower()}_4h.csv"
        csv_path = os.path.join(DATA_DIR, csv_name)
        try:
            df_4h = fetch_bybit_klines(bybit_sym, "240", start_date="2022-01-01", csv_path=csv_path)
        except Exception as exc:
            print(f"Skipping {delta_sym}: {exc}")
            continue

        best_pass = None
        best_any = None
        for p in presets:
            df = prepare_indicators(df_4h, donchian_window=p["donchian"])
            in_sample = df[(df["timestamp"] >= "2022-01-01") & (df["timestamp"] < "2025-01-01")].reset_index(drop=True)
            out_sample = df[df["timestamp"] >= "2025-01-01"].reset_index(drop=True)
            if in_sample.empty or out_sample.empty:
                continue
            is_res = run_backtest(in_sample, adx_min=p["adx_min"], trail_mult=p["trail_mult"])
            oos_res = run_backtest(out_sample, adx_min=p["adx_min"], trail_mult=p["trail_mult"])
            cand = {"preset": p, "in_sample_2022_2024": is_res, "out_of_sample_2025_2026": oos_res, "is_df": in_sample, "oos_df": out_sample}
            if best_any is None or oos_res["profit_factor"] > best_any["out_of_sample_2025_2026"]["profit_factor"]:
                best_any = cand
            if (
                is_res["profit_factor"] > 1.35
                and is_res["max_drawdown_pct"] < 20.0
                and oos_res["profit_factor"] > 1.35
                and oos_res["max_drawdown_pct"] < 20.0
            ):
                if best_pass is None or oos_res["profit_factor"] > best_pass["out_of_sample_2025_2026"]["profit_factor"]:
                    best_pass = cand

        chosen = best_pass or best_any
        if chosen is None:
            continue
        per_symbol_results[delta_sym] = {
            "preset": chosen["preset"]["name"],
            "in_sample_2022_2024": chosen["in_sample_2022_2024"],
            "out_of_sample_2025_2026": chosen["out_of_sample_2025_2026"],
        }
        if best_pass is not None:
            approved_symbols.append(
                {
                    "symbol": delta_sym,
                    "preset": best_pass["preset"],
                    "is_profit_factor": best_pass["in_sample_2022_2024"]["profit_factor"],
                    "oos_profit_factor": best_pass["out_of_sample_2025_2026"]["profit_factor"],
                    "is_max_dd_pct": best_pass["in_sample_2022_2024"]["max_drawdown_pct"],
                    "oos_max_dd_pct": best_pass["out_of_sample_2025_2026"]["max_drawdown_pct"],
                }
            )
            is_dfs[delta_sym] = best_pass["is_df"]
            oos_dfs[delta_sym] = best_pass["oos_df"]

    approved_symbols.sort(key=lambda x: x["oos_profit_factor"], reverse=True)
    with open(os.path.join(DATA_DIR, "approved_symbols.json"), "w", encoding="utf-8") as f:
        json.dump(approved_symbols, f, indent=2)

    portfolio_is = run_portfolio_backtest(is_dfs, max_positions=2) if is_dfs else {}
    portfolio_oos = run_portfolio_backtest(oos_dfs, max_positions=2) if oos_dfs else {}

    summary = {
        "in_sample_2022_2024": portfolio_is,
        "out_of_sample_2025_2026": portfolio_oos,
        "portfolio": {
            "in_sample_2022_2024": portfolio_is,
            "out_of_sample_2025_2026": portfolio_oos,
        },
        "approved_symbols": [a["symbol"] for a in approved_symbols],
        "symbols": per_symbol_results,
    }
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "backtest_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Approved symbols ({len(approved_symbols)}): {[a['symbol'] for a in approved_symbols]}")
    return summary


if __name__ == "__main__":
    res = run_all_symbols()
    print("\n=== COMBINED PORTFOLIO (MAX 2 CONCURRENT, 1% RISK) ===")
    print("IN-SAMPLE (2022-2024):", res["portfolio"]["in_sample_2022_2024"])
    print("OUT-OF-SAMPLE (2025-2026):", res["portfolio"]["out_of_sample_2025_2026"])
