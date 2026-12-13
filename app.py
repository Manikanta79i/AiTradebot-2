import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List

from fastapi import FastAPI
from fastapi.responses import FileResponse

from bot_engine import BACKTEST_SUMMARY_PATH, DB_PATH, LOG_PATH, BotEngine
from config import settings

engine = BotEngine()
TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.start()
    yield
    engine.stop()


app = FastAPI(title="Delta Exchange India — BTCUSD Trading Bot", lifespan=lifespan)


def _read_recent_trades(limit: int = 20) -> List[Dict[str, Any]]:
    if not os.path.exists(DB_PATH):
        return []
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT timestamp_open AS bar_timestamp, symbol, side, entry_price, sl_price, tp_price, size, exit_price, exit_reason, realized_pnl, status,
                   COALESCE(leverage, 10.0) AS leverage, COALESCE(margin_used, 0.0) AS margin_used
            FROM trades
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        if not rows:
            rows = conn.execute(
                """
                SELECT bar_timestamp, symbol, side, entry_price, sl_price, tp_price, size, paper_mode, created_at
                FROM executed_signals
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def _read_recent_logs(lines: int = 40) -> List[str]:
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
        all_lines = f.read().splitlines()
    return all_lines[-lines:]


@app.get("/api/live-state")
def get_live_state(symbol: str = settings.SYMBOL):
    now = int(time.time())
    candles: List[Dict[str, Any]] = []
    mark_price = None

    try:
        resp = engine.client.get_candles(
            symbol, "1h", start=now - 86400 * 5, end=now
        )
        raw = resp.get("result", [])
        for c in raw:
            t = int(c.get("time", c.get("timestamp", 0)))
            candles.append(
                {
                    "time": t,
                    "open": float(c["open"]),
                    "high": float(c["high"]),
                    "low": float(c["low"]),
                    "close": float(c["close"]),
                }
            )
        candles.sort(key=lambda x: x["time"])
        if candles:
            mark_price = candles[-1]["close"]
    except Exception:
        pass

    status = engine.get_status()
    open_pos = status.get("open_position")
    unrealized_pnl = 0.0
    if open_pos and mark_price is not None:
        entry = float(open_pos.get("entry_price", 0))
        size = float(open_pos.get("size", 0))
        side = str(open_pos.get("side", "")).lower()
        if entry > 0 and size != 0:
            if side in ("buy", "long"):
                unrealized_pnl = (mark_price - entry) * size
            else:
                unrealized_pnl = (entry - mark_price) * size

    backtest_summary = status.get("backtest_summary", {})
    sym_summary = backtest_summary.get("symbols", {}).get(symbol)
    if sym_summary:
        oos = sym_summary.get("out_of_sample_2025_2026") or sym_summary.get("in_sample_2022_2024", {})
    else:
        oos = backtest_summary.get("out_of_sample_2025_2026") or backtest_summary.get(
            "in_sample_2022_2024", {}
        )

    markets_path = os.path.join(os.path.dirname(__file__), "data", "delta_markets.json")
    available_symbols = ["BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD"]
    if os.path.exists(markets_path):
        try:
            with open(markets_path, "r", encoding="utf-8") as f:
                markets = json.load(f)
            top_syms = [m["symbol"] for m in markets[:15] if m.get("symbol")]
            for s in ["BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD"]:
                if s not in top_syms:
                    top_syms.append(s)
            available_symbols = top_syms
        except Exception:
            pass

    trades = _read_recent_trades(20)
    total_open_upnl = 0.0
    total_open_margin = 0.0
    for t in trades:
        margin_used = float(t.get("margin_used") or 0.0)
        t_sym = t.get("symbol", "ETHUSD")
        cv = engine._get_contract_value(t_sym)
        if margin_used <= 0:
            lev = float(t.get("leverage") or settings.DEFAULT_LEVERAGE)
            margin_used = round((float(t["size"]) * cv * float(t["entry_price"])) / lev, 4)
            t["margin_used"] = margin_used
        if t.get("status") == "OPEN":
            total_open_margin += margin_used
            t_mark = engine._fetch_live_mark_price(t_sym)
            if t_mark is not None:
                direction = 1 if str(t.get("side", "")).lower() in ("buy", "long") else -1
                t_upnl = (t_mark - float(t["entry_price"])) * direction * float(t["size"]) * cv
                t["current_price"] = round(t_mark, 2)
                t["unrealized_pnl"] = round(t_upnl, 4)
                total_open_upnl += t["unrealized_pnl"]
            else:
                t["current_price"] = None
                t["unrealized_pnl"] = engine.live_unrealized_pnl
                total_open_upnl += float(engine.live_unrealized_pnl or 0.0)
            t["roi_pct"] = round((float(t["unrealized_pnl"] or 0.0) / margin_used) * 100.0, 2) if margin_used > 0 else 0.0
            t["pnl_inr"] = round(float(t["unrealized_pnl"] or 0.0) * settings.USDT_TO_INR, 2)
        else:
            t["roi_pct"] = round((float(t.get("realized_pnl") or 0.0) / margin_used) * 100.0, 2) if margin_used > 0 else 0.0
            t["pnl_inr"] = round(float(t.get("realized_pnl") or 0.0) * settings.USDT_TO_INR, 2)
        t["margin_inr"] = round(margin_used * settings.USDT_TO_INR, 2)
    unrealized_pnl = round(total_open_upnl, 4)
    available_balance = round(float(status["balance"] or 0.0) - total_open_margin, 2)
    rate = settings.USDT_TO_INR

    scanner_diags = status.get("scanner_diagnostics", [])
    try:
        t_resp = engine.client._request("GET", "/v2/tickers", auth=False)
        t_map = {
            t.get("symbol"): float(t.get("mark_price") or t.get("close") or 0)
            for t in t_resp.get("result", [])
            if t.get("symbol")
        }
        for s in scanner_diags:
            if s.get("symbol") in t_map and t_map[s["symbol"]] > 0:
                s["live_price"] = t_map[s["symbol"]]
    except Exception:
        pass

    return {
        "symbol": symbol,
        "available_symbols": available_symbols,
        "environment": "TESTNET" if "testnet" in settings.BASE_URL else "LIVE",
        "paper_mode": settings.PAPER_MODE,
        "is_running": status["is_running"],
        "is_paused": status["is_paused"],
        "mark_price": mark_price,
        "balance": status["balance"],
        "balance_inr": round(float(status["balance"] or 0.0) * rate, 2),
        "available_balance": available_balance,
        "unrealized_pnl": round(unrealized_pnl, 4),
        "unrealized_pnl_inr": round(unrealized_pnl * rate, 2),
        "usdt_to_inr": rate,
        "open_position": open_pos,
        "last_signal": status["last_signal"],
        "signal_diagnostics": status.get("signal_diagnostics", {}),
        "scanner_diagnostics": scanner_diags,
        "backtest_metrics": oos,
        "backtest_summary": backtest_summary,
        "approved_symbols": engine._load_approved_symbols(),
        "candles": candles[-120:],
        "trades": trades,
        "logs": _read_recent_logs(40),
    }


@app.get("/api/backtest-summary")
def get_backtest_summary(symbol: str = "ETHUSD"):
    if not os.path.exists(BACKTEST_SUMMARY_PATH):
        scanner_diags = status.get("scanner_diagnostics", [])
    try:
        t_resp = engine.client._request("GET", "/v2/tickers", auth=False)
        t_map = {
            t.get("symbol"): float(t.get("mark_price") or t.get("close") or 0)
            for t in t_resp.get("result", [])
            if t.get("symbol")
        }
        for s in scanner_diags:
            if s.get("symbol") in t_map and t_map[s["symbol"]] > 0:
                s["live_price"] = t_map[s["symbol"]]
    except Exception:
        pass

    return {}
    with open(BACKTEST_SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return summary.get("symbols", {}).get(symbol, summary)


@app.post("/api/toggle-bot")
def toggle_bot():
    if not engine.is_running:
        engine.start()
        scanner_diags = status.get("scanner_diagnostics", [])
    try:
        t_resp = engine.client._request("GET", "/v2/tickers", auth=False)
        t_map = {
            t.get("symbol"): float(t.get("mark_price") or t.get("close") or 0)
            for t in t_resp.get("result", [])
            if t.get("symbol")
        }
        for s in scanner_diags:
            if s.get("symbol") in t_map and t_map[s["symbol"]] > 0:
                s["live_price"] = t_map[s["symbol"]]
    except Exception:
        pass

    return {"is_running": True, "is_paused": engine.is_paused, "status": "RUNNING"}
    paused = engine.toggle()
    scanner_diags = status.get("scanner_diagnostics", [])
    try:
        t_resp = engine.client._request("GET", "/v2/tickers", auth=False)
        t_map = {
            t.get("symbol"): float(t.get("mark_price") or t.get("close") or 0)
            for t in t_resp.get("result", [])
            if t.get("symbol")
        }
        for s in scanner_diags:
            if s.get("symbol") in t_map and t_map[s["symbol"]] > 0:
                s["live_price"] = t_map[s["symbol"]]
    except Exception:
        pass

    return {
        "is_running": engine.is_running,
        "is_paused": paused,
        "status": "PAUSED" if paused else "RUNNING",
    }


@app.post("/api/kill-switch")
def kill_switch():
    return engine.kill_switch()


@app.post("/api/simulate-signal")
def simulate_signal(side: str = None):
    return engine.simulate_signal(side=side)


@app.post("/api/skip-signal")
def skip_signal(symbol: str, bar_timestamp: str = ""):
    with sqlite3.connect(DB_PATH) as conn:
        if bar_timestamp:
            conn.execute(
                "UPDATE signal_history SET skipped = 1 WHERE symbol = ? AND bar_timestamp = ?",
                (symbol, bar_timestamp),
            )
            conn.execute(
                "INSERT OR IGNORE INTO executed_signals (bar_timestamp, symbol, side, entry_price, sl_price, tp_price, size, paper_mode, created_at) VALUES (?, ?, 'skip', 0, 0, 0, 0, 1, ?)",
                (f"{symbol}:{bar_timestamp}", symbol, bar_timestamp),
            )
        else:
            conn.execute("UPDATE signal_history SET skipped = 1 WHERE symbol = ?", (symbol,))
        conn.commit()
    return {"status": "ok", "symbol": symbol, "skipped": True}


@app.post("/api/reset-balance")
def reset_balance(balance: float = settings.INITIAL_PAPER_BALANCE):
    new_bal = engine.reset_balance(balance=balance)
    return {"status": "ok", "balance": new_bal, "balance_inr": round(new_bal * settings.USDT_TO_INR, 2)}


@app.post("/api/set-inr-rate")
def set_inr_rate(rate: float = 92.35):
    settings.USDT_TO_INR = float(rate)
    return {"status": "ok", "usdt_to_inr": settings.USDT_TO_INR}


@app.post("/api/set-leverage")
def set_leverage(leverage: float = 25.0):
    settings.DEFAULT_LEVERAGE = int(leverage)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT id, symbol, size, entry_price FROM trades WHERE status = 'OPEN'").fetchall()
        for r in rows:
            cv = engine._get_contract_value(r["symbol"])
            m_used = round((float(r["size"]) * cv * float(r["entry_price"])) / leverage, 4)
            conn.execute("UPDATE trades SET leverage = ?, margin_used = ? WHERE id = ?", (leverage, m_used, r["id"]))
        conn.commit()
    return {"status": "ok", "leverage": leverage}


@app.post("/api/test-trade")
def test_trade():
    if "testnet" not in settings.BASE_URL.lower():
        scanner_diags = status.get("scanner_diagnostics", [])
    try:
        t_resp = engine.client._request("GET", "/v2/tickers", auth=False)
        t_map = {
            t.get("symbol"): float(t.get("mark_price") or t.get("close") or 0)
            for t in t_resp.get("result", [])
            if t.get("symbol")
        }
        for s in scanner_diags:
            if s.get("symbol") in t_map and t_map[s["symbol"]] > 0:
                s["live_price"] = t_map[s["symbol"]]
    except Exception:
        pass

    return {"status": "error", "detail": "Test trade is only enabled on Testnet."}
    now = int(time.time())
    resp = engine.client.get_candles("ETHUSD", "1h", start=now - 7200, end=now)
    candles = resp.get("result", [])
    if not candles:
        scanner_diags = status.get("scanner_diagnostics", [])
    try:
        t_resp = engine.client._request("GET", "/v2/tickers", auth=False)
        t_map = {
            t.get("symbol"): float(t.get("mark_price") or t.get("close") or 0)
            for t in t_resp.get("result", [])
            if t.get("symbol")
        }
        for s in scanner_diags:
            if s.get("symbol") in t_map and t_map[s["symbol"]] > 0:
                s["live_price"] = t_map[s["symbol"]]
    except Exception:
        pass

    return {"status": "error", "detail": "Could not fetch ETHUSD price."}
    mark_price = float(candles[-1]["close"])
    sl_price = round(mark_price * 0.995, 2)
    tp_price = round(mark_price * 1.005, 2)

    order_resp = engine.client.place_market_entry_with_protection(
        product_id=3136,
        side="buy",
        size=1,
        sl_price=sl_price,
        tp_price=tp_price,
        leverage=settings.LEVERAGE,
    )
    fill_price = order_resp.get("fill_price") or mark_price
    from datetime import datetime, timezone
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO trades (timestamp_open, symbol, product_id, side, size, entry_price, sl_price, tp_price, sl_order_id, tp_order_id, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                "ETHUSD",
                3136,
                "buy",
                1,
                fill_price,
                sl_price,
                tp_price,
                order_resp.get("sl_order_id"),
                order_resp.get("tp_order_id"),
            ),
        )
        conn.commit()
    scanner_diags = status.get("scanner_diagnostics", [])
    try:
        t_resp = engine.client._request("GET", "/v2/tickers", auth=False)
        t_map = {
            t.get("symbol"): float(t.get("mark_price") or t.get("close") or 0)
            for t in t_resp.get("result", [])
            if t.get("symbol")
        }
        for s in scanner_diags:
            if s.get("symbol") in t_map and t_map[s["symbol"]] > 0:
                s["live_price"] = t_map[s["symbol"]]
    except Exception:
        pass

    return {"status": "ok", "fill_price": fill_price, "sl_price": sl_price, "tp_price": tp_price, "order": order_resp}


@app.get("/")
def dashboard():
    return FileResponse(os.path.join(TEMPLATES_DIR, "index.html"))
