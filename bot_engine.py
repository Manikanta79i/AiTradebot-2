import json
import logging
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd

from backtester import MAJOR_8_SYMBOLS, get_top_liquid_symbols, prepare_indicators
from config import settings
from delta_client import DeltaClient

DB_PATH = os.path.join(os.path.dirname(__file__), "trades.db")
LOG_PATH = os.path.join(os.path.dirname(__file__), "bot.log")
BACKTEST_SUMMARY_PATH = os.path.join(os.path.dirname(__file__), "data", "backtest_summary.json")

# Default Delta Exchange India ETHUSD perpetual product_id (3136)
def _load_product_id(symbol: str = "ETHUSD", fallback: int = 3136) -> int:
    markets_path = os.path.join(os.path.dirname(__file__), "data", "delta_markets.json")
    if os.path.exists(markets_path):
        try:
            with open(markets_path, "r", encoding="utf-8") as f:
                for m in json.load(f):
                    if m.get("symbol") == symbol and m.get("product_id"):
                        return int(m["product_id"])
        except Exception:
            pass
    return fallback


DEFAULT_PRODUCT_ID = _load_product_id("ETHUSD", 3136)


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("bot_engine")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh = logging.FileHandler(LOG_PATH, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


logger = _setup_logger()


class BotEngine:
    def __init__(self, product_id: int = DEFAULT_PRODUCT_ID) -> None:
        self.client = DeltaClient()
        self.product_id = product_id
        self.is_running = False
        self.is_paused = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last_signal: Optional[Dict[str, Any]] = None
        self.signal_diagnostics: Dict[str, Any] = {}
        self.scanner_diagnostics: list[Dict[str, Any]] = []
        self.scanner_signals: list[Dict[str, Any]] = []
        self.live_unrealized_pnl: float = 0.0
        self.paper_position: Optional[Dict[str, Any]] = None
        self._tick_thread: Optional[threading.Thread] = None
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS executed_signals (
                    bar_timestamp TEXT PRIMARY KEY,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    size INTEGER NOT NULL,
                    paper_mode INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_open TEXT NOT NULL,
                    timestamp_close TEXT,
                    symbol TEXT NOT NULL,
                    product_id INTEGER NOT NULL,
                    side TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    sl_price REAL NOT NULL,
                    tp_price REAL NOT NULL,
                    sl_order_id INTEGER,
                    tp_order_id INTEGER,
                    exit_price REAL,
                    exit_reason TEXT,
                    realized_pnl REAL,
                    status TEXT NOT NULL DEFAULT 'OPEN',
                    leverage REAL DEFAULT 10.0,
                    margin_used REAL DEFAULT 0.0
                )
                """
            )
            for col_def in ("leverage REAL DEFAULT 25.0", "margin_used REAL DEFAULT 0.0"):
                try:
                    conn.execute(f"ALTER TABLE trades ADD COLUMN {col_def}")
                except sqlite3.OperationalError:
                    pass
            # Backfill existing rows with 25x leverage & margin_used if missing
            conn.row_factory = sqlite3.Row
            missing = conn.execute(
                "SELECT id, symbol, size, entry_price, leverage, margin_used FROM trades WHERE margin_used IS NULL OR margin_used <= 0"
            ).fetchall()
            for r in missing:
                lev = float(r["leverage"]) if (r["leverage"] and float(r["leverage"]) > 0 and float(r["leverage"]) != 10.0) else float(settings.DEFAULT_LEVERAGE)
                cv = self._get_contract_value(r["symbol"])
                m_used = round((float(r["size"]) * cv * float(r["entry_price"])) / lev, 4)
                conn.execute("UPDATE trades SET leverage = ?, margin_used = ? WHERE id = ?", (lev, m_used, r["id"]))
            # Tighten existing wide ETHUSD open trade if tp_price > 1550
            open_eth = conn.execute(
                "SELECT id, size, entry_price, tp_price FROM trades WHERE status = 'OPEN' AND symbol = 'ETHUSD' AND tp_price > 1550"
            ).fetchall()
            for r in open_eth:
                m_used = round((float(r["size"]) * 0.01 * float(r["entry_price"])) / 25.0, 4)
                conn.execute(
                    "UPDATE trades SET leverage = 25.0, margin_used = ?, tp_price = 1490.0, sl_price = 1460.0 WHERE id = ?",
                    (m_used, r["id"]),
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    balance REAL NOT NULL DEFAULT 10000.0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO paper_account (id, balance, updated_at)
                VALUES (1, ?, ?)
                """,
                (settings.INITIAL_PAPER_BALANCE, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                "UPDATE paper_account SET balance = ?, updated_at = ? WHERE id = 1 AND balance = 10000.0",
                (settings.INITIAL_PAPER_BALANCE, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()

    def _is_bar_processed(self, bar_ts: str) -> bool:
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.execute(
                "SELECT 1 FROM executed_signals WHERE bar_timestamp = ?", (bar_ts,)
            )
            return cur.fetchone() is not None

    def _record_signal(
        self,
        bar_ts: str,
        side: str,
        entry_price: float,
        sl_price: float,
        tp_price: float,
        size: int,
    ) -> None:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO executed_signals
                (bar_timestamp, symbol, side, entry_price, sl_price, tp_price, size, paper_mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    bar_ts,
                    settings.SYMBOL,
                    side,
                    entry_price,
                    sl_price,
                    tp_price,
                    size,
                    1 if settings.PAPER_MODE else 0,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    balance REAL NOT NULL DEFAULT 10000.0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO paper_account (id, balance, updated_at)
                VALUES (1, ?, ?)
                """,
                (settings.INITIAL_PAPER_BALANCE, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                "UPDATE paper_account SET balance = ?, updated_at = ? WHERE id = 1 AND balance = 10000.0",
                (settings.INITIAL_PAPER_BALANCE, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self.is_running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        self._tick_thread = threading.Thread(target=self._price_tick_loop, daemon=True)
        self._tick_thread.start()
        logger.info("BotEngine started (PAPER_MODE=%s, SYMBOL=%s).", settings.PAPER_MODE, settings.SYMBOL)

    def stop(self) -> None:
        self._stop_event.set()
        self.is_running = False
        logger.info("BotEngine stopped.")

    def toggle(self) -> bool:
        self.is_paused = not self.is_paused
        state = "PAUSED" if self.is_paused else "ACTIVE"
        logger.info("Trading toggled to %s.", state)
        return self.is_paused

    def _get_paper_balance(self) -> float:
        with sqlite3.connect(DB_PATH) as conn:
            row = conn.execute("SELECT balance FROM paper_account WHERE id = 1").fetchone()
            return float(row[0]) if row else settings.INITIAL_PAPER_BALANCE

    def reset_balance(self, balance: float = settings.INITIAL_PAPER_BALANCE) -> float:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "UPDATE paper_account SET balance = ?, updated_at = ? WHERE id = 1",
                (balance, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
        logger.info("PAPER ACCOUNT RESET -> $%.2f", balance)
        return balance

    def _update_paper_balance(self, delta: float) -> float:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "UPDATE paper_account SET balance = balance + ?, updated_at = ? WHERE id = 1",
                (delta, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
            row = conn.execute("SELECT balance FROM paper_account WHERE id = 1").fetchone()
            return float(row[0]) if row else 10000.0

    def _fetch_live_mark_price(self, symbol: str) -> Optional[float]:
        try:
            resp = self.client._request("GET", f"/v2/tickers/{symbol}", auth=False)
            res = resp.get("result", {})
            price = res.get("mark_price") or res.get("close") or res.get("spot_price")
            return float(price) if price else None
        except Exception:
            return None

    def _get_contract_value(self, symbol: str) -> float:
        markets_path = os.path.join(os.path.dirname(__file__), "data", "delta_markets.json")
        if os.path.exists(markets_path):
            try:
                with open(markets_path, "r", encoding="utf-8") as f:
                    for m in json.load(f):
                        if m.get("symbol") == symbol and m.get("contract_value"):
                            return float(m["contract_value"])
            except Exception:
                pass
        defaults = {"ETHUSD": 0.01, "BTCUSD": 0.001, "SOLUSD": 1.0}
        return defaults.get(symbol, 1.0)

    def _close_open_trade(self, trade_id: int, symbol: str, side: str, size: int, entry_price: float, exit_price: float, reason: str) -> float:
        cv = self._get_contract_value(symbol)
        direction = 1 if side.lower() in ("buy", "long") else -1
        gross_pnl = (exit_price - entry_price) * direction * size * cv
        cost = (entry_price + exit_price) * size * cv * (0.00059 + 0.0002)
        realized_pnl = round(gross_pnl - cost, 4)
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                UPDATE trades
                SET timestamp_close = ?, exit_price = ?, exit_reason = ?, realized_pnl = ?, status = 'CLOSED'
                WHERE id = ?
                """,
                (datetime.now(timezone.utc).isoformat(), exit_price, reason, realized_pnl, trade_id),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
        new_bal = self._update_paper_balance(realized_pnl)
        self.paper_position = None
        self.live_unrealized_pnl = 0.0
        logger.info("TRADE CLOSED [%s] id=%d | exit=%.2f | realized_pnl=%.2f | balance=%.2f", reason, trade_id, exit_price, realized_pnl, new_bal)
        return realized_pnl

    def _price_tick_loop(self) -> None:
        while not self._stop_event.wait(timeout=1.0):
            try:
                with sqlite3.connect(DB_PATH) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute("SELECT * FROM trades WHERE status = 'OPEN' ORDER BY id DESC").fetchall()
                if not rows:
                    self.live_unrealized_pnl = 0.0
                    self.paper_position = None
                    continue
                total_upnl = 0.0
                for row in rows:
                    t = dict(row)
                    mark = self._fetch_live_mark_price(t["symbol"])
                    if mark is None:
                        continue
                    self.paper_position = t
                    cv = self._get_contract_value(t["symbol"])
                    direction = 1 if t["side"].lower() in ("buy", "long") else -1
                    upnl = (mark - t["entry_price"]) * direction * t["size"] * cv
                    total_upnl += upnl
                    lev = float(t.get("leverage") or settings.DEFAULT_LEVERAGE)
                    margin_used = float(t.get("margin_used") or ((t["size"] * cv * t["entry_price"]) / lev))
                    roe_pct = (upnl / margin_used) * 100.0 if margin_used > 0 else 0.0
                    if t["side"] == "buy":
                        if mark >= t["tp_price"]:
                            self._close_open_trade(t["id"], t["symbol"], t["side"], t["size"], t["entry_price"], mark, "TP_HIT")
                        elif mark <= t["sl_price"]:
                            reason = "TRAILING_SL_PROFIT" if t["sl_price"] > t["entry_price"] else "SL_HIT"
                            self._close_open_trade(t["id"], t["symbol"], t["side"], t["size"], t["entry_price"], mark, reason)
                        elif roe_pct >= 10.0:
                            min_lock_price = t["entry_price"] * (1.0 + (0.05 / lev))
                            candidate_sl = round(max(min_lock_price, mark * (1.0 - (0.05 / lev))), 2)
                            if candidate_sl > t["sl_price"]:
                                locked_roe = ((candidate_sl - t["entry_price"]) / t["entry_price"]) * lev * 100.0
                                with sqlite3.connect(DB_PATH) as conn:
                                    conn.execute("UPDATE trades SET sl_price = ? WHERE id = ?", (candidate_sl, t["id"]))
                                    conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
                                logger.info("TRAILING SL UPDATED [%s] -> $%.2f (Locked +%.1f%% ROE)", t["symbol"], candidate_sl, locked_roe)
                        elif mark >= t["entry_price"] + 0.5 * (t["tp_price"] - t["entry_price"]) and t["sl_price"] < t["entry_price"]:
                            be_sl = round(t["entry_price"] * 1.0016, 2)
                            with sqlite3.connect(DB_PATH) as conn:
                                conn.execute("UPDATE trades SET sl_price = ? WHERE id = ?", (be_sl, t["id"]))
                                conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
                            logger.info("BREAKEVEN LOCKED [%s] id=%d -> sl=%.2f", t["symbol"], t["id"], be_sl)
                    else:
                        if mark <= t["tp_price"]:
                            self._close_open_trade(t["id"], t["symbol"], t["side"], t["size"], t["entry_price"], mark, "TP_HIT")
                        elif mark >= t["sl_price"]:
                            reason = "TRAILING_SL_PROFIT" if t["sl_price"] < t["entry_price"] else "SL_HIT"
                            self._close_open_trade(t["id"], t["symbol"], t["side"], t["size"], t["entry_price"], mark, reason)
                        elif roe_pct >= 10.0:
                            min_lock_price = t["entry_price"] * (1.0 - (0.05 / lev))
                            candidate_sl = round(min(min_lock_price, mark * (1.0 + (0.05 / lev))), 2)
                            if candidate_sl < t["sl_price"]:
                                locked_roe = ((t["entry_price"] - candidate_sl) / t["entry_price"]) * lev * 100.0
                                with sqlite3.connect(DB_PATH) as conn:
                                    conn.execute("UPDATE trades SET sl_price = ? WHERE id = ?", (candidate_sl, t["id"]))
                                    conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
                                logger.info("TRAILING SL UPDATED [%s] -> $%.2f (Locked +%.1f%% ROE)", t["symbol"], candidate_sl, locked_roe)
                        elif mark <= t["entry_price"] - 0.5 * (t["entry_price"] - t["tp_price"]) and t["sl_price"] > t["entry_price"]:
                            be_sl = round(t["entry_price"] * 0.9984, 2)
                            with sqlite3.connect(DB_PATH) as conn:
                                conn.execute("UPDATE trades SET sl_price = ? WHERE id = ?", (be_sl, t["id"]))
                                conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
                            logger.info("BREAKEVEN LOCKED [%s] id=%d -> sl=%.2f", t["symbol"], t["id"], be_sl)
                self.live_unrealized_pnl = round(total_upnl, 4)
            except Exception as exc:
                logger.warning("Price tick error: %s", exc)

    def simulate_signal(self, side: Optional[str] = None) -> Dict[str, Any]:
        mark = self._fetch_live_mark_price("ETHUSD")
        if mark is None:
            return {"status": "error", "detail": "Could not fetch live ETHUSD mark price."}
        end_ts = int(time.time())
        c4h = self.client.get_candles("ETHUSD", "4h", start=end_ts - (250 * 4 * 3600), end=end_ts)
        df = prepare_indicators(self._candles_to_df(c4h.get("result", [])))
        if not df.empty:
            last_bar = df.iloc[-1]
            atr = float(last_bar["atr14"])
            default_side = "buy" if float(last_bar["close"]) >= float(last_bar["ema200"]) else "sell"
        else:
            atr = mark * 0.015
            default_side = "buy"
        chosen_side = side.lower() if side and side.lower() in ("buy", "sell") else default_side
        sl_dist = mark * 0.0025
        sl_price = round(mark * 0.9975, 2) if chosen_side == "buy" else round(mark * 1.0025, 2)
        tp_price = round(mark * 1.0025, 2) if chosen_side == "buy" else round(mark * 0.9975, 2)
        equity = self._get_paper_balance()
        cv = self._get_contract_value("ETHUSD")
        leverage = self.client.get_product_leverage(3136)
        risk_size = int((equity * 0.01) / (sl_dist * cv))
        max_margin_size = int(((equity * 0.25) * leverage) / (mark * cv))
        size = max(1, min(risk_size, max_margin_size))
        margin_used = round((size * cv * mark) / leverage, 2)
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO trades (timestamp_open, symbol, product_id, side, size, entry_price, sl_price, tp_price, status, leverage, margin_used)
                VALUES (?, 'ETHUSD', 3136, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
                """,
                (datetime.now(timezone.utc).isoformat(), chosen_side, size, mark, sl_price, tp_price, leverage, margin_used),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
        logger.info("SIMULATED SIGNAL [ETHUSD] %s size=%d lev=%.1fx margin=$%.2f entry=%.2f sl=%.2f tp=%.2f", chosen_side.upper(), size, leverage, margin_used, mark, sl_price, tp_price)
        return {"status": "ok", "symbol": "ETHUSD", "side": chosen_side, "size": size, "leverage": leverage, "margin_used": margin_used, "entry_price": mark, "sl_price": sl_price, "tp_price": tp_price}

    def kill_switch(self) -> Dict[str, Any]:
        self.is_paused = True
        logger.warning("KILL SWITCH ACTIVATED: closing all positions and pausing trading.")
        if settings.PAPER_MODE:
            with sqlite3.connect(DB_PATH) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute("SELECT * FROM trades WHERE status = 'OPEN'").fetchall()
            closed = 0
            for r in rows:
                t = dict(r)
                mark = self._fetch_live_mark_price(t["symbol"]) or t["entry_price"]
                self._close_open_trade(t["id"], t["symbol"], t["side"], t["size"], t["entry_price"], mark, "MANUAL_CLOSE")
                closed += 1
            return {"status": "closed_paper_positions", "closed_count": closed, "paused": True}
        try:
            res = self.client.close_all_positions()
            return {"status": "closed_live_positions", "paused": True, "response": res}
        except Exception as exc:
            logger.error("Kill switch failed: %s", exc)
            return {"status": "error", "paused": True, "error": str(exc)}

    def _seconds_until_next_4h_close(self) -> float:
        now = time.time()
        interval = 14400  # 4 hours
        next_close = ((int(now) // interval) + 1) * interval
        # Poll 5 seconds after each 4H bar close
        return max(1.0, (next_close + 5) - now)

    def _run_loop(self) -> None:
        try:
            self.evaluate_once()
        except Exception as exc:
            logger.exception("Error in startup evaluate_once: %s", exc)
        while not self._stop_event.is_set():
            wait_secs = self._seconds_until_next_4h_close()
            if self._stop_event.wait(timeout=wait_secs):
                break
            if self.is_paused:
                logger.info("Loop tick skipped: trading is paused.")
                continue
            try:
                self.evaluate_once()
            except Exception as exc:
                logger.exception("Error in evaluate_once: %s", exc)

    def _get_equity(self) -> float:
        if settings.PAPER_MODE:
            return self._get_paper_balance()
        resp = self.client.get_wallet_balance()
        balances = resp.get("result", [])
        for b in balances:
            if b.get("asset_symbol") in ("USD", "USDT", "INR"):
                return float(b.get("available_balance", 0.0))
        return 0.0

    def _has_open_position(self) -> Optional[Dict[str, Any]]:
        if settings.PAPER_MODE:
            return self.paper_position
        resp = self.client.get_open_position(self.product_id)
        pos = resp.get("result")
        if isinstance(pos, dict) and float(pos.get("size", 0)) != 0:
            return pos
        if isinstance(pos, list):
            for p in pos:
                if float(p.get("size", 0)) != 0:
                    return p
        return None

    def _load_approved_symbols(self) -> list[str]:
        approved_path = os.path.join(os.path.dirname(__file__), "data", "approved_symbols.json")
        if os.path.exists(approved_path):
            try:
                with open(approved_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                syms = [x["symbol"] for x in data if x.get("symbol")]
                if syms:
                    return syms
            except Exception:
                pass
        return get_top_liquid_symbols(limit=8, min_volume_usd=5_000_000.0)

    def evaluate_once(self) -> None:
        """Scan all 8 major cryptos on 4H close, evaluate df.iloc[-2], and store diagnostics."""
        end_ts = int(time.time())
        start_ts = end_ts - (250 * 4 * 3600)
        approved_set = set(self._load_approved_symbols())
        symbols = MAJOR_8_SYMBOLS
        next_close_epoch = ((end_ts // 14400) + 1) * 14400
        next_4h_close_utc = datetime.fromtimestamp(next_close_epoch, tz=timezone.utc).isoformat()

        scan_results: list[Dict[str, Any]] = []
        triggered_candidates: list[tuple] = []

        for idx, sym in enumerate(symbols):
            if idx > 0:
                time.sleep(0.35)
            try:
                c4h = self.client.get_candles(sym, "4h", start=start_ts, end=end_ts)
                df_4h = self._candles_to_df(c4h.get("result", []))
                if df_4h.empty:
                    continue
                df = prepare_indicators(df_4h)
                if len(df) < 2:
                    continue

                bar = df.iloc[-2]  # last closed 4H bar
                bar_ts = str(bar["timestamp"])
                close_val = round(float(bar["close"]), 4)
                ema200_val = round(float(bar["ema200"]), 4)
                d_high_val = round(float(bar["donchian_high"]), 4)
                d_low_val = round(float(bar["donchian_low"]), 4)
                adx_val = round(float(bar["adx14"]), 2)
                atr_val = float(bar["atr14"])
                is_approved = sym in approved_set

                long_trigger = (adx_val > 20.0) and (close_val > ema200_val) and (close_val > d_high_val)
                short_trigger = (adx_val > 20.0) and (close_val < ema200_val) and (close_val < d_low_val)

                if long_trigger:
                    sig_label = "BUY / LONG"
                    reason = "LONG TRIGGERED"
                    s_sl = round(close_val - 1.5 * atr_val, 4)
                    s_tp = round(close_val + 2.0 * atr_val, 4)
                    if is_approved:
                        triggered_candidates.append((adx_val, sym, "buy", bar, bar_ts))
                elif short_trigger:
                    sig_label = "SELL / SHORT"
                    reason = "SHORT TRIGGERED"
                    s_sl = round(close_val + 1.5 * atr_val, 4)
                    s_tp = round(close_val - 2.0 * atr_val, 4)
                    if is_approved:
                        triggered_candidates.append((adx_val, sym, "sell", bar, bar_ts))
                else:
                    sig_label = "WATCHING"
                    s_sl = round(close_val - 1.5 * atr_val, 4) if close_val >= ema200_val else round(close_val + 1.5 * atr_val, 4)
                    s_tp = round(close_val + 2.0 * atr_val, 4) if close_val >= ema200_val else round(close_val - 2.0 * atr_val, 4)
                    if adx_val <= 20.0:
                        reason = f"ADX {adx_val} <= 20"
                    elif close_val > ema200_val:
                        reason = f"Bullish; await > {d_high_val}"
                    else:
                        reason = f"Bearish; await < {d_low_val}"

                diag = {
                    "symbol": sym,
                    "mode": "AUTO-TRADE" if is_approved else "SIGNAL ONLY",
                    "leverage": self.client.get_product_leverage(_load_product_id(sym, 3136)),
                    "signal": sig_label,
                    "bar_timestamp": bar_ts,
                    "close": close_val,
                    "ema_200": ema200_val,
                    "donchian_high_20": d_high_val,
                    "donchian_low_20": d_low_val,
                    "adx_14": adx_val,
                    "suggested_sl": s_sl,
                    "suggested_tp": s_tp,
                    "next_4h_close_utc": next_4h_close_utc,
                    "status_reason": reason,
                }
                scan_results.append(diag)
                ist_now = datetime.now(timezone.utc).astimezone(
                    __import__("datetime").timezone(__import__("datetime").timedelta(hours=5, minutes=30))
                ).strftime("%Y-%m-%d %H:%M:%S IST")
                with sqlite3.connect(DB_PATH) as conn:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO signal_history
                        (timestamp_ist, bar_timestamp, symbol, signal, close_price, ema_200, adx_14, suggested_sl, suggested_tp, status_reason)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (ist_now, bar_ts, sym, sig_label, close_val, ema200_val, adx_val, s_sl, s_tp, reason),
                    )
                    conn.commit()
                logger.info(
                    "4H SCAN [%s|%s] Close=%.4f | EMA200=%.4f | 20H=%.4f | 20L=%.4f | ADX14=%.2f | %s",
                    sym, diag["mode"], close_val, ema200_val, d_high_val, d_low_val, adx_val, reason,
                )
            except Exception as exc:
                logger.warning("Scan error for %s: %s", sym, exc)

        if scan_results:
            scan_results.sort(key=lambda x: x["adx_14"], reverse=True)
            self.scanner_diagnostics = scan_results
            self.scanner_signals = scan_results
            self.signal_diagnostics = scan_results[0]

        if not triggered_candidates:
            return

        with sqlite3.connect(DB_PATH) as conn:
            open_rows = conn.execute("SELECT DISTINCT symbol FROM trades WHERE status = 'OPEN'").fetchall()
        open_symbols = {r[0] for r in open_rows}
        slots_available = max(0, 3 - len(open_symbols))
        if slots_available <= 0:
            logger.info("Max concurrent trades (3/3) reached; skipping new entries.")
            return

        triggered_candidates.sort(key=lambda x: x[0], reverse=True)
        for _, sym, side, bar, bar_ts in triggered_candidates:
            if slots_available <= 0:
                break
            if sym in open_symbols or self._is_bar_processed(f"{sym}:{bar_ts}"):
                continue

            atr = float(bar["atr14"])
            entry_price = float(bar["close"])
            sl_dist = 1.5 * atr
            sl_price = entry_price - sl_dist if side == "buy" else entry_price + sl_dist
            tp_price = entry_price + 2.0 * atr if side == "buy" else entry_price - 2.0 * atr

            equity = self._get_equity()
            cv = self._get_contract_value(sym)
            risk_amount = equity * (settings.RISK_PER_TRADE_PCT / 100.0)
            size = max(1, int(round(risk_amount / (sl_dist * cv))))

            signal_info = {
                "bar_timestamp": bar_ts,
                "symbol": sym,
                "side": side,
                "entry_price": round(entry_price, 4),
                "sl_price": round(sl_price, 4),
                "tp_price": round(tp_price, 4),
                "size": size,
                "paper_mode": settings.PAPER_MODE,
            }
            self.last_signal = signal_info
            self._record_signal(f"{sym}:{bar_ts}", side, entry_price, sl_price, tp_price, size)

            if settings.PAPER_MODE:
                self.paper_position = signal_info
                with sqlite3.connect(DB_PATH) as conn:
                    conn.execute(
                        """
                        INSERT INTO trades (timestamp_open, symbol, product_id, side, size, entry_price, sl_price, tp_price, status)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                        """,
                        (datetime.now(timezone.utc).isoformat(), sym, self.product_id, side, size, entry_price, sl_price, tp_price),
                    )
                    conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
                logger.info("PAPER ORDER EXECUTED [%s]: %s", sym, signal_info)
            slots_available -= 1
            open_symbols.add(sym)
        return

        equity = self._get_equity()
        risk_amount = equity * (settings.RISK_PER_TRADE_PCT / 100.0)
        # Delta BTCUSD contract size = 1 USD per contract (or 0.001 BTC); round to integer contracts
        size = max(1, int(round(risk_amount / sl_dist)))

        signal_info = {
            "bar_timestamp": bar_ts,
            "side": side,
            "entry_price": round(entry_price, 2),
            "sl_price": round(sl_price, 2),
            "tp_price": round(tp_price, 2),
            "size": size,
            "paper_mode": settings.PAPER_MODE,
        }
        self.last_signal = signal_info
        self._record_signal(bar_ts, side, entry_price, sl_price, tp_price, size)

        if settings.PAPER_MODE:
            self.paper_position = signal_info
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    """
                    INSERT INTO trades (timestamp_open, symbol, product_id, side, size, entry_price, sl_price, tp_price, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                    """,
                    (datetime.now(timezone.utc).isoformat(), sym, self.product_id, side, size, entry_price, sl_price, tp_price),
                )
                conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    balance REAL NOT NULL DEFAULT 10000.0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO paper_account (id, balance, updated_at)
                VALUES (1, ?, ?)
                """,
                (settings.INITIAL_PAPER_BALANCE, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                "UPDATE paper_account SET balance = ?, updated_at = ? WHERE id = 1 AND balance = 10000.0",
                (settings.INITIAL_PAPER_BALANCE, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
            logger.info("PAPER ORDER EXECUTED: %s", signal_info)
        else:
            order_resp = self.client.place_market_entry_with_protection(
                product_id=self.product_id,
                side=side,
                size=size,
                sl_price=sl_price,
                tp_price=tp_price,
                leverage=settings.LEVERAGE,
            )
            fill_price = order_resp.get("fill_price") or entry_price
            with sqlite3.connect(DB_PATH) as conn:
                conn.execute(
                    """
                    INSERT INTO trades (timestamp_open, symbol, product_id, side, size, entry_price, sl_price, tp_price, sl_order_id, tp_order_id, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
                    """,
                    (
                        datetime.now(timezone.utc).isoformat(),
                        sym,
                        self.product_id,
                        side,
                        size,
                        fill_price,
                        sl_price,
                        tp_price,
                        order_resp.get("sl_order_id"),
                        order_resp.get("tp_order_id"),
                    ),
                )
                conn.execute(
                """
                CREATE TABLE IF NOT EXISTS paper_account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    balance REAL NOT NULL DEFAULT 10000.0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO paper_account (id, balance, updated_at)
                VALUES (1, ?, ?)
                """,
                (settings.INITIAL_PAPER_BALANCE, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                "UPDATE paper_account SET balance = ?, updated_at = ? WHERE id = 1 AND balance = 10000.0",
                (settings.INITIAL_PAPER_BALANCE, datetime.now(timezone.utc).isoformat()),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ist TEXT NOT NULL,
                    bar_timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    signal TEXT NOT NULL,
                    close_price REAL NOT NULL,
                    ema_200 REAL NOT NULL,
                    adx_14 REAL NOT NULL,
                    suggested_sl REAL,
                    suggested_tp REAL,
                    status_reason TEXT,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(symbol, bar_timestamp)
                )
                """
            )
            conn.commit()
            logger.info("LIVE ORDER EXECUTED: %s | resp=%s", signal_info, order_resp)

    @staticmethod
    def _candles_to_df(rows: list) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        if "time" in df.columns:
            df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        elif "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col].astype(float)
        if "volume" not in df.columns:
            df["volume"] = 0.0
        return df.sort_values("timestamp").reset_index(drop=True)

    def get_status(self) -> Dict[str, Any]:
        backtest_summary = {}
        if os.path.exists(BACKTEST_SUMMARY_PATH):
            with open(BACKTEST_SUMMARY_PATH, "r", encoding="utf-8") as f:
                backtest_summary = json.load(f)

        try:
            balance = self._get_equity()
        except Exception:
            balance = None

        try:
            open_pos = self._has_open_position()
        except Exception:
            open_pos = None

        return {
            "symbol": settings.SYMBOL,
            "timeframe": settings.TIMEFRAME,
            "paper_mode": settings.PAPER_MODE,
            "is_running": self.is_running,
            "is_paused": self.is_paused,
            "balance": balance,
            "open_position": open_pos,
            "last_signal": self.last_signal,
            "signal_diagnostics": self.signal_diagnostics,
            "scanner_diagnostics": self.scanner_diagnostics,
            "backtest_summary": backtest_summary,
        }

