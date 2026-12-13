import os
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()


def _parse_bool(value: str, default: bool = True) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


class Settings(BaseModel):
    DELTA_API_KEY: str = os.getenv("DELTA_API_KEY", "")
    DELTA_API_SECRET: str = os.getenv("DELTA_API_SECRET", "")
    BASE_URL: str = os.getenv("BASE_URL", "https://cdn-ind.testnet.deltaex.org")
    SYMBOL: str = os.getenv("SYMBOL", "BTCUSD")
    TIMEFRAME: str = os.getenv("TIMEFRAME", "15m")
    RISK_PER_TRADE_PCT: float = float(os.getenv("RISK_PER_TRADE_PCT", "1.0"))
    LEVERAGE: int = int(os.getenv("LEVERAGE", "2"))
    DEFAULT_LEVERAGE: int = int(os.getenv("DEFAULT_LEVERAGE", "25"))
    USDT_TO_INR: float = float(os.getenv("USDT_TO_INR", "92.35"))
    INITIAL_PAPER_BALANCE: float = float(os.getenv("INITIAL_PAPER_BALANCE", "100.0"))
    PAPER_MODE: bool = _parse_bool(os.getenv("PAPER_MODE", "True"), default=True)


settings = Settings()

