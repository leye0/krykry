from datetime import date, timedelta
from pathlib import Path

START = date(2025, 12, 3)
END = date(2026, 12, 3)
WARMUP = START - timedelta(days=40)
DATA = Path("data")
SITE = Path("site")
STABLE = {"USDC","USDP","TUSD","FDUSD","DAI","USDS","USDE","USD1","BUSD","EUR","EURI","AEUR","USDD","UST","USTC","USDT","PYUSD","USDSB","USDQ","XUSD","RLUSD"}
def days(start, end):
    while start <= end:
        yield start.isoformat()
        start += timedelta(days=1)
