"""Central configuration for RU Liquidity Sentinel."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

for d in [RAW_DIR / m for m in ["m1", "m2", "m3", "m4", "m5"]] + [PROCESSED_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── MAD normalization ────────────────────────────────────────────────────────
MAD_WINDOW_YEARS = 3
MAD_MIN_WINDOW_DAYS = 252

# ── LSI thresholds ───────────────────────────────────────────────────────────
LSI_GREEN_MAX = 40
LSI_YELLOW_MAX = 70

# ── Signal thresholds ────────────────────────────────────────────────────────
REPO_COVER_DEMAND_THRESHOLD = 2.0
OFZ_COVER_NEDOSPROS = 1.2
OFZ_COVER_PERESPROS = 2.0
BUDGET_DRAIN_BLN = 300          # млрд руб/нед
END_OF_PERIOD_DAYS = 5          # последние N дней периода усреднения резервов
TAX_WEEK_WINDOW_DAYS = 7
SEASONAL_FACTOR_MIN = 1.0
SEASONAL_FACTOR_MAX = 1.4
TAX_WEEK_WEIGHT_REDUCTION = 0.7

# ── Data sources ─────────────────────────────────────────────────────────────
CBR_RESERVES_URL = "https://www.cbr.ru/vfs/hd_base/RReserves/required_reserves_table.xlsx"
CBR_RESERVES_PAGE = "https://www.cbr.ru/hd_base/RReserves/"
CBR_RUONIA_URL = "https://www.cbr.ru/hd_base/ruonia/"
CBR_REPO_URL = "https://www.cbr.ru/hd_base/repo/"
CBR_KEYRATE_URL = "https://www.cbr.ru/hd_base/keyrate/"
CBR_BLIQUIDITY_URL = "https://www.cbr.ru/hd_base/bliquidity/"
CBR_TREASURY_SORS_URL = "https://www.cbr.ru/statistics/bank_sector/sors/"
MINFIN_OFZ_URL = "https://minfin.gov.ru/ru/document?id_4=315131"
FNS_CALENDAR_URL = "https://www.nalog.gov.ru/rn77/calendar/"
ROSKAZNA_URL = "https://roskazna.gov.ru/finansovye-operacii/razmeshchenie-sredstv-edinogo-kaznachejskogo-scheta/razmeshchenie-sredstv-edinogo-kaznachejskogo-scheta-na-bankovskih-depozitah"

# ── Stress episodes for backtest & labeling ───────────────────────────────────
STRESS_EPISODES = [
    ("2014-11-01", "2015-02-28", "Санкционный кризис 2014"),
    ("2022-02-21", "2022-04-30", "Геополитический стресс 2022"),
    ("2023-07-15", "2023-10-15", "Валютный/процентный стресс 2023"),
]

# ── LLM ──────────────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GIGACHAT_TOKEN = os.getenv("GIGACHAT_TOKEN", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# ── Misc ─────────────────────────────────────────────────────────────────────
HTTP_TIMEOUT = 30
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; RU-Liquidity-Sentinel/1.0)"
}
RANDOM_SEED = 42
DATA_START = "2014-01-01"
