"""Track and persist real vs synthetic data status for each module."""
import json
from datetime import datetime
from pathlib import Path

from config import PROCESSED_DIR

STATUS_FILE = PROCESSED_DIR / "data_status.json"


def save_status(module: str, is_real, source: str = "", records: int = 0) -> None:
    status = load_all()
    status[module] = {
        "real": bool(is_real),
        "source": source,
        "records": records,
        "updated_at": datetime.now().strftime("%d.%m.%Y %H:%M"),
    }
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2))


def load_all() -> dict:
    if STATUS_FILE.exists():
        try:
            return json.loads(STATUS_FILE.read_text())
        except Exception:
            pass
    return {}
