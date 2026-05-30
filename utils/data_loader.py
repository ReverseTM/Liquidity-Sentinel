"""HTTP data loader with retry and fallback."""
import io
import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from io import StringIO

from config import HTTP_HEADERS, HTTP_TIMEOUT

logger = logging.getLogger(__name__)


def fetch_excel(url: str, cache_path: Optional[Path] = None, **read_kwargs) -> Optional[pd.DataFrame]:
    """Download Excel from URL; return DataFrame or None on failure."""
    if cache_path and cache_path.exists():
        try:
            return pd.read_excel(cache_path, **read_kwargs)
        except Exception as e:
            logger.warning("Cache read failed %s: %s", cache_path, e)

    for attempt in range(3):
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            df = pd.read_excel(io.BytesIO(resp.content), **read_kwargs)
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(cache_path, "wb") as f:
                    f.write(resp.content)
            return df
        except Exception as e:
            logger.warning("Attempt %d failed for %s: %s", attempt + 1, url, e)
            time.sleep(2 ** attempt)
    return None


def fetch_html_tables(url: str, **read_kwargs) -> Optional[list]:
    """Download HTML page and extract tables; return list of DataFrames or None."""
    for attempt in range(3):
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            tables = pd.read_html(StringIO(resp.text), **read_kwargs)
            return tables
        except Exception as e:
            logger.warning("Attempt %d failed for %s: %s", attempt + 1, url, e)
            time.sleep(2 ** attempt)
    return None


def fetch_cbr_json(url: str) -> Optional[dict]:
    """Fetch JSON from CBR API."""
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=HTTP_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning("JSON fetch failed %s: %s", url, e)
        return None


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True)


def load_csv(path: Path) -> Optional[pd.DataFrame]:
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    return None
