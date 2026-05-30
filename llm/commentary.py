"""
LLM автокомментарий — генерируется при каждом пересчёте LSI.

Поддерживаемые бэкенды (в порядке приоритета):
  1. OpenAI API (OPENAI_API_KEY)
  2. GigaChat API (GIGACHAT_TOKEN)
  3. Rule-based fallback (без API)
"""
import logging
from datetime import datetime, timedelta

import pandas as pd

from config import GIGACHAT_TOKEN, LLM_MODEL, OPENAI_API_KEY
from llm.prompts import AUTO_COMMENTARY_SYSTEM, AUTO_COMMENTARY_TEMPLATE
from utils.calendar_utils import build_tax_calendar

logger = logging.getLogger(__name__)


def _get_active_flags(snapshot: dict) -> str:
    flag_names = {
        "Flag_EndOfPeriod": "Конец периода усреднения",
        "Flag_Demand": "Переспрос репо (cover>2)",
        "Flag_Nedospros": "Недоспрос ОФЗ (cover<1.2)",
        "Flag_Perespros": "Переспрос ОФЗ (cover>2)",
        "Tax_Week_Flag": "Налоговая неделя",
        "End_of_Month_Flag": "Конец месяца",
        "End_of_Quarter_Flag": "Конец квартала",
        "Flag_Budget_Drain": "Бюджетный дренаж",
    }
    active = [name for key, name in flag_names.items() if snapshot.get(key, 0) == 1]
    return ", ".join(active) if active else "нет активных флагов"


def _get_upcoming_tax_dates(days_ahead: int = 14) -> str:
    today = datetime.today()
    future = today + timedelta(days=days_ahead)
    tax_dates = build_tax_calendar(today.strftime("%Y-%m-%d"), future.strftime("%Y-%m-%d"))
    if len(tax_dates) == 0:
        return "нет в ближайшие 2 недели"
    return ", ".join(d.strftime("%d.%m") for d in tax_dates[:3])


def _build_prompt(snapshot: dict) -> str:
    lsi = snapshot.get("LSI", 0)
    status = snapshot.get("status", "НЕИЗВЕСТНО")

    def pct(key: str) -> float:
        return snapshot.get(f"{key}_contrib_pct", 0)

    return AUTO_COMMENTARY_TEMPLATE.format(
        lsi_value=lsi,
        status=status,
        m1_contrib=pct("M1"),
        m2_contrib=pct("M2"),
        m3_contrib=pct("M3"),
        m4_contrib=pct("M4"),
        m5_contrib=pct("M5"),
        spread_raw=snapshot.get("spread_raw", 0),
        cover_repo=snapshot.get("cover_ratio_raw", 1.2),
        cover_ofz=snapshot.get("cover_ratio_raw_ofz", 1.5),
        seasonal=snapshot.get("Seasonal_Factor", 1.0),
        eks_delta=snapshot.get("delta_weekly", 0),
        active_flags=_get_active_flags(snapshot),
        upcoming_tax=_get_upcoming_tax_dates(),
    )


def _openai_generate(prompt: str) -> str:
    try:
        import openai
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": AUTO_COMMENTARY_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            max_tokens=400,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning("OpenAI generation failed: %s", e)
        return ""


def _gigachat_generate(prompt: str) -> str:
    try:
        import gigachat
        from gigachat.models import Chat, Messages, MessagesRole
        with gigachat.GigaChat(credentials=GIGACHAT_TOKEN, verify_ssl_certs=False) as gc:
            response = gc.chat(Chat(
                messages=[
                    Messages(role=MessagesRole.SYSTEM, content=AUTO_COMMENTARY_SYSTEM),
                    Messages(role=MessagesRole.USER, content=prompt),
                ],
                max_tokens=400,
                temperature=0.3,
            ))
            return response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning("GigaChat generation failed: %s", e)
        return ""


def _rule_based_commentary(snapshot: dict) -> str:
    lsi = snapshot.get("LSI", 0)
    status = snapshot.get("status", "ЗЕЛЁНЫЙ")

    # Find top contributing module
    contribs = {
        "M1 (резервы)": snapshot.get("M1_contrib_pct", 0),
        "M2 (репо ЦБ)": snapshot.get("M2_contrib_pct", 0),
        "M3 (ОФЗ)": snapshot.get("M3_contrib_pct", 0),
        "M4 (налоги)": snapshot.get("M4_contrib_pct", 0),
        "M5 (казначейство)": snapshot.get("M5_contrib_pct", 0),
    }
    top_module = max(contribs, key=contribs.get)
    top_pct = contribs[top_module]

    active_flags = _get_active_flags(snapshot)
    upcoming = _get_upcoming_tax_dates()

    if status == "ЗЕЛЁНЫЙ":
        block1 = (
            f"**Что происходит**: Рынок функционирует в штатном режиме — LSI составляет {lsi:.1f}. "
            f"Наибольший вклад вносит {top_module} ({top_pct:.0f}%), однако его сигналы находятся "
            f"в пределах нормы. Активные флаги: {active_flags}."
        )
        block2 = (
            f"**Чего ожидать**: В ближайшие 2 недели давление на ликвидность оценивается как низкое. "
            f"Ближайшие налоговые даты: {upcoming}."
        )
    elif status == "ЖЁЛТЫЙ":
        block1 = (
            f"**Что происходит**: Наблюдается умеренное напряжение ликвидности — LSI = {lsi:.1f}. "
            f"Ключевой фактор давления: {top_module} (вклад {top_pct:.0f}%). "
            f"Зафиксированы сигналы: {active_flags}."
        )
        block2 = (
            f"**Чего ожидать**: Рекомендуется повышенное внимание. "
            f"При сохранении текущих тенденций и с учётом налоговых дат ({upcoming}) "
            f"возможно дальнейшее нарастание напряжения."
        )
    else:  # КРАСНЫЙ
        block1 = (
            f"**Что происходит**: Фиксируется острый стресс ликвидности — LSI = {lsi:.1f}. "
            f"Доминирующий фактор: {top_module} ({top_pct:.0f}%). "
            f"Активные сигналы тревоги: {active_flags}."
        )
        block2 = (
            f"**Чего ожидать**: Требуется немедленная реакция. "
            f"Ближайшие налоговые даты ({upcoming}) способны усилить давление. "
            f"Рекомендуется мониторинг аукционов репо и ОФЗ в режиме реального времени."
        )

    return f"{block1}\n\n{block2}"


def generate_commentary(snapshot: dict) -> str:
    """Generate auto-commentary for current LSI snapshot."""
    if not snapshot:
        return "Данные для комментария недоступны."

    prompt = _build_prompt(snapshot)

    # Try LLM APIs in order
    text = ""
    if OPENAI_API_KEY:
        text = _openai_generate(prompt)
    if not text and GIGACHAT_TOKEN:
        text = _gigachat_generate(prompt)
    if not text:
        text = _rule_based_commentary(snapshot)

    return text
