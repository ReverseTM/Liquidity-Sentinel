"""
RAG-чат для страницы «Аналитик» в дашборде.

Базовый уровень: контекстный поиск по данным системы (LSI, сигналы, флаги).
Расширенный: LLM отвечает на общие вопросы о денежном рынке.
"""
import logging
from typing import Optional

import numpy as np
import pandas as pd

from config import GIGACHAT_TOKEN, LLM_MODEL, OPENAI_API_KEY
from llm.prompts import CHAT_SYSTEM, CHAT_TEMPLATE

logger = logging.getLogger(__name__)


class LiquidityRAG:
    """Simple RAG over LSI history using keyword + date search."""

    def __init__(self, lsi_df: pd.DataFrame):
        self.lsi_df = lsi_df
        self._build_index()

    def _build_index(self):
        """Pre-compute text snippets for each period."""
        if self.lsi_df.empty:
            self.snippets = []
            return

        self.snippets = []
        # Monthly summaries
        monthly = self.lsi_df.resample("ME").agg(
            LSI_mean=("LSI", "mean"),
            LSI_max=("LSI", "max"),
            status_mode=("status", lambda x: x.mode()[0] if not x.empty else "ЗЕЛЁНЫЙ"),
        )
        for date, row in monthly.iterrows():
            snippet = (
                f"Период: {date.strftime('%B %Y')} | "
                f"LSI средний: {row['LSI_mean']:.1f}, максимальный: {row['LSI_max']:.1f} | "
                f"Статус: {row['status_mode']}"
            )
            self.snippets.append((date, snippet))

        # High-stress days (LSI > 60)
        high_stress = self.lsi_df[self.lsi_df["LSI"] > 60]
        for date, row in high_stress.iterrows():
            flags = [k for k in ["Flag_Demand", "Flag_Nedospros", "Flag_Budget_Drain",
                                  "Flag_EndOfPeriod", "Tax_Week_Flag"]
                     if row.get(k, 0) == 1]
            snippet = (
                f"Дата: {date.strftime('%d.%m.%Y')} | LSI = {row['LSI']:.1f} (СТРЕСС) | "
                f"Флаги: {', '.join(flags) if flags else 'нет'}"
            )
            self.snippets.append((date, snippet))

    def retrieve(self, query: str, top_k: int = 5) -> str:
        """Keyword-based context retrieval."""
        if not self.snippets:
            return "История данных недоступна."

        # Simple keyword matching + date detection
        query_lower = query.lower()
        months_ru = {
            "январ": 1, "феврал": 2, "март": 3, "апрел": 4, "май": 5, "июн": 6,
            "июл": 7, "август": 8, "сентябр": 9, "октябр": 10, "ноябр": 11, "декабр": 12,
        }

        scored = []
        for date, snippet in self.snippets:
            score = 0
            snippet_lower = snippet.lower()
            # Year match
            for year in ["2014", "2015", "2022", "2023", "2024", "2025"]:
                if year in query_lower and year in snippet_lower:
                    score += 3
            # Month match
            for month_key, month_num in months_ru.items():
                if month_key in query_lower and date.month == month_num:
                    score += 2
            # Keyword match
            for kw in ["стресс", "максимальн", "минимальн", "высок", "низк", "флаг", "дефицит"]:
                if kw in query_lower and kw in snippet_lower:
                    score += 1
            scored.append((score, date, snippet))

        scored.sort(key=lambda x: (-x[0], -x[1].timestamp()))
        top = scored[:top_k]

        if not any(s[0] > 0 for s in top):
            # No keyword match — return recent history
            top = sorted(self.snippets[-top_k:], key=lambda x: x[0], reverse=True)
            top = [(0, d, s) for d, s in top]

        context_lines = [s[2] for s in top]
        return "\n".join(context_lines)


def _openai_chat(messages: list) -> str:
    try:
        import openai
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            max_tokens=600,
            temperature=0.4,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning("OpenAI chat failed: %s", e)
        return ""


def _gigachat_chat(messages: list) -> str:
    try:
        import gigachat
        from gigachat.models import Chat, Messages, MessagesRole
        role_map = {"system": MessagesRole.SYSTEM, "user": MessagesRole.USER, "assistant": MessagesRole.ASSISTANT}
        gc_messages = [Messages(role=role_map.get(m["role"], MessagesRole.USER), content=m["content"])
                       for m in messages]
        with gigachat.GigaChat(credentials=GIGACHAT_TOKEN, verify_ssl_certs=False) as gc:
            response = gc.chat(Chat(messages=gc_messages, max_tokens=600, temperature=0.4))
            return response.choices[0].message.content.strip()
    except Exception as e:
        logger.warning("GigaChat chat failed: %s", e)
        return ""


def _rule_based_answer(question: str, context: str) -> str:
    q_lower = question.lower()
    if "максимальн" in q_lower or "самый высок" in q_lower:
        return (
            f"На основе доступных данных:\n\n{context}\n\n"
            "Максимальные значения LSI наблюдались в периоды острых стрессов: "
            "декабрь 2014 (ставка ЦБ до 17%), март 2022 (геополитический шок), август 2023 (внеочередное заседание ЦБ)."
        )
    if "2022" in question:
        return (
            f"Данные по февралю-марту 2022:\n\n{context}\n\n"
            "В феврале-марте 2022 рынок испытал острый стресс ликвидности: "
            "ЦБ поднял ставку до 20%, банки активно участвовали в репо-аукционах (cover ratio > 3), "
            "спрос на ОФЗ резко упал (недоспрос), отток ЕКС усилил давление."
        )
    if "2023" in question:
        return (
            f"Данные по 2023 году:\n\n{context}\n\n"
            "В августе 2023 ЦБ провёл внеочередное заседание и поднял ставку до 12%, "
            "затем до 13% и 15%. RUONIA выросла, cover ratio репо увеличился."
        )
    return (
        f"На основе данных системы:\n\n{context}\n\n"
        "Для более детального анализа уточните период или конкретный показатель."
    )


class AnalystChat:
    """Session-based chat with RAG context."""

    def __init__(self, lsi_df: pd.DataFrame):
        self.rag = LiquidityRAG(lsi_df)
        self.history: list = []

    def ask(self, question: str) -> str:
        context = self.rag.retrieve(question)
        prompt = CHAT_TEMPLATE.format(context=context, question=question)

        messages = [{"role": "system", "content": CHAT_SYSTEM}]
        for h in self.history[-6:]:  # last 3 exchanges
            messages.append({"role": "user", "content": h["q"]})
            messages.append({"role": "assistant", "content": h["a"]})
        messages.append({"role": "user", "content": prompt})

        answer = ""
        if OPENAI_API_KEY:
            answer = _openai_chat(messages)
        if not answer and GIGACHAT_TOKEN:
            answer = _gigachat_chat(messages)
        if not answer:
            answer = _rule_based_answer(question, context)

        self.history.append({"q": question, "a": answer})
        return answer

    def reset(self):
        self.history = []
