"""Analyst chat page — RAG-based Q&A about liquidity data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import streamlit as st
from aggregation.lsi import load_lsi
from llm.chat import AnalystChat

st.title("🤖 Аналитик — чат по данным ликвидности")

st.markdown("""
Интерактивный чат для анализа данных системы RU Liquidity Sentinel.
Задавайте вопросы о периодах стресса, сигналах модулей и прогнозах.

**Примеры вопросов:**
- Что происходило с ликвидностью в феврале 2022?
- Покажи периоды максимального стресса за последний год
- Почему в декабре 2014 вырос LSI?
- Как ведёт себя RUONIA в конце квартала?
""")


@st.cache_resource
def _init_chat():
    df = load_lsi()
    return AnalystChat(df)


chat = _init_chat()

# Chat history display
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
if prompt := st.chat_input("Задайте вопрос о ликвидности..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Анализирую данные..."):
            answer = chat.ask(prompt)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

# Sidebar controls
with st.sidebar:
    st.markdown("### Управление чатом")
    if st.button("Очистить историю"):
        st.session_state.messages = []
        chat.reset()
        st.rerun()

    st.markdown("---")
    st.markdown("### Режим работы")
    if st.session_state.get("openai_key") or __import__("config").OPENAI_API_KEY:
        st.success("OpenAI API подключён")
    elif __import__("config").GIGACHAT_TOKEN:
        st.success("GigaChat API подключён")
    else:
        st.info("Rule-based режим (без LLM API)")
        st.markdown("Укажите `OPENAI_API_KEY` или `GIGACHAT_TOKEN` в `.env` для полноценного LLM-режима.")

    st.markdown("---")
    st.markdown("### Данные в базе")
    df_info = load_lsi()
    if not df_info.empty:
        st.markdown(f"- Период: **{df_info.index.min().strftime('%d.%m.%Y')}** — **{df_info.index.max().strftime('%d.%m.%Y')}**")
        st.markdown(f"- Торговых дней: **{len(df_info):,}**")
        high_stress = int((df_info["LSI"] >= 70).sum())
        st.markdown(f"- Дней стресса (LSI≥70): **{high_stress}**")
