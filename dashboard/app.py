"""
RU Liquidity Sentinel — Main Dashboard Page.
Run: streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from aggregation.lsi import get_latest_snapshot, load_lsi
from config import LSI_GREEN_MAX, LSI_YELLOW_MAX, STRESS_EPISODES
from llm.commentary import generate_commentary

st.set_page_config(
    page_title="RU Liquidity Sentinel",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Helpers ───────────────────────────────────────────────────────────────────

STATUS_COLOR = {"ЗЕЛЁНЫЙ": "#2ecc71", "ЖЁЛТЫЙ": "#f39c12", "КРАСНЫЙ": "#e74c3c"}
STATUS_EMOJI = {"ЗЕЛЁНЫЙ": "🟢", "ЖЁЛТЫЙ": "🟡", "КРАСНЫЙ": "🔴"}
STATUS_LABEL = {
    "ЗЕЛЁНЫЙ": "Норма — рынок функционирует штатно",
    "ЖЁЛТЫЙ": "Повышенное внимание — наблюдаются признаки стресса",
    "КРАСНЫЙ": "Стресс — требуется немедленная реакция",
}


def _lsi_file_mtime() -> float:
    """Return modification time of lsi.csv — used as cache key."""
    from config import PROCESSED_DIR
    p = PROCESSED_DIR / "lsi.csv"
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data
def _load(mtime: float):  # mtime as arg invalidates cache when file changes
    return load_lsi()


def _lsi_color_zone(val: float) -> str:
    if val <= LSI_GREEN_MAX:
        return STATUS_COLOR["ЗЕЛЁНЫЙ"]
    if val <= LSI_YELLOW_MAX:
        return STATUS_COLOR["ЖЁЛТЫЙ"]
    return STATUS_COLOR["КРАСНЫЙ"]


def lsi_gauge(lsi_val: float, status: str) -> go.Figure:
    color = _lsi_color_zone(lsi_val)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=lsi_val,
        title={"text": "Liquidity Stress Index", "font": {"size": 20}},
        number={"font": {"size": 48, "color": color}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.3},
            "steps": [
                {"range": [0, LSI_GREEN_MAX], "color": "#d5f5e3"},
                {"range": [LSI_GREEN_MAX, LSI_YELLOW_MAX], "color": "#fdebd0"},
                {"range": [LSI_YELLOW_MAX, 100], "color": "#fadbd8"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 2},
                "thickness": 0.75,
                "value": lsi_val,
            },
        },
    ))
    fig.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
    return fig


def lsi_history_chart(df: pd.DataFrame, lookback_days: int = 365) -> go.Figure:
    df_plot = df.tail(lookback_days).copy()
    fig = go.Figure()

    # Shaded zones
    for y0, y1, color, label in [
        (0, LSI_GREEN_MAX, "rgba(46,204,113,0.08)", "Норма"),
        (LSI_GREEN_MAX, LSI_YELLOW_MAX, "rgba(243,156,18,0.08)", "Внимание"),
        (LSI_YELLOW_MAX, 100, "rgba(231,76,60,0.08)", "Стресс"),
    ]:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=color, line_width=0, annotation_text=label,
                      annotation_position="right")

    # Stress episodes markers
    for s_str, e_str, name in STRESS_EPISODES:
        s, e = pd.Timestamp(s_str), pd.Timestamp(e_str)
        if s >= df_plot.index.min() and e <= df_plot.index.max():
            fig.add_vrect(x0=s, x1=e, fillcolor="rgba(231,76,60,0.1)", line_width=0,
                          annotation_text=name.split(" ")[0], annotation_position="top left",
                          annotation_font_size=10)

    # LSI line
    fig.add_trace(go.Scatter(
        x=df_plot.index, y=df_plot["LSI"],
        mode="lines", name="LSI",
        line=dict(width=2, color="#2c3e50"),
        fill="tozeroy", fillcolor="rgba(44,62,80,0.05)",
    ))

    # Threshold lines
    fig.add_hline(y=LSI_GREEN_MAX, line_dash="dot", line_color=STATUS_COLOR["ЖЁЛТЫЙ"],
                  annotation_text="40", annotation_position="right")
    fig.add_hline(y=LSI_YELLOW_MAX, line_dash="dot", line_color=STATUS_COLOR["КРАСНЫЙ"],
                  annotation_text="70", annotation_position="right")

    fig.update_layout(
        title="История индекса стресса ликвидности (LSI)",
        xaxis_title="Дата", yaxis_title="Индекс стресса (0–100)",
        yaxis=dict(range=[0, 100]),
        height=380, margin=dict(t=50, b=30, l=40, r=60),
        showlegend=False, hovermode="x unified",
    )
    return fig


def module_contrib_chart(snapshot: dict) -> go.Figure:
    modules = ["M1", "M2", "M3", "M4", "M5"]
    labels = [
        "M1\nРезервы", "M2\nРепо ЦБ", "M3\nОФЗ",
        "M4\nНалоги", "M5\nКазначейство",
    ]
    values = [snapshot.get(f"{m}_contrib_pct", 0) for m in modules]
    colors = [STATUS_COLOR["КРАСНЫЙ"] if v > 30 else STATUS_COLOR["ЖЁЛТЫЙ"] if v > 15
              else STATUS_COLOR["ЗЕЛЁНЫЙ"] for v in values]

    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=[f"{v:.0f}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title="Вклад факторов в индекс стресса",
        yaxis_title="Доля влияния, %", yaxis=dict(range=[0, 70]),
        height=300, margin=dict(t=50, b=30, l=40, r=20),
        showlegend=False,
    )
    return fig


def active_flags_block(snapshot: dict):
    flag_info = {
        "Flag_EndOfPeriod": ("Конец периода усреднения резервов — повышенный спрос на ликвидность", "warning"),
        "Flag_Demand": ("Ажиотажный спрос на репо — покрытие > 2.0×", "error"),
        "Flag_Nedospros": ("Низкий спрос на ОФЗ — покрытие < 1.2×", "error"),
        "Flag_Perespros": ("Высокий спрос на ОФЗ — покрытие > 2.0×", "info"),
        "Tax_Week_Flag": ("Налоговая неделя — ожидается отток средств клиентов", "warning"),
        "End_of_Month_Flag": ("Конец месяца — сезонное давление на ликвидность", "info"),
        "End_of_Quarter_Flag": ("Конец квартала — повышенное давление на ликвидность", "warning"),
        "Flag_Budget_Drain": ("Бюджетный отток — ЕКС снизился более чем на 300 млрд/нед", "error"),
    }
    active = {k: v for k, v in flag_info.items() if snapshot.get(k, 0) == 1}
    if not active:
        st.success("Активных флагов нет")
    else:
        for key, (label, severity) in active.items():
            if severity == "error":
                st.error(f"🚨 {label}")
            elif severity == "warning":
                st.warning(f"⚠️ {label}")
            else:
                st.info(f"ℹ️ {label}")


# ── Main layout ───────────────────────────────────────────────────────────────

def main():
    st.title("📊 RU Liquidity Sentinel")
    st.caption("Система раннего предупреждения стресса ликвидности рублёвого денежного рынка · ПСБ Казначейство")

    df = _load(_lsi_file_mtime())

    if df.empty:
        st.error("Данные не найдены. Запустите: `python pipeline.py --init`")
        st.stop()

    snapshot = get_latest_snapshot(df)
    lsi_val = float(snapshot.get("LSI", 0))
    status = snapshot.get("status", "ЗЕЛЁНЫЙ")
    last_date = df.index[-1].strftime("%d.%m.%Y")

    # ── Top row: gauge + status + flags ───────────────────────────────────────
    col_gauge, col_status, col_flags = st.columns([1.2, 1.5, 1.3])

    with col_gauge:
        st.plotly_chart(lsi_gauge(lsi_val, status), use_container_width=True)
        st.caption(f"Данные на: **{last_date}**")

        # Historical context — helps when current LSI is near 0
        lsi_series = df["LSI"]
        lsi_max = lsi_series.max()
        lsi_max_date = lsi_series.idxmax()
        cutoff = lsi_series.index.max() - pd.Timedelta(days=30)
        lsi_30d = lsi_series[lsi_series.index >= cutoff].max() if len(lsi_series) > 0 else 0

        st.markdown(
            f"<div style='font-size:12px; color:#666; margin-top:-8px;'>"
            f"Макс. за всё время: <b style='color:#e74c3c'>{lsi_max:.0f}</b> "
            f"({lsi_max_date.strftime('%d.%m.%Y')})<br>"
            f"Макс. за 30 дней: <b>{lsi_30d:.0f}</b>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col_status:
        color = STATUS_COLOR[status]
        emoji = STATUS_EMOJI[status]
        st.markdown(f"""
        <div style='background:{color}22; border-left:4px solid {color};
                    padding:16px; border-radius:8px; margin-top:20px;'>
            <h2 style='color:{color}; margin:0'>{emoji} {status}</h2>
            <p style='margin:8px 0 0 0; color:#555'>{STATUS_LABEL[status]}</p>
        </div>
        """, unsafe_allow_html=True)

        # Key metrics
        st.markdown("---")
        m1, m2 = st.columns(2)
        m1.metric("Ставка RUONIA", f"{snapshot.get('ruonia_raw', 0):.2f}%",
                  help="Индикатор межбанковского рынка overnight")
        m2.metric("Покрытие репо ЦБ", f"{snapshot.get('cover_ratio_raw', 0):.2f}×",
                  help="Спрос / предложение на аукционах репо. Норма < 2.0")
        m3, m4 = st.columns(2)
        m3.metric("Покрытие ОФЗ", f"{snapshot.get('cover_ratio_raw_ofz', 0):.2f}×",
                  help="Спрос / предложение на аукционах Минфина. Норма > 1.2")
        m4.metric("Изм. ЕКС за нед.", f"{snapshot.get('delta_weekly', 0):+.0f} млрд",
                  help="Приток (+) или отток (−) через казначейский счёт")

    with col_flags:
        st.markdown("**Активные сигналы**")
        active_flags_block(snapshot)

    # ── History chart ──────────────────────────────────────────────────────────
    st.markdown("---")
    col_slider, col_hint = st.columns([2, 1])
    with col_slider:
        lookback_options = {
            "3 месяца": 63, "6 месяцев": 126, "1 год": 252,
            "2 года": 504, "Всё время": len(df),
        }
        lookback_label = st.select_slider(
            "Глубина истории на графике",
            options=list(lookback_options.keys()), value="1 год",
        )
    with col_hint:
        st.info("Спидометр и метрики выше всегда показывают **текущее** состояние рынка независимо от выбранного периода.", icon="ℹ️")
    lookback_days = lookback_options[lookback_label]
    st.plotly_chart(lsi_history_chart(df, lookback_days), use_container_width=True)

    # ── Module contributions ────────────────────────────────────────────────────
    col_contrib, col_llm = st.columns([1, 1.2])

    with col_contrib:
        st.plotly_chart(module_contrib_chart(snapshot), use_container_width=True)

    with col_llm:
        st.markdown("**🤖 Аналитический комментарий**")
        if "commentary" not in st.session_state:
            with st.spinner("Генерирую комментарий..."):
                st.session_state["commentary"] = generate_commentary(snapshot)

        st.markdown(st.session_state["commentary"])
        if st.button("Обновить комментарий"):
            with st.spinner("Обновляю..."):
                st.session_state["commentary"] = generate_commentary(snapshot)
            st.rerun()

    with st.sidebar:
        # ── Data sources status ───────────────────────────────────────────────
        st.markdown("### Источники данных")
        st.caption("🟢 реальные · 🟡 синтетика · M4 всегда детерминирован")
        from utils.data_status import load_all as _load_status
        _status = _load_status()
        _module_labels = {
            "M1": "Резервы ЦБ",
            "M2": "Репо ЦБ",
            "M3": "ОФЗ Минфин",
            "M4": "Налог. календарь",
            "M5": "Ликвидность ЦБ",
        }
        for mod, label in _module_labels.items():
            info = _status.get(mod)
            if info is None:
                st.markdown(f"⬜ **{mod}** {label}")
            elif info["real"]:
                rec = f" · {info['records']:,} зап." if info.get("records") else ""
                st.markdown(
                    f"🟢 **{mod}** {label}  \n"
                    f"<span style='color:#888;font-size:11px'>{info['source']}{rec}</span>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"🟡 **{mod}** {label}  \n"
                    f"<span style='color:#888;font-size:11px'>{info['source']}</span>",
                    unsafe_allow_html=True,
                )

        st.markdown("---")
        st.markdown("### Пороги LSI")
        st.markdown(f"🟢 **0–{LSI_GREEN_MAX}**: Норма")
        st.markdown(f"🟡 **{LSI_GREEN_MAX}–{LSI_YELLOW_MAX}**: Внимание")
        st.markdown(f"🔴 **{LSI_YELLOW_MAX}–100**: Стресс")

        st.markdown("---")

        # Показываем результат предыдущего обновления (сохранён в session_state)
        _upd = st.session_state.pop("_update_result", None)
        if _upd == "ok":
            st.success("✅ Данные успешно обновлены")
        elif _upd:
            st.error(f"❌ Ошибка обновления:\n\n{_upd}")

        if st.button("🔄 Обновить данные", use_container_width=True):
            placeholder = st.empty()
            placeholder.info("⏳ Загружаю данные из ЦБ РФ, Минфина...")
            try:
                from aggregation.lsi import run_pipeline
                run_pipeline(force_synthetic=False, retrain=True)
                _load.clear()
                st.session_state.pop("commentary", None)
                st.session_state["_update_result"] = "ok"
            except Exception as e:
                st.session_state["_update_result"] = str(e)
            placeholder.empty()
            st.rerun()

        last = df.index[-1].strftime("%d.%m.%Y") if not df.empty else "—"
        st.caption(f"Последнее обновление данных: **{last}**")


# ── Navigation (русские названия в боковой панели) ────────────────────────────
pg = st.navigation([
    st.Page(main, title="Главная", icon="📊", default=True),
    st.Page("pages/1_Modules.py", title="Модули", icon="📡"),
    st.Page("pages/2_Backtest.py", title="Бэктест", icon="📈"),
    st.Page("pages/3_Analyst.py", title="Аналитик", icon="🤖"),
])
pg.run()
