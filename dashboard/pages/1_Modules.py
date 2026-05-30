"""Module detail page — M1 through M5 charts and current signals."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from aggregation.lsi import load_lsi

st.title("📡 Детализация модулей")
st.caption("Сигналы стресса по каждому из 5 источников данных")


def _mtime() -> float:
    from config import PROCESSED_DIR
    p = PROCESSED_DIR / "lsi.csv"
    return p.stat().st_mtime if p.exists() else 0.0

@st.cache_data
def _load(mtime: float):
    return load_lsi()


def _tail(df, days=252):
    return df.tail(days)


def _stress_chart(df, col, title, color="#2c3e50"):
    """График σ-отклонения от исторической нормы."""
    fig = go.Figure()
    fig.add_hrect(y0=2, y1=10, fillcolor="rgba(231,76,60,0.07)", line_width=0)
    fig.add_hrect(y0=-10, y1=-2, fillcolor="rgba(231,76,60,0.07)", line_width=0)
    fig.add_trace(go.Scatter(
        x=df.index, y=df[col], mode="lines",
        line=dict(color=color, width=1.5),
        name="Отклонение от нормы",
        hovertemplate="%{x|%d.%m.%Y}: %{y:.2f}σ<extra></extra>",
    ))
    fig.add_hline(y=2, line_dash="dash", line_color="orange",
                  annotation_text="Зона внимания (+2σ)", annotation_position="right")
    fig.add_hline(y=-2, line_dash="dash", line_color="orange")
    fig.add_hline(y=0, line_color="#bdc3c7", line_width=1)
    fig.update_layout(
        title=title, height=220,
        margin=dict(t=40, b=20, l=40, r=100),
        yaxis_title="Отклонение (σ)", xaxis_title="",
        showlegend=False,
    )
    return fig


def _flag_badge(value: int, label_on: str, label_off: str,
                severity: str = "warning") -> None:
    """Display a human-readable flag status."""
    icons = {"error": "🚨", "warning": "⚠️", "ok": "✅", "info": "ℹ️"}
    if value:
        icon = icons.get(severity, "⚠️")
        color = "#e74c3c" if severity == "error" else "#f39c12"
        st.markdown(
            f"<span style='background:{color}22; border:1px solid {color}; "
            f"padding:3px 10px; border-radius:12px; color:{color}; font-size:13px'>"
            f"{icon} {label_on}</span>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<span style='background:#eafaf1; border:1px solid #2ecc71; "
            f"padding:3px 10px; border-radius:12px; color:#27ae60; font-size:13px'>"
            f"✅ {label_off}</span>",
            unsafe_allow_html=True,
        )


df = _load(_mtime())
if df.empty:
    st.error("Нет данных. Запустите `python pipeline.py --init`")
    st.stop()

lookback = st.sidebar.selectbox(
    "Период отображения", ["3 мес.", "6 мес.", "1 год", "2 года", "Всё"], index=2
)
days_map = {"3 мес.": 63, "6 мес.": 126, "1 год": 252, "2 года": 504, "Всё": len(df)}
df_plot = _tail(df, days_map[lookback])

# ── M1 — Усреднение резервов ──────────────────────────────────────────────────
with st.expander("M1 — Усреднение обязательных резервов", expanded=True):
    st.markdown(
        "Банки накапливают буфер корсчетов к концу периода усреднения. "
        "Большой спред + рост RUONIA = рынок испытывает дефицит краткосрочной ликвидности."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Отклонение спреда от нормы",
        f"{df_plot['MAD_score_spread'].iloc[-1]:.2f} σ",
        help="σ-отклонение спреда (корсчета − норматив) от 3-летней медианы",
    )
    c2.metric(
        "Отклонение RUONIA от нормы",
        f"{df_plot['MAD_score_RUONIA'].iloc[-1]:.2f} σ",
        help="σ-отклонение ставки RUONIA от 3-летней медианы",
    )
    c3.metric(
        "RUONIA, % годовых",
        f"{df_plot.get('ruonia_raw', pd.Series([0])).iloc[-1]:.2f}%",
    )
    with c4:
        st.markdown("**Конец периода усреднения**")
        _flag_badge(
            int(df_plot["Flag_EndOfPeriod"].iloc[-1]),
            label_on="Активен — повышенный спрос",
            label_off="Не активен",
            severity="warning",
        )

    col_a, col_b = st.columns(2)
    with col_a:
        if "spread_raw" in df_plot.columns:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_plot.index, y=df_plot["spread_raw"],
                mode="lines", fill="tozeroy",
                line=dict(color="#3498db", width=1.5),
                hovertemplate="%{x|%d.%m.%Y}: %{y:.0f} млрд<extra></extra>",
            ))
            fig.update_layout(
                title="Спред усреднения (корсчета − норматив), млрд руб.",
                height=220, margin=dict(t=40, b=20, l=40, r=20),
                yaxis_title="млрд руб.", xaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)
    with col_b:
        if "ruonia_raw" in df_plot.columns:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_plot.index, y=df_plot["ruonia_raw"],
                mode="lines", line=dict(color="#e74c3c", width=1.5),
                hovertemplate="%{x|%d.%m.%Y}: %{y:.2f}%<extra></extra>",
            ))
            fig.update_layout(
                title="Ставка RUONIA, % годовых",
                height=220, margin=dict(t=40, b=20, l=40, r=20),
                yaxis_title="% годовых", xaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.plotly_chart(
        _stress_chart(df_plot, "MAD_score_spread",
                      "Напряжённость спреда резервов (σ-отклонение от 3-летней нормы)", "#3498db"),
        use_container_width=True,
    )

# ── M2 — Репо ЦБ ─────────────────────────────────────────────────────────────
with st.expander("M2 — Аукционы репо Банка России", expanded=False):
    st.markdown(
        "Когда банки испытывают нехватку ликвидности, они активно участвуют в репо-аукционах. "
        "Спрос вдвое выше предложения (покрытие > 2.0) — классический сигнал стресса."
    )
    c1, c2, c3, c4 = st.columns(4)
    cover_repo = df_plot.get("cover_ratio_raw", pd.Series([0])).iloc[-1]
    c1.metric(
        "Покрытие аукциона (спрос/предл.)",
        f"{cover_repo:.2f}×",
        help="Cover ratio = объём спроса / объём размещения. Норма ≈ 1.0–1.5",
    )
    c2.metric(
        "Отклонение покрытия от нормы",
        f"{df_plot['MAD_score_cover_repo'].iloc[-1]:.2f} σ",
    )
    rate_spread = df_plot.get("rate_spread_raw", pd.Series([0])).iloc[-1]
    c3.metric(
        "Надбавка к ключевой ставке",
        f"{rate_spread:+.2f} п.п.",
        help="Ставка отсечения минус ключевая ставка ЦБ",
    )
    with c4:
        st.markdown("**Ажиотажный спрос на репо**")
        _flag_badge(
            int(df_plot["Flag_Demand"].iloc[-1]),
            label_on="Покрытие > 2.0 — дефицит ликвидности",
            label_off="Спрос в норме",
            severity="error",
        )

    col_a, col_b = st.columns(2)
    with col_a:
        if "cover_ratio_raw" in df_plot.columns:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_plot.index, y=df_plot["cover_ratio_raw"],
                mode="lines", line=dict(color="#9b59b6", width=1.5),
                hovertemplate="%{x|%d.%m.%Y}: %{y:.2f}×<extra></extra>",
            ))
            fig.add_hline(y=2.0, line_dash="dash", line_color="#e74c3c",
                          annotation_text="Критический уровень (2.0×)",
                          annotation_position="right")
            fig.add_hline(y=1.0, line_dash="dot", line_color="#bdc3c7")
            fig.update_layout(
                title="Покрытие репо-аукционов ЦБ (7-дневные), ×",
                height=220, margin=dict(t=40, b=20, l=40, r=120),
                yaxis_title="Покрытие (×)", xaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)
    with col_b:
        if "rate_spread_raw" in df_plot.columns:
            colors = ["#e74c3c" if v > 0.5 else "#3498db" for v in df_plot["rate_spread_raw"]]
            fig = go.Figure(go.Bar(
                x=df_plot.index, y=df_plot["rate_spread_raw"],
                marker_color=colors,
                hovertemplate="%{x|%d.%m.%Y}: %{y:+.2f} п.п.<extra></extra>",
            ))
            fig.update_layout(
                title="Надбавка к ключевой ставке ЦБ, п.п.",
                height=220, margin=dict(t=40, b=20, l=40, r=20),
                yaxis_title="п.п.", xaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)

# ── M3 — ОФЗ ─────────────────────────────────────────────────────────────────
with st.expander("M3 — Размещение ОФЗ (Минфин)", expanded=False):
    st.markdown(
        "Низкий спрос на аукционах ОФЗ (покрытие < 1.2) — прямой сигнал стресса: "
        "банки не имеют свободных средств или опасаются роста ставок."
    )
    c1, c2, c3, c4 = st.columns(4)
    cover_ofz = df_plot.get("cover_ratio_raw_ofz", pd.Series([0])).iloc[-1]
    c1.metric(
        "Покрытие ОФЗ (спрос/предл.)",
        f"{cover_ofz:.2f}×",
        help="Cover ratio = объём спроса / объём предложения Минфина",
    )
    c2.metric(
        "Отклонение покрытия от нормы",
        f"{df_plot['MAD_score_cover_ofz'].iloc[-1]:.2f} σ",
    )
    with c3:
        st.markdown("**Низкий спрос (стресс)**")
        _flag_badge(
            int(df_plot["Flag_Nedospros"].iloc[-1]),
            label_on="Покрытие < 1.2 — дефицит ликвидности",
            label_off="Спрос достаточный",
            severity="error",
        )
    with c4:
        st.markdown("**Избыточный спрос**")
        _flag_badge(
            int(df_plot["Flag_Perespros"].iloc[-1]),
            label_on="Покрытие > 2.0 — избыток ликвидности",
            label_off="Не активен",
            severity="info",
        )

    col_a, col_b = st.columns(2)
    with col_a:
        if "cover_ratio_raw_ofz" in df_plot.columns:
            fig = go.Figure()
            fig.add_hrect(y0=0, y1=1.2, fillcolor="rgba(231,76,60,0.08)", line_width=0)
            fig.add_hrect(y0=2.0, y1=5, fillcolor="rgba(52,152,219,0.08)", line_width=0)
            fig.add_trace(go.Scatter(
                x=df_plot.index, y=df_plot["cover_ratio_raw_ofz"],
                mode="lines", line=dict(color="#27ae60", width=1.5),
                hovertemplate="%{x|%d.%m.%Y}: %{y:.2f}×<extra></extra>",
            ))
            fig.add_hline(y=1.2, line_dash="dash", line_color="#e74c3c",
                          annotation_text="Зона стресса (< 1.2×)", annotation_position="right")
            fig.add_hline(y=2.0, line_dash="dash", line_color="#3498db",
                          annotation_text="Избыток (> 2.0×)", annotation_position="right")
            fig.update_layout(
                title="Покрытие аукционов ОФЗ, ×",
                height=220, margin=dict(t=40, b=20, l=40, r=130),
                yaxis_title="Покрытие (×)", xaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)
    with col_b:
        st.plotly_chart(
            _stress_chart(df_plot, "MAD_score_yield_spread",
                          "Отклонение доходности ОФЗ от кривой (σ)", "#27ae60"),
            use_container_width=True,
        )

# ── M4 — Налоговый период ────────────────────────────────────────────────────
with st.expander("M4 — Налоговый период и сезонность", expanded=False):
    st.markdown(
        "В налоговые недели клиенты банков снимают средства для уплаты ЕНП, НДС, налога на прибыль — "
        "краткосрочный отток ликвидности из банковской системы. "
        "Модуль контекстуализирует: отличает структурный стресс от ожидаемой сезонности."
    )
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown("**Налоговая неделя**")
        _flag_badge(
            int(df_plot["Tax_Week_Flag"].iloc[-1]),
            label_on="Активна — возможен отток средств",
            label_off="Вне налогового периода",
            severity="warning",
        )
    with c2:
        st.markdown("**Конец месяца**")
        _flag_badge(
            int(df_plot["End_of_Month_Flag"].iloc[-1]),
            label_on="Активен — сезонное давление",
            label_off="Не активен",
            severity="warning",
        )
    with c3:
        st.markdown("**Конец квартала**")
        _flag_badge(
            int(df_plot["End_of_Quarter_Flag"].iloc[-1]),
            label_on="Активен — квартальное давление",
            label_off="Не активен",
            severity="warning",
        )
    c4.metric(
        "Сезонный коэффициент",
        f"{df_plot['Seasonal_Factor'].iloc[-1]:.2f}×",
        help="Мультипликатор LSI в период сезонного давления (1.0 = нет давления, 1.4 = максимум)",
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_plot.index, y=df_plot["Seasonal_Factor"],
        mode="lines", name="Сезонный коэффициент",
        line=dict(color="#f39c12", width=2),
        hovertemplate="%{x|%d.%m.%Y}: %{y:.2f}×<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=df_plot.index,
        y=[0.05 if v else 0 for v in df_plot["Tax_Week_Flag"]],
        name="Налоговые недели",
        marker_color="rgba(231,76,60,0.25)",
        hoverinfo="skip",
    ))
    fig.add_hline(y=1.0, line_dash="dot", line_color="#bdc3c7",
                  annotation_text="Нет давления (1.0×)", annotation_position="right")
    fig.update_layout(
        title="Сезонный коэффициент и налоговые периоды",
        height=280, margin=dict(t=40, b=20, l=40, r=130),
        yaxis=dict(range=[0.9, 1.5], title="Коэффициент"),
        xaxis_title="",
        barmode="overlay",
        legend=dict(orientation="h", y=1.1),
    )
    st.plotly_chart(fig, use_container_width=True)

# ── M5 — Казначейство ─────────────────────────────────────────────────────────
with st.expander("M5 — Средства федерального казначейства", expanded=False):
    st.markdown(
        "Когда бюджет получает крупные налоговые платежи, деньги уходят с корсчетов банков на ЕКС — "
        "отток ликвидности. Когда казначейство размещает средства на депозитах — ликвидность возвращается."
    )
    c1, c2, c3, c4 = st.columns(4)
    eks = df_plot.get("eks_balance", pd.Series([0])).iloc[-1]
    delta = df_plot.get("delta_weekly", pd.Series([0])).iloc[-1]
    c1.metric("Остаток ЕКС", f"{eks:,.0f} млрд руб.")
    c2.metric(
        "Изменение ЕКС за неделю",
        f"{delta:+,.0f} млрд руб.",
        delta=f"{delta:+.0f}",
        help="Положительное значение = приток ликвидности в банки, отрицательное = отток",
    )
    c3.metric(
        "Отклонение оттока от нормы",
        f"{df_plot['MAD_score_CBR'].iloc[-1]:.2f} σ",
    )
    with c4:
        st.markdown("**Бюджетный отток ликвидности**")
        _flag_badge(
            int(df_plot["Flag_Budget_Drain"].iloc[-1]),
            label_on="Отток > 300 млрд/нед — дефицит ликвидности",
            label_off="Отток в норме",
            severity="error",
        )

    col_a, col_b = st.columns(2)
    with col_a:
        if "eks_balance" in df_plot.columns:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_plot.index, y=df_plot["eks_balance"],
                mode="lines", fill="tozeroy",
                line=dict(color="#1abc9c", width=1.5),
                fillcolor="rgba(26,188,156,0.1)",
                hovertemplate="%{x|%d.%m.%Y}: %{y:,.0f} млрд<extra></extra>",
            ))
            fig.update_layout(
                title="Остатки на Едином казначейском счёте (ЕКС), млрд руб.",
                height=220, margin=dict(t=40, b=20, l=40, r=20),
                yaxis_title="млрд руб.", xaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)
    with col_b:
        if "delta_weekly" in df_plot.columns:
            colors = ["#e74c3c" if v < 0 else "#2ecc71" for v in df_plot["delta_weekly"]]
            fig = go.Figure(go.Bar(
                x=df_plot.index, y=df_plot["delta_weekly"],
                marker_color=colors,
                hovertemplate="%{x|%d.%m.%Y}: %{y:+,.0f} млрд<extra></extra>",
            ))
            fig.add_hline(y=-300, line_dash="dash", line_color="#e74c3c",
                          annotation_text="Порог бюджетного оттока (−300 млрд)",
                          annotation_position="right")
            fig.update_layout(
                title="Еженедельный приток / отток ликвидности через ЕКС, млрд руб.",
                height=220, margin=dict(t=40, b=20, l=40, r=170),
                yaxis_title="млрд руб.", xaxis_title="",
            )
            st.plotly_chart(fig, use_container_width=True)
