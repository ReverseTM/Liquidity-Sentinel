"""Backtest page — historical stress episodes and sensitivity analysis."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from aggregation.lsi import load_lsi
from aggregation.backtest import run_backtest
from config import LSI_GREEN_MAX, LSI_YELLOW_MAX, STRESS_EPISODES

LSI_GREEN_MAX_VAL = LSI_GREEN_MAX
LSI_YELLOW_MAX_VAL = LSI_YELLOW_MAX
STATUS_COLOR = {"ЗЕЛЁНЫЙ": "#2ecc71", "ЖЁЛТЫЙ": "#f39c12", "КРАСНЫЙ": "#e74c3c"}

st.title("📈 Бэктест — исторические стресс-эпизоды")

st.markdown("""
Проверка системы на трёх периодах острого стресса рублёвого денежного рынка:
- **Декабрь 2014** — санкционный кризис, ставка ЦБ 17%
- **Февраль–март 2022** — геополитический шок, ставка до 20%
- **Август 2023** — внеочередное заседание ЦБ, курс USD > 100 руб.
""")


def _mtime() -> float:
    from config import PROCESSED_DIR
    p = PROCESSED_DIR / "lsi.csv"
    return p.stat().st_mtime if p.exists() else 0.0

@st.cache_data
def _load_and_backtest(mtime: float):
    df = load_lsi()
    if df.empty:
        return df, {}
    results = run_backtest(df)
    return df, results


df, results = _load_and_backtest(_mtime())

if df.empty:
    st.error("Нет данных. Запустите `python pipeline.py --init`")
    st.stop()

# ── Full LSI with stress episodes marked ─────────────────────────────────────
st.subheader("LSI на полном историческом периоде")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df.index, y=df["LSI"],
    mode="lines", name="LSI",
    line=dict(width=1.5, color="#2c3e50"),
))

# Stress zone rectangles
EPISODE_COLORS = ["rgba(231,76,60,0.15)", "rgba(155,89,182,0.15)", "rgba(230,126,34,0.15)"]
for i, (s_str, e_str, name) in enumerate(STRESS_EPISODES):
    s, e = pd.Timestamp(s_str), pd.Timestamp(e_str)
    fig.add_vrect(x0=s, x1=e,
                  fillcolor=EPISODE_COLORS[i % len(EPISODE_COLORS)],
                  line_width=1, line_color="gray",
                  annotation_text=name, annotation_position="top left",
                  annotation_font_size=11)

fig.add_hline(y=LSI_GREEN_MAX_VAL, line_dash="dot", line_color=STATUS_COLOR["ЖЁЛТЫЙ"])
fig.add_hline(y=LSI_YELLOW_MAX_VAL, line_dash="dot", line_color=STATUS_COLOR["КРАСНЫЙ"])

fig.update_layout(
    height=400, xaxis_title="Дата", yaxis_title="LSI",
    yaxis=dict(range=[0, 100]),
    margin=dict(t=20, b=30, l=40, r=20),
    hovermode="x unified",
)
st.plotly_chart(fig, use_container_width=True)

# ── Per-episode zoom ──────────────────────────────────────────────────────────
st.subheader("Детализация по эпизодам")

tabs = st.tabs([name for _, _, name in STRESS_EPISODES])
for tab, (s_str, e_str, name) in zip(tabs, STRESS_EPISODES):
    with tab:
        s = pd.Timestamp(s_str) - pd.Timedelta(days=30)
        e = pd.Timestamp(e_str) + pd.Timedelta(days=30)
        mask = (df.index >= s) & (df.index <= e)
        ep_df = df[mask]
        if ep_df.empty:
            st.warning("Данные за этот период недоступны")
            continue

        col1, col2, col3 = st.columns(3)
        ep_stress = df[(df.index >= pd.Timestamp(s_str)) & (df.index <= pd.Timestamp(e_str))]
        col1.metric("LSI средний (эпизод)", f"{ep_stress['LSI'].mean():.1f}")
        col2.metric("LSI максимальный", f"{ep_stress['LSI'].max():.1f}")
        col3.metric("Дней выше 70", int((ep_stress["LSI"] >= 70).sum()))

        # LSI + module contributions
        fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True,
                             subplot_titles=("LSI", "Вклад модулей (%)"),
                             row_heights=[0.6, 0.4])

        fig2.add_trace(go.Scatter(x=ep_df.index, y=ep_df["LSI"],
                                  mode="lines", line=dict(color="#2c3e50", width=2)),
                       row=1, col=1)
        fig2.add_vrect(x0=pd.Timestamp(s_str), x1=pd.Timestamp(e_str),
                       fillcolor="rgba(231,76,60,0.1)", line_width=0, row=1, col=1)
        fig2.add_hline(y=70, line_dash="dot", line_color="red", row=1, col=1)
        fig2.add_hline(y=40, line_dash="dot", line_color="orange", row=1, col=1)

        for module, color in zip(["M1", "M2", "M3", "M4", "M5"],
                                  ["#3498db", "#9b59b6", "#27ae60", "#f39c12", "#1abc9c"]):
            col_name = f"{module}_contrib_pct"
            if col_name in ep_df.columns:
                fig2.add_trace(go.Scatter(x=ep_df.index, y=ep_df[col_name],
                                          mode="lines", name=module,
                                          line=dict(color=color, width=1.5)),
                               row=2, col=1)

        fig2.update_layout(height=450, margin=dict(t=40, b=20, l=40, r=20),
                           hovermode="x unified", showlegend=True)
        st.plotly_chart(fig2, use_container_width=True)

# ── Threshold metrics ─────────────────────────────────────────────────────────
st.subheader("Метрики точности обнаружения стресса")

if results.get("episode_stats"):
    ep_df_table = pd.DataFrame(results["episode_stats"])
    ep_df_table.columns = ["Эпизод", "Период", "Дней", "LSI средний", "LSI макс.",
                            "% дней > 40", "% дней > 70"]
    st.dataframe(ep_df_table, use_container_width=True)

if results.get("threshold_metrics"):
    col1, col2 = st.columns(2)
    for i, m in enumerate(results["threshold_metrics"]):
        col = col1 if i == 0 else col2
        thresh_name = "🟡 Порог 40 (Внимание)" if m["threshold"] == 40 else "🔴 Порог 70 (Стресс)"
        col.markdown(f"**{thresh_name}**")
        col.metric("Precision", f"{m['precision']:.3f}")
        col.metric("Recall", f"{m['recall']:.3f}")
        col.metric("F1-score", f"{m['f1']:.3f}")

# ── Sensitivity analysis ──────────────────────────────────────────────────────
st.subheader("Sensitivity Analysis (±20% весов модулей)")

if results.get("sensitivity") is not None and not results["sensitivity"].empty:
    sens_df = results["sensitivity"]
    fig3 = go.Figure()
    for direction, color in [("+20%", "#e74c3c"), ("-20%", "#3498db")]:
        subset = sens_df[sens_df["direction"] == direction]
        fig3.add_trace(go.Bar(
            x=subset["module"], y=subset["delta_LSI_mean"],
            name=direction, marker_color=color,
            error_y=dict(type="data", array=subset["delta_LSI_std"].tolist()),
        ))
    fig3.add_hline(y=0, line_color="gray")
    fig3.update_layout(
        title="Изменение LSI при возмущении весов модулей на ±20%",
        yaxis_title="ΔLSI (среднее)", height=350,
        barmode="group", margin=dict(t=50, b=30, l=40, r=20),
    )
    st.plotly_chart(fig3, use_container_width=True)
    st.caption(
        "Интерпретация: чем больше абсолютное изменение LSI при ±20% возмущении модуля, "
        "тем выше его значимость в итоговом индексе."
    )
else:
    st.info("Sensitivity analysis будет доступен после завершения pipeline --init")
