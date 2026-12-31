import html
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from aspect_extractor import extract_app_aspects, extract_top_sentences, parse_list_cell

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = BASE_DIR / "images"


@st.cache_data(show_spinner="Carregando avaliações...")
def load_reviews_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "games_sentiment.csv")
    df["time_dt"] = pd.to_datetime(df["time"], dayfirst=True, errors="coerce")
    df.sort_values("likes", inplace=True, ascending=False)
    return df


@st.cache_data(show_spinner=False)
def compute_app_aspects(app_name: str, df_app: pd.DataFrame) -> dict:
    return extract_app_aspects(
        df_app["positive_sentences"],
        df_app["negative_sentences"],
        top_k=5,
        min_mentions=10,
    )


def score_plot(score_series: pd.Series):
    ordered = score_series.value_counts().reindex([5, 4, 3, 2, 1], fill_value=0)
    total = int(ordered.sum())
    colors = ["#228B22", "#00FF7F", "#FFD700", "#FF4500", "#8B0000"]

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.pie(ordered.tolist(), colors=colors, startangle=90, counterclock=False)
    ax.add_artist(plt.Circle((0, 0), 0.72, color="#101414"))

    avg = (
        sum(star * int(ordered.get(star, 0)) for star in range(1, 6)) / total
        if total > 0
        else 0.0
    )
    ax.text(0, 0, f"{avg:.2f}", fontsize=24, ha="center", va="center", color="white")
    ax.set_title("Nota Média (1–5★)", y=-0.07, fontsize=14, color="white")
    ax.set_aspect("equal")
    return fig


def reviews_plot(classifications_col: pd.Series):
    count_pos = 0
    count_neg = 0
    for cell in classifications_col:
        for val in parse_list_cell(cell):
            if val == 1:
                count_pos += 1
            elif val == -1:
                count_neg += 1

    total = count_pos + count_neg
    percentage = (count_pos / total) * 100 if total > 0 else 0.0

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.pie(
        [count_pos, count_neg] if total > 0 else [1, 0],
        colors=["#00cf0a", "#a80202"],
        startangle=90,
        counterclock=False,
    )
    ax.add_artist(plt.Circle((0, 0), 0.72, color="#101414"))
    ax.text(
        0, 0, f"{percentage:.1f}%", fontsize=22, ha="center", va="center", color="white"
    )
    ax.set_title("Frases Positivas", y=-0.07, fontsize=14, color="white")
    ax.set_aspect("equal")
    return fig


def get_aspects_chart(aspects_result: dict) -> alt.Chart | None:
    selected = aspects_result["positive"] + aspects_result["negative"]
    if not selected:
        return None

    chart_df = pd.DataFrame(selected)
    chart_df["Polaridade"] = chart_df["score"].apply(
        lambda s: "Positiva" if s > 0 else "Negativa"
    )

    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("score:Q", title="Score Discriminativo (Log-Odds vs. Baseline)"),
            y=alt.Y("aspect:N", sort="-x", title="Característica"),
            color=alt.Color(
                "Polaridade:N",
                scale=alt.Scale(
                    domain=["Positiva", "Negativa"], range=["#00cf0a", "#e63946"]
                ),
            ),
            tooltip=[
                alt.Tooltip("aspect:N", title="Característica"),
                alt.Tooltip("score:Q", title="Score Log-Odds", format=".2f"),
                alt.Tooltip("positive_mentions:Q", title="Menções Positivas"),
                alt.Tooltip("negative_mentions:Q", title="Menções Negativas"),
                alt.Tooltip("approval_pct:Q", title="Aprovação (%)", format=".1f"),
            ],
        )
        .properties(height=300)
    )


def get_scores_chart(df_app: pd.DataFrame) -> alt.Chart:
    mean_df = (
        df_app.dropna(subset=["time_dt"])
        .groupby(df_app["time_dt"].dt.year)["score"]
        .mean()
        .reset_index()
        .rename(columns={"time_dt": "ano", "score": "nota_media"})
    )
    mean_df["nota_media"] = mean_df["nota_media"].round(2)

    hover = alt.selection_point(on="mouseover", fields=["ano"], nearest=True, empty=False)

    line = (
        alt.Chart(mean_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("ano:O", title="Ano", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("nota_media:Q", title="Nota Média", scale=alt.Scale(domain=[1, 5])),
            tooltip=[
                alt.Tooltip("ano:O", title="Ano"),
                alt.Tooltip("nota_media:Q", title="Nota Média", format=".2f"),
            ],
        )
    )

    highlight = line.mark_circle(size=90).transform_filter(hover)
    selectors = (
        alt.Chart(mean_df)
        .mark_rule(opacity=0)
        .encode(x="ano:O")
        .add_params(hover)
    )

    return alt.layer(line, highlight, selectors).configure_axis(titleFontSize=15)


def get_sentiment_chart(df_app: pd.DataFrame) -> alt.Chart:
    temp = df_app.dropna(subset=["time_dt"]).copy()
    temp["ano"] = temp["time_dt"].dt.year
    temp["pos_count"] = temp["classifications"].apply(
        lambda c: sum(1 for v in parse_list_cell(c) if v == 1)
    )
    temp["neg_count"] = temp["classifications"].apply(
        lambda c: sum(1 for v in parse_list_cell(c) if v == -1)
    )

    yearly = (
        temp.groupby("ano")[["pos_count", "neg_count"]]
        .sum()
        .reset_index()
        .melt(
            id_vars="ano",
            value_vars=["pos_count", "neg_count"],
            var_name="Sentimento",
            value_name="Frases",
        )
    )
    yearly["Sentimento"] = yearly["Sentimento"].map(
        {"pos_count": "Positivas", "neg_count": "Negativas"}
    )

    return (
        alt.Chart(yearly)
        .mark_line(point=True)
        .encode(
            x=alt.X("ano:O", title="Ano", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Frases:Q", title="Quantidade de Frases"),
            color=alt.Color(
                "Sentimento:N",
                scale=alt.Scale(
                    domain=["Positivas", "Negativas"], range=["#00cf0a", "#e63946"]
                ),
            ),
            tooltip=[
                alt.Tooltip("ano:O", title="Ano"),
                alt.Tooltip("Sentimento:N", title="Sentimento"),
                alt.Tooltip("Frases:Q", title="Frases"),
            ],
        )
        .configure_axis(titleFontSize=15)
    )


def render_bullet_card(title: str, items: list[str]) -> str:
    rows = "".join(f"<li>{item}</li>" for item in items) if items else "<li>Nenhum registro suficiente.</li>"
    return (
        "<div class='aipp-card'>"
        f"<h4>{html.escape(title)}</h4>"
        f"<ul class='aipp-list'>{rows}</ul>"
        "</div>"
    )


# === Page Config ===
st.set_page_config(page_title="AIpp", page_icon="🤖", layout="centered")
st.sidebar.success("Selecione uma página acima!")

df = load_reviews_data()
bot = Image.open(IMAGES_DIR / "bot.png")

st.markdown(
    """
    <style>
    .speech-balloon {
        position: relative;
        background-color: #f9f9f9;
        color: #111;
        margin: 24px 10px 10px 10px;
        padding: 12px 14px;
        border-radius: 10px;
    }
    .speech-balloon::after {
        content: '';
        position: absolute;
        border-style: solid;
        border-width: 14px 14px 0 0;
        border-color: #f9f9f9 transparent transparent transparent;
        right: -14px;
        top: 50%;
        transform: translateY(-50%);
    }
    .aipp-grid {
        display: flex;
        gap: 20px;
        padding: 8px 0;
    }
    .aipp-card {
        flex: 1;
        min-width: 0;
    }
    .aipp-list {
        list-style-type: disc;
        margin-left: 18px;
        padding-left: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<h1 style='text-align: center;'>AIpp</h1>", unsafe_allow_html=True)
col_left, col_mid, col_right = st.columns([0.5, 2, 1.2])
col_mid.markdown(
    '<div class="speech-balloon">'
    "<b>Olá, eu sou o AIpp, seu assistente de análise de sentimentos e filtração de características sem LLM.</b><br>"
    "<i>Selecione um aplicativo abaixo para explorar o dashboard.</i>"
    "</div>",
    unsafe_allow_html=True,
)
col_right.image(bot, use_container_width=True)

app_options = df["app_name"].value_counts().index.tolist()
selected_app = st.selectbox("Qual App você deseja analisar?", app_options)

df_app = df[df["app_name"] == selected_app].copy()
st.caption(f"Analisando **{len(df_app):,}** avaliações de **{selected_app}**.")

# === Donut Charts ===
c1, c2 = st.columns(2)
rev_fig = reviews_plot(df_app["classifications"])
c1.pyplot(rev_fig, transparent=True)
plt.close(rev_fig)

sc_fig = score_plot(df_app["score"])
c2.pyplot(sc_fig, transparent=True)
plt.close(sc_fig)

# === Non-LLM Discriminative Aspect Extraction ===
st.subheader("🔍 Características Filtradas (NLP Estatístico — Sem LLM)")
aspects = compute_app_aspects(selected_app, df_app)

pos_items = [
    f"<b>{html.escape(a['aspect'])}</b> — {a['approval_pct']:.0f}% pos "
    f"({a['positive_mentions']}+ / {a['negative_mentions']}-)"
    for a in aspects["positive"]
]
neg_items = [
    f"<b>{html.escape(a['aspect'])}</b> — {100 - a['approval_pct']:.0f}% neg "
    f"({a['positive_mentions']}+ / {a['negative_mentions']}-)"
    for a in aspects["negative"]
]

st.markdown(
    "<div class='aipp-grid'>"
    + render_bullet_card("Características Positivas", pos_items)
    + render_bullet_card("Características Negativas", neg_items)
    + "</div>",
    unsafe_allow_html=True,
)

aspects_chart = get_aspects_chart(aspects)
if aspects_chart is not None:
    st.altair_chart(aspects_chart, use_container_width=True)

# === Top Positive & Negative Sentences ===
st.subheader("💬 Frases Mais Curtidas por Polaridade")
top_pos_sents = [html.escape(s) for s in extract_top_sentences(df_app["positive_sentences"], limit=5)]
top_neg_sents = [html.escape(s) for s in extract_top_sentences(df_app["negative_sentences"], limit=5)]

st.markdown(
    "<div class='aipp-grid'>"
    + render_bullet_card("Principais Positivos", top_pos_sents)
    + render_bullet_card("Principais Negativos", top_neg_sents)
    + "</div>",
    unsafe_allow_html=True,
)

# === Time Series Dashboards ===
st.subheader("📈 Evolução Temporal")
st.write("**Média das pontuações por ano:**")
st.altair_chart(get_scores_chart(df_app), use_container_width=True)

st.write("**Volume de frases positivas vs. negativas por ano:**")
st.altair_chart(get_sentiment_chart(df_app), use_container_width=True)
