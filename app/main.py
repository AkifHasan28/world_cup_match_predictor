"""Streamlit dashboard for the FIFA World Cup 2026 Match Outcome Predictor."""

from pathlib import Path
import sys

import plotly.express as px
import streamlit as st


# Allow this file to import modules from src/ when run with:
# streamlit run app/main.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data_loader import get_team_names, load_match_data
from src.model import predict_match_probabilities, train_model


DISPLAY_LABELS = {
    "team_a_win": "Team A win",
    "draw": "Draw",
    "team_b_win": "Team B win",
}


@st.cache_data
def load_data():
    """Load the sample match dataset once per Streamlit session."""
    return load_match_data()


@st.cache_resource
def load_trained_model():
    """Train and cache the model so the app stays fast."""
    matches = load_data()
    return train_model(matches)


def format_percent(value: float) -> str:
    """Convert a probability like 0.42 into a display string like 42.0%."""
    return f"{value * 100:.1f}%"


def build_explanation(team_a: str, team_b: str, probabilities: dict[str, float]) -> str:
    """Create a short beginner-friendly explanation for the prediction."""
    top_outcome = max(probabilities, key=probabilities.get)
    top_probability = probabilities[top_outcome]

    if top_outcome == "draw":
        return (
            f"The model sees {team_a} and {team_b} as closely matched, so a draw "
            f"is the most likely outcome at {format_percent(top_probability)}."
        )

    predicted_team = team_a if top_outcome == "team_a_win" else team_b
    return (
        f"The model gives {predicted_team} the highest chance of winning "
        f"({format_percent(top_probability)}). This is based on simple team stats "
        "from the sample dataset, such as points per game, goals scored, goals "
        "conceded, and win rate."
    )


def main():
    st.set_page_config(
        page_title="FIFA World Cup 2026 Match Outcome Predictor",
        page_icon=":soccer:",
        layout="wide",
    )

    matches = load_data()
    model, team_stats, training_accuracy = load_trained_model()
    teams = get_team_names(matches)

    st.title("FIFA World Cup 2026 Match Outcome Predictor")
    st.write(
        "Choose two international teams to estimate the probabilities of a Team A "
        "win, draw, or Team B win."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        team_a = st.selectbox("Team A", teams, index=teams.index("Argentina"))
    with col_b:
        default_team_b_index = teams.index("France") if "France" in teams else 1
        team_b = st.selectbox("Team B", teams, index=default_team_b_index)

    if team_a == team_b:
        st.warning("Please choose two different teams.")
        return

    probabilities = predict_match_probabilities(model, team_stats, team_a, team_b)

    st.subheader(f"Prediction: {team_a} vs {team_b}")
    metric_a, metric_draw, metric_b = st.columns(3)
    metric_a.metric(f"{team_a} win", format_percent(probabilities["team_a_win"]))
    metric_draw.metric("Draw", format_percent(probabilities["draw"]))
    metric_b.metric(f"{team_b} win", format_percent(probabilities["team_b_win"]))

    chart_data = [
        {"Outcome": f"{team_a} win", "Probability": probabilities["team_a_win"]},
        {"Outcome": "Draw", "Probability": probabilities["draw"]},
        {"Outcome": f"{team_b} win", "Probability": probabilities["team_b_win"]},
    ]
    fig = px.bar(
        chart_data,
        x="Outcome",
        y="Probability",
        text=[format_percent(row["Probability"]) for row in chart_data],
        range_y=[0, 1],
        color="Outcome",
        color_discrete_sequence=["#1f77b4", "#7f7f7f", "#d62728"],
    )
    fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Simple Explanation")
    st.write(build_explanation(team_a, team_b, probabilities))

    with st.expander("View team stats used by the model"):
        selected_stats = team_stats[team_stats["team"].isin([team_a, team_b])]
        st.dataframe(selected_stats.set_index("team"), use_container_width=True)

    with st.expander("About this first version"):
        st.write(
            "This app trains a logistic regression model on a small sample dataset "
            "included in the repository. It is meant as a clean portfolio starting "
            "point, not a production-quality sports betting model."
        )
        st.write(f"Training accuracy on the sample data: {training_accuracy:.2%}")


if __name__ == "__main__":
    main()
