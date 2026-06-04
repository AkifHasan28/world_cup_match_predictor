"""Model training and prediction helpers."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import OUTCOME_LABELS, build_feature_row, build_training_data


def train_model(matches: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame, float]:
    """Train a simple logistic regression baseline model.

    Logistic regression is a good first model because it trains quickly and
    produces class probabilities that are easy to display in a dashboard.
    """
    features, target, team_stats = build_training_data(matches)

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )
    model.fit(features, target)

    training_accuracy = model.score(features, target)
    return model, team_stats, training_accuracy


def predict_match_probabilities(
    model: Pipeline, team_stats: pd.DataFrame, team_a: str, team_b: str
) -> dict[str, float]:
    """Predict outcome probabilities for one matchup."""
    feature_row = build_feature_row(team_a, team_b, team_stats)
    probabilities = model.predict_proba(feature_row)[0]

    probability_by_class = dict(zip(model.classes_, probabilities))

    # Keep a stable display order even if scikit-learn stores classes differently.
    return {
        label: float(probability_by_class.get(label, 0.0))
        for label in OUTCOME_LABELS
    }
