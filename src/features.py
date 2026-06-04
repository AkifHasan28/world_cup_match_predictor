"""Feature engineering for the match prediction model."""

import numpy as np
import pandas as pd


OUTCOME_LABELS = ["team_a_win", "draw", "team_b_win"]


def add_match_outcome(matches: pd.DataFrame) -> pd.DataFrame:
    """Add a text label describing the match result from Team A's view."""
    matches = matches.copy()

    conditions = [
        matches["team_a_goals"] > matches["team_b_goals"],
        matches["team_a_goals"] == matches["team_b_goals"],
        matches["team_a_goals"] < matches["team_b_goals"],
    ]

    matches["outcome"] = np.select(conditions, OUTCOME_LABELS, default="draw")
    return matches


def calculate_team_stats(matches: pd.DataFrame) -> pd.DataFrame:
    """Create one row of simple historical stats per team.

    Each match appears twice: once from Team A's perspective and once from
    Team B's perspective. This makes it easy to calculate team-level averages.
    """
    team_a_rows = pd.DataFrame(
        {
            "team": matches["team_a"],
            "goals_for": matches["team_a_goals"],
            "goals_against": matches["team_b_goals"],
            "result_points": np.where(
                matches["team_a_goals"] > matches["team_b_goals"],
                3,
                np.where(matches["team_a_goals"] == matches["team_b_goals"], 1, 0),
            ),
        }
    )

    team_b_rows = pd.DataFrame(
        {
            "team": matches["team_b"],
            "goals_for": matches["team_b_goals"],
            "goals_against": matches["team_a_goals"],
            "result_points": np.where(
                matches["team_b_goals"] > matches["team_a_goals"],
                3,
                np.where(matches["team_b_goals"] == matches["team_a_goals"], 1, 0),
            ),
        }
    )

    long_team_results = pd.concat([team_a_rows, team_b_rows], ignore_index=True)
    long_team_results["win"] = (long_team_results["result_points"] == 3).astype(int)
    long_team_results["draw"] = (long_team_results["result_points"] == 1).astype(int)

    stats = (
        long_team_results.groupby("team")
        .agg(
            matches_played=("team", "size"),
            avg_goals_for=("goals_for", "mean"),
            avg_goals_against=("goals_against", "mean"),
            win_rate=("win", "mean"),
            draw_rate=("draw", "mean"),
            points_per_game=("result_points", "mean"),
        )
        .reset_index()
    )

    stats["goal_difference_per_game"] = (
        stats["avg_goals_for"] - stats["avg_goals_against"]
    )
    return stats


def build_feature_row(team_a: str, team_b: str, team_stats: pd.DataFrame) -> pd.DataFrame:
    """Build model input features for one Team A vs Team B matchup."""
    stats_by_team = team_stats.set_index("team")
    team_a_stats = stats_by_team.loc[team_a]
    team_b_stats = stats_by_team.loc[team_b]

    return pd.DataFrame(
        [
            {
                "team_a_ppg": team_a_stats["points_per_game"],
                "team_b_ppg": team_b_stats["points_per_game"],
                "ppg_difference": team_a_stats["points_per_game"]
                - team_b_stats["points_per_game"],
                "team_a_attack": team_a_stats["avg_goals_for"],
                "team_b_attack": team_b_stats["avg_goals_for"],
                "attack_difference": team_a_stats["avg_goals_for"]
                - team_b_stats["avg_goals_for"],
                "team_a_defense": team_a_stats["avg_goals_against"],
                "team_b_defense": team_b_stats["avg_goals_against"],
                "defense_difference": team_b_stats["avg_goals_against"]
                - team_a_stats["avg_goals_against"],
                "goal_difference_gap": team_a_stats["goal_difference_per_game"]
                - team_b_stats["goal_difference_per_game"],
                "win_rate_difference": team_a_stats["win_rate"] - team_b_stats["win_rate"],
            }
        ]
    )


def build_training_data(matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Create model features, target labels, and team stats."""
    matches_with_outcome = add_match_outcome(matches)
    team_stats = calculate_team_stats(matches_with_outcome)

    feature_rows = [
        build_feature_row(row.team_a, row.team_b, team_stats)
        for row in matches_with_outcome.itertuples(index=False)
    ]

    features = pd.concat(feature_rows, ignore_index=True)
    target = matches_with_outcome["outcome"]
    return features, target, team_stats
