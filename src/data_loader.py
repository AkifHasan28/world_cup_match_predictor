"""Functions for loading match data.

The first version of the project uses a small sample dataset stored in the
repo. Later, this file can be extended to load larger real-world datasets.
"""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample_matches.csv"


def load_match_data(file_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load match results from a CSV file.

    Args:
        file_path: Location of the CSV file.

    Returns:
        A pandas DataFrame with parsed dates and clean column names.
    """
    matches = pd.read_csv(file_path, parse_dates=["date"])
    return matches.sort_values("date").reset_index(drop=True)


def get_team_names(matches: pd.DataFrame) -> list[str]:
    """Return a sorted list of all teams found in the dataset."""
    teams = set(matches["team_a"]).union(set(matches["team_b"]))
    return sorted(teams)
