from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "ml-latest-small"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed_data.csv"


def load_data(prefer_processed=False):
    """Load movie ratings merged with movie metadata."""
    if prefer_processed and PROCESSED_DATA_PATH.exists():
        return pd.read_csv(PROCESSED_DATA_PATH)

    ratings_path = RAW_DATA_DIR / "ratings.csv"
    movies_path = RAW_DATA_DIR / "movies.csv"

    missing_paths = [str(path) for path in (ratings_path, movies_path) if not path.exists()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing required dataset files: " + ", ".join(missing_paths)
        )

    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)

    return ratings.merge(movies, on="movieId", how="left")
