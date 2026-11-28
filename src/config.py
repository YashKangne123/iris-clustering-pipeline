import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "Dirty_Iris_Clustering.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "Clean_Iris_Clustering.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

# Reproducibility
RANDOM_SEED = 20261111

# Column Definitions
ID_COLUMN = "plant_record_id"
CATEGORICAL_COLUMNS = ["collection_site"]
NUMERIC_FEATURE_COLS = [
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
]

# Filtering Thresholds & Domain Rules
MISSINGNESS_DROP_THRESHOLD = 0.90  # Columns with >90% missing values get dropped
SEPAL_LENGTH_BOUNDS = (0.5, 12.0)
SEPAL_WIDTH_BOUNDS = (0.5, 10.0)    # Filters out values like 25.0 cm
PETAL_LENGTH_BOUNDS = (0.1, 12.0)
PETAL_WIDTH_BOUNDS = (0.01, 8.0)
