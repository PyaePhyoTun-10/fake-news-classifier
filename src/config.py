"""All settings for the TruthGuard classifier in one place.

Every script imports its settings from this file, so the paths and the
numbers are written only one time.
"""

from pathlib import Path

# The project root is the folder that contains src/
BASE_DIR = Path(__file__).resolve().parent.parent

# Folders
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Raw data files (ISOT Fake News dataset: Kaggle)
TRUE_CSV = DATA_RAW / "True.csv"
FAKE_CSV = DATA_RAW / "Fake.csv"

# Files made by the scripts
TRAIN_CSV = DATA_PROCESSED / "train.csv"
VAL_CSV = DATA_PROCESSED / "val.csv"
TEST_CSV = DATA_PROCESSED / "test.csv"
COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"

# Random seed: the same number gives the same split and the same results
RANDOM_SEED = 42

# Data split: 70% train, 15% validation, 15% test
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Articles shorter than this (in characters) are removed
MIN_ARTICLE_LENGTH = 20

# TF-IDF settings: single words and word pairs
TFIDF_MAX_FEATURES = 50000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_SUBLINEAR_TF = True
TFIDF_MIN_DF = 2

# Label rule in the whole project: 0 = FAKE, 1 = REAL
LABELS = {0: "FAKE", 1: "REAL"}

# Saved files
MODEL_NB = "naive_bayes.joblib"
MODEL_LR = "logistic_regression.joblib"
MODEL_SVM = "linear_svm.joblib"
VECTORIZER = "tfidf_vectorizer.joblib"
SIMILAR_INDEX = "similar_index.joblib"
MODEL_INFO = "model_info.json"

# Model that the app uses first
DEFAULT_MODEL = "lr"

# Confidence bands for the app
CONFIDENCE_HIGH = 0.85
CONFIDENCE_MEDIUM = 0.65

# How many training articles are kept for the "similar articles" panel
SIMILAR_SAMPLE = 6000
