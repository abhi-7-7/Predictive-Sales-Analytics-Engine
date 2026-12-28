"""Shared campaign features for notebooks, training and the app."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Notebook/data/kickstarter_raw.csv"
MODEL = ROOT / "model/campaign.joblib"
NUMERIC = ["log_goal", "duration", "name_length"]
CATEGORICAL = ["main_category", "category", "country", "currency", "month", "weekday"]
INPUTS = ["name", "goal", "launched", "deadline", *CATEGORICAL[:4]]


def features(rows):
    """Use calendar dates and the creator's goal in local currency."""
    df = rows[INPUTS].copy()
    df["name"] = df.name.fillna("").str.strip()
    df["name_length"] = df.name.str.len()
    df["country"] = df.country.where(df.country.str.fullmatch("[A-Z]{2}"), "Unknown")
    launch = pd.to_datetime(df.launched).dt.normalize()
    df["duration"] = (pd.to_datetime(df.deadline).dt.normalize() - launch).dt.days
    df["month"] = launch.dt.month
    df["weekday"] = launch.dt.dayofweek
    if not (df.goal.gt(0) & np.isfinite(df.goal) & df.duration.between(1, 93)).all():
        raise ValueError("Use a positive goal and a duration of 1 to 93 days.")
    df["log_goal"] = np.log1p(df.goal)
    return df[["name", *NUMERIC, *CATEGORICAL]]


def build_model(mode="combined"):
    blocks = [
        ("title", TfidfVectorizer(max_features=2500, min_df=2, max_df=0.95,
                                  ngram_range=(1, 2), sublinear_tf=True,
                                  strip_accents="unicode", stop_words="english"), "name"),
        ("numbers", StandardScaler(), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ]
    if mode == "title":
        blocks = blocks[:1]
    elif mode == "structured":
        blocks = blocks[1:]
    elif mode != "combined":
        raise ValueError(mode)
    return Pipeline([
        ("features", ColumnTransformer(blocks)),
        ("classifier", LogisticRegression(C=1, max_iter=1000, random_state=42)),
    ])


def load_model():
    bundle = joblib.load(MODEL)
    if bundle["schema"] != 1:
        raise ValueError("Rebuild the campaign model with python train.py")
    return bundle


def predict(bundle, rows):
    if rows.name.fillna("").str.strip().eq("").any():
        raise ValueError("Enter a campaign title.")
    scores = bundle["pipeline"].predict_proba(features(rows))[:, 1]
    return pd.DataFrame({"score": scores, "predicted_success": scores >= bundle["threshold"]})
