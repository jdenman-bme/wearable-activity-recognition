"""Paths, constants and colours shared by every module."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DATASET_DIR = RAW_DIR / "UCI HAR Dataset"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

SEED = 42
SAMPLING_RATE = 50.0  # Hz
WINDOW_LENGTH = 128  # samples, 2.56 s
N_FEATURES_SUPPLIED = 561

ACTIVITIES = {
    1: "Walking",
    2: "Walking upstairs",
    3: "Walking downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Lying down",
}
ACTIVITY_CODES = list(ACTIVITIES)
ACTIVITY_NAMES = list(ACTIVITIES.values())
SEDENTARY_CODES = (4, 6)  # sitting and lying down

# Order of the channel axis in every signal array.
CHANNELS = (
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
)
UNITS = {"total_acc": "g", "body_acc": "g", "gyro": "rad/s"}

NAVY, TEAL, IVORY = "#183153", "#4C9085", "#F8F7F4"
SLATE, BURGUNDY = "#64748B", "#783F4A"
AXIS_COLORS = {"x": NAVY, "y": TEAL, "z": BURGUNDY}
