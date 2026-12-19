"""Phase 1 — KDD preprocessing for the IPIP-FFM (Big Five, 50 items) dataset.

Real data: openpsychometrics.org IPIP-FFM `data-final.csv` (tab-separated).
Columns used: EXT1..10, EST1..10, AGR1..10, CSN1..10, OPN1..10, IPC.
Missing answers are coded 0 (or NULL). EST = Emotional Stability items, which the
dataset keys toward Neuroticism (EST1 = "I get stressed out easily").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRAITS = ["EXT", "EST", "AGR", "CSN", "OPN"]
TRAIT_NAMES = {"EXT": "Extraversion", "EST": "Neuroticism", "AGR": "Agreeableness",
               "CSN": "Conscientiousness", "OPN": "Openness"}
QUESTIONS = [f"{t}{i}" for t in TRAITS for i in range(1, 11)]

# Negatively keyed items (standard IPIP 50-item Big-Five marker scoring key).
REVERSE_KEYED = {
    "EXT": [2, 4, 6, 8, 10],
    "EST": [2, 4],            # "relaxed most of the time", "seldom feel blue"
    "AGR": [1, 3, 5, 7],
    "CSN": [2, 4, 6, 8],
    "OPN": [2, 4, 6],
}
REVERSE_COLS = [f"{t}{i}" for t, idx in REVERSE_KEYED.items() for i in idx]


# ---------------------------------------------------------------- loading
def load_raw(path: str, nrows: int | None = None) -> pd.DataFrame:
    usecols = QUESTIONS + ["IPC"]
    df = pd.read_csv(path, sep="\t", usecols=lambda c: c in usecols, nrows=nrows,
                     na_values=["NULL", "NaN", ""], low_memory=False)
    return df


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop duplicate-IP submissions (keep IPC==1) and rows with any missing/invalid answer."""
    log = {"raw": len(df)}
    if "IPC" in df.columns:
        df = df[df["IPC"] == 1]
        log["after_IPC==1"] = len(df)
    q = df[QUESTIONS].apply(pd.to_numeric, errors="coerce")
    valid = q.isin([1, 2, 3, 4, 5]).all(axis=1)   # 0 / NaN / out-of-range = invalid
    q = q[valid].astype(np.int8).reset_index(drop=True)
    log["after_valid_answers"] = len(q)
    return q, log


def reverse_score(q: pd.DataFrame) -> pd.DataFrame:
    q = q.copy()
    q[REVERSE_COLS] = 6 - q[REVERSE_COLS]
    return q


# ---------------------------------------------------------------- representation
def item_names() -> list[str]:
    """Item id = 2*question_index + level, level 0 = Low, 1 = High."""
    return [f"{qn}_{lvl}" for qn in QUESTIONS for lvl in ("Low", "High")]


def to_items(q: pd.DataFrame) -> np.ndarray:
    """Binary transaction matrix (n x 100): >=4 -> High, <=2 -> Low, 3 -> neither."""
    v = q[QUESTIONS].to_numpy()
    X = np.zeros((len(v), 2 * len(QUESTIONS)), dtype=bool)
    X[:, 0::2] = v <= 2
    X[:, 1::2] = v >= 4
    return X


def to_transactions(X: np.ndarray) -> list[list[int]]:
    return [np.flatnonzero(r).tolist() for r in X]


def trait_scores(q: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({t: q[[f"{t}{i}" for i in range(1, 11)]].mean(axis=1) for t in TRAITS})


def trait_targets(scores: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Tertile bins {0:Low, 1:Moderate, 2:High}. Means are discrete (step 0.1) so ties
    make bins uneven; we report the actual class shares."""
    y, info = {}, {}
    for t in TRAITS:
        lo, hi = scores[t].quantile([1 / 3, 2 / 3])
        y[t] = np.select([scores[t] <= lo, scores[t] <= hi], [0, 1], 2).astype(np.int8)
        info[t] = {"cut_low": float(lo), "cut_high": float(hi),
                   "share": np.bincount(y[t], minlength=3) / len(y[t])}
    return pd.DataFrame(y), info


def cross_trait_columns(target: str) -> list[str]:
    """Leakage guard: features for predicting `target` exclude that trait's own items."""
    return [c for c in QUESTIONS if not c.startswith(target)]


def cross_trait_item_mask(target: str) -> np.ndarray:
    names = item_names()
    return np.array([not n.startswith(target) for n in names])


# ---------------------------------------------------------------- synthetic stand-in
def make_synthetic(n: int = 100_000, seed: int = 0) -> pd.DataFrame:
    """Schema-identical stand-in for development ONLY (latent-trait ordinal model with
    acquiescence bias, ~2% missing, ~8% duplicate-IP rows). Not for reported results."""
    rng = np.random.default_rng(seed)
    corr = np.eye(5)
    corr[0, 4] = corr[4, 0] = 0.3      # EXT-OPN
    corr[2, 3] = corr[3, 2] = 0.25     # AGR-CSN
    corr[1, 0] = corr[0, 1] = -0.25    # NEU-EXT
    theta = rng.multivariate_normal(np.zeros(5), corr, size=n)
    acq = rng.normal(0.3, 0.4, size=(n, 1))
    cols = {}
    for ti, t in enumerate(TRAITS):
        for i in range(1, 11):
            sign = -1 if i in REVERSE_KEYED[t] else 1
            load = rng.uniform(0.9, 1.5)
            lat = sign * load * theta[:, ti] + acq[:, 0] + rng.normal(0, 0.9, n)
            cols[f"{t}{i}"] = np.digitize(lat, [-1.3, -0.4, 0.4, 1.3]) + 1
    df = pd.DataFrame(cols)
    miss = rng.random(df.shape) < 0.0004
    df = df.mask(miss, 0)
    df["IPC"] = np.where(rng.random(n) < 0.08, rng.integers(2, 5, n), 1)
    return df


def prepare(df_raw: pd.DataFrame) -> dict:
    q, log = clean(df_raw)
    q = reverse_score(q)
    X = to_items(q)
    scores = trait_scores(q)
    y, tinfo = trait_targets(scores)
    return {"q": q, "X": X, "items": item_names(), "scores": scores, "y": y,
            "log": log, "target_info": tinfo}


# IPIP Big-Five 50-item markers (public domain), wording as in the IPIP-FFM codebook.
ITEM_TEXT = {
    "EXT1": "I am the life of the party.", "EXT2": "I don't talk a lot.",
    "EXT3": "I feel comfortable around people.", "EXT4": "I keep in the background.",
    "EXT5": "I start conversations.", "EXT6": "I have little to say.",
    "EXT7": "I talk to a lot of different people at parties.",
    "EXT8": "I don't like to draw attention to myself.",
    "EXT9": "I don't mind being the center of attention.", "EXT10": "I am quiet around strangers.",
    "EST1": "I get stressed out easily.", "EST2": "I am relaxed most of the time.",
    "EST3": "I worry about things.", "EST4": "I seldom feel blue.",
    "EST5": "I am easily disturbed.", "EST6": "I get upset easily.",
    "EST7": "I change my mood a lot.", "EST8": "I have frequent mood swings.",
    "EST9": "I get irritated easily.", "EST10": "I often feel blue.",
    "AGR1": "I feel little concern for others.", "AGR2": "I am interested in people.",
    "AGR3": "I insult people.", "AGR4": "I sympathize with others' feelings.",
    "AGR5": "I am not interested in other people's problems.", "AGR6": "I have a soft heart.",
    "AGR7": "I am not really interested in others.", "AGR8": "I take time out for others.",
    "AGR9": "I feel others' emotions.", "AGR10": "I make people feel at ease.",
    "CSN1": "I am always prepared.", "CSN2": "I leave my belongings around.",
    "CSN3": "I pay attention to details.", "CSN4": "I make a mess of things.",
    "CSN5": "I get chores done right away.",
    "CSN6": "I often forget to put things back in their proper place.",
    "CSN7": "I like order.", "CSN8": "I shirk my duties.", "CSN9": "I follow a schedule.",
    "CSN10": "I am exacting in my work.",
    "OPN1": "I have a rich vocabulary.", "OPN2": "I have difficulty understanding abstract ideas.",
    "OPN3": "I have a vivid imagination.", "OPN4": "I am not interested in abstract ideas.",
    "OPN5": "I have excellent ideas.", "OPN6": "I do not have a good imagination.",
    "OPN7": "I am quick to understand things.", "OPN8": "I use difficult words.",
    "OPN9": "I spend time reflecting on things.", "OPN10": "I am full of ideas.",
}


def describe_item(item: str) -> str:
    """'EXT6_High' -> 'disagrees: "I have little to say."' (items are reverse-scored, so
    High on a negatively keyed item means the raw answer was disagree)."""
    q, lvl = item.split("_")
    agree = (lvl == "High") != (q in REVERSE_COLS)
    return f'{"agrees" if agree else "disagrees"}: "{ITEM_TEXT[q]}"'
