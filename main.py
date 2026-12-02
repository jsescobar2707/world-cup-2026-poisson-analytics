from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.metrics import confusion_matrix


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

OUT.mkdir(exist_ok=True)

DATA_URL = (
    "https://raw.githubusercontent.com/"
    "martj42/international_results/master/results.csv"
)

HISTORY_FILE = DATA / "international_results.csv"
FIXTURES_FILE = DATA / "world_cup_2026_knockout.csv"

HALF_LIFE_YEARS = 2.0
PRIOR_MATCHES = 8
MAX_GOALS = 10


# ============================================================
# DATA LOADING
# ============================================================

def load_history():

    DATA.mkdir(exist_ok=True)

    if not HISTORY_FILE.exists():

        print("Downloading historical international results...")

        df = pd.read_csv(DATA_URL)
        df.to_csv(HISTORY_FILE, index=False)

    else:

        df = pd.read_csv(HISTORY_FILE)

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df["home_score"] = pd.to_numeric(
        df["home_score"], errors="coerce"
    )

    df["away_score"] = pd.to_numeric(
        df["away_score"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "date",
            "home_team",
            "away_team",
            "home_score",
            "away_score"
        ]
    )

    return df.sort_values("date").reset_index(drop=True)


def load_fixtures():

    fixtures = pd.read_csv(FIXTURES_FILE)

    required_columns = [
        "date",
        "stage",
        "home_team",
        "away_team"
    ]

    missing = set(required_columns) - set(fixtures.columns)

    if missing:
        raise ValueError(
            f"Missing fixture columns: {missing}"
        )

    fixtures["date"] = pd.to_datetime(
        fixtures["date"], errors="raise"
    )

    return fixtures


# ============================================================
# TEMPORAL WEIGHTING
# ============================================================

def calculate_weights(dates, cutoff):

    age_days = (
        cutoff - dates
    ).dt.days.clip(lower=0)

    half_life_days = HALF_LIFE_YEARS * 365.25

    weights = np.exp(
        -np.log(2) * age_days / half_life_days
    )

    return weights


# ============================================================
# TEAM STATISTICS
# ============================================================

def team_rates(history, team, cutoff, baseline):

    recent = history[
        (history["date"] < cutoff) &
        (history["date"] >= cutoff - pd.DateOffset(years=4))
    ].copy()

    home = recent[
        recent["home_team"] == team
    ][["date", "home_score", "away_score"]].copy()

    away = recent[
        recent["away_team"] == team
    ][["date", "away_score", "home_score"]].copy()

    home.columns = [
        "date", "scored", "conceded"
    ]

    away.columns = [
        "date", "scored", "conceded"
    ]

    matches = pd.concat(
        [home, away],
        ignore_index=True
    )

    if matches.empty:
        return None

    matches["weight"] = calculate_weights(
        matches["date"], cutoff
    )

    total_weight = matches["weight"].sum()

    weighted_scored = (
        matches["scored"] * matches["weight"]
    ).sum()

    weighted_conceded = (
        matches["conceded"] * matches["weight"]
    ).sum()

    # Shrink estimates toward the international average.

    scored = (
        weighted_scored + PRIOR_MATCHES * baseline
    ) / (total_weight + PRIOR_MATCHES)

    conceded = (
        weighted_conceded + PRIOR_MATCHES * baseline
    ) / (total_weight + PRIOR_MATCHES)

    return {
        "scored": float(scored),
        "conceded": float(conceded),
        "matches": len(matches),
        "effective_matches": float(total_weight)
    }


# ============================================================
# EXPECTED GOALS
# ============================================================

def calculate_expected_goals(history, row):

    cutoff = pd.Timestamp(row["date"])

    hist = history[
        history["date"] < cutoff
    ].copy()

    if hist.empty:
        raise ValueError(
            f"No historical data before {cutoff.date()}"
        )

    # Prefer neutral-site matches when sufficient data exists.

    if "neutral" in hist.columns:

        neutral_mask = (
            hist["neutral"]
            .astype(str)
            .str.lower()
            .isin(["true", "1"])
        )

        neutral_hist = hist[neutral_mask]

        baseline_hist = (
            neutral_hist
            if len(neutral_hist) >= 100
            else hist
        )

    else:

        baseline_hist = hist

    weights = calculate_weights(
        baseline_hist["date"], cutoff
    )

    baseline = float(
        (
            baseline_hist["home_score"] * weights
        ).sum()
        +
        (
            baseline_hist["away_score"] * weights
        ).sum()
    ) / (2 * weights.sum())

    if baseline <= 0:
        raise ValueError("Invalid international goal baseline.")

    home = team_rates(
        hist, row["home_team"], cutoff, baseline
    )

    away = team_rates(
        hist, row["away_team"], cutoff, baseline
    )

    if home is None or away is None:

        raise ValueError(
            f"Insufficient history for "
            f"{row['home_team']} or {row['away_team']}"
        )

    home_attack = home["scored"] / baseline
    home_defence = home["conceded"] / baseline

    away_attack = away["scored"] / baseline
    away_defence = away["conceded"] / baseline

    lam_home = (
        baseline * home_attack * away_defence
    )

    lam_away = (
        baseline * away_attack * home_defence
    )

    lam_home = float(
        np.clip(lam_home, 0.15, 4.0)
    )

    lam_away = float(
        np.clip(lam_away, 0.15, 4.0)
    )

    return lam_home, lam_away, home, away


# ============================================================
# SCORE PROBABILITY MATRIX
# ============================================================

def calculate_probability_matrix(
    lam_home,
    lam_away,
    max_goals=MAX_GOALS
):

    goals = np.arange(max_goals)

    # Exact probabilities from 0 to 9 goals.
    p_home = poisson.pmf(goals, lam_home)
    p_away = poisson.pmf(goals, lam_away)

    # The last category represents 10 or more goals.
    p_home = np.append(
        p_home, poisson.sf(max_goals - 1, lam_home)
    )

    p_away = np.append(
        p_away, poisson.sf(max_goals - 1, lam_away)
    )

    matrix = np.outer(p_home, p_away)

    # Normalize to account for floating-point precision.
    matrix /= matrix.sum()

    return matrix


# ============================================================
# MATCH PREDICTION
# ============================================================

def predict_match(history, row):

    lam_home, lam_away, home, away = (
        calculate_expected_goals(history, row)
    )

    matrix = calculate_probability_matrix(
        lam_home, lam_away
    )

    # Home win, draw and away win.

    prob_home = float(
        np.tril(matrix, -1).sum()
    )

    prob_draw = float(
        np.trace(matrix)
    )

    prob_away = float(
        np.triu(matrix, 1).sum()
    )

    # Most probable exact score.

    i, j = np.unravel_index(
        np.argmax(matrix), matrix.shape
    )

    def score_label(value):

        return "10+" if value == MAX_GOALS else str(value)

    most_likely_score = (
        f"{score_label(i)}-{score_label(j)}"
    )

    # Top 5 most probable scorelines.

    top_scores = []

    flat_indices = np.argsort(
        matrix.ravel()
    )[::-1][:5]

    for index in flat_indices:

        home_goals, away_goals = np.unravel_index(
            index, matrix.shape
        )

        top_scores.append({
            "score": (
                f"{score_label(home_goals)}-"
                f"{score_label(away_goals)}"
            ),
            "probability": float(matrix[home_goals, away_goals])
        })

    result = {
        "date": row["date"],
        "stage": row["stage"],
        "home_team": row["home_team"],
        "away_team": row["away_team"],

        "lambda_home": lam_home,
        "lambda_away": lam_away,

        "prob_home_win": prob_home,
        "prob_draw": prob_draw,
        "prob_away_win": prob_away,

        "most_likely_score": most_likely_score,

        "history_home_matches": home["matches"],
        "history_away_matches": away["matches"],

        "home_effective_matches": home["effective_matches"],
        "away_effective_matches": away["effective_matches"]
    }

    # Actual results are optional.
    # This allows predictions for matches not yet played.

    if (
        "actual_home_goals" in row.index
        and "actual_away_goals" in row.index
        and pd.notna(row["actual_home_goals"])
        and pd.notna(row["actual_away_goals"])
    ):

        result["actual_home_goals"] = int(
            row["actual_home_goals"]
        )

        result["actual_away_goals"] = int(
            row["actual_away_goals"]
        )

        result["actual_score"] = (
            f"{result['actual_home_goals']}-"
            f"{result['actual_away_goals']}"
        )

    return result, matrix, top_scores


# ============================================================
# EVALUATION METRICS
# ============================================================

def evaluate_model(result):

    valid = result.dropna(
        subset=[
            "actual_home_goals",
            "actual_away_goals"
        ]
    ).copy()

    if valid.empty:
        print("\nNo actual results available for evaluation.")
        return

    actual_home = valid["actual_home_goals"].to_numpy()
    actual_away = valid["actual_away_goals"].to_numpy()

    predicted_home = valid["lambda_home"].to_numpy()
    predicted_away = valid["lambda_away"].to_numpy()

    # MAE

    mae_home = np.mean(
        np.abs(predicted_home - actual_home)
    )

    mae_away = np.mean(
        np.abs(predicted_away - actual_away)
    )

    # RMSE

    rmse_home = np.sqrt(
        np.mean((predicted_home - actual_home) ** 2)
    )

    rmse_away = np.sqrt(
        np.mean((predicted_away - actual_away) ** 2)
    )

    def outcome(home_goals, away_goals):

        if home_goals > away_goals:
            return 0

        if home_goals == away_goals:
            return 1

        return 2

    actual_outcomes = np.array([
        outcome(h, a)
        for h, a in zip(actual_home, actual_away)
    ])

    predicted_outcomes = np.argmax(
        valid[
            [
                "prob_home_win",
                "prob_draw",
                "prob_away_win"
            ]
        ].to_numpy(),
        axis=1
    )

    accuracy = np.mean(
        actual_outcomes == predicted_outcomes
    )

    probabilities = valid[
        [
            "prob_home_win",
            "prob_draw",
            "prob_away_win"
        ]
    ].to_numpy()

    # Log Loss

    epsilon = 1e-15

    actual_probabilities = probabilities[
        np.arange(len(actual_outcomes)),
        actual_outcomes
    ]

    log_loss = -np.mean(
        np.log(
            np.clip(
                actual_probabilities,
                epsilon,
                1 - epsilon
            )
        )
    )

    # Multiclass Brier Score

    one_hot = np.eye(3)[actual_outcomes]

    brier_score = np.mean(
        np.sum(
            (probabilities - one_hot) ** 2,
            axis=1
        )
    )

    # Confusion Matrix

    cm = confusion_matrix(
        actual_outcomes,
        predicted_outcomes,
        labels=[0, 1, 2]
    )

    evaluation = pd.DataFrame([{
        "matches_evaluated": len(valid),
        "MAE_home": mae_home,
        "MAE_away": mae_away,
        "RMSE_home": rmse_home,
        "RMSE_away": rmse_away,
        "Accuracy": accuracy,
        "Log_Loss": log_loss,
        "Brier_Score": brier_score
    }])

    evaluation.to_csv(
        OUT / "model_evaluation.csv",
        index=False
    )

    confusion = pd.DataFrame(
        cm,
        index=["Actual Home Win", "Actual Draw", "Actual Away Win"],
        columns=["Predicted Home Win", "Predicted Draw", "Predicted Away Win"]
    )

    confusion.to_csv(
        OUT / "confusion_matrix.csv"
    )

    print("\n========== MODEL EVALUATION ==========")

    print(evaluation.to_string(index=False))

    print("\nCONFUSION MATRIX")

    print(confusion)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\nWORLD CUP 2026 - POISSON FOOTBALL ANALYTICS")

    history = load_history()
    fixtures = load_fixtures()

    predictions = []
    probability_rows = []
    top_score_rows = []

    for _, row in fixtures.iterrows():

        prediction, matrix, top_scores = predict_match(
            history, row
        )

        predictions.append(prediction)

        for i in range(matrix.shape[0]):

            for j in range(matrix.shape[1]):

                probability_rows.append({
                    "date": row["date"],
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "home_goals": i,
                    "away_goals": j,
                    "probability": matrix[i, j]
                })

        for rank, score in enumerate(top_scores, start=1):

            top_score_rows.append({
                "date": row["date"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "rank": rank,
                "score": score["score"],
                "probability": score["probability"]
            })

    result = pd.DataFrame(predictions)

    result.to_csv(
        OUT / "knockout_predictions.csv",
        index=False
    )

    probability_df = pd.DataFrame(
        probability_rows
    )

    probability_df.to_csv(
        OUT / "probability_matrix.csv",
        index=False
    )

    top_scores_df = pd.DataFrame(
        top_score_rows
    )

    top_scores_df.to_csv(
        OUT / "top_scorelines.csv",
        index=False
    )

    print("\n========== MATCH PREDICTIONS ==========")

    columns = [
        "stage",
        "home_team",
        "away_team",
        "lambda_home",
        "lambda_away",
        "prob_home_win",
        "prob_draw",
        "prob_away_win",
        "most_likely_score"
    ]

    print(
        result[columns].to_string(index=False)
    )

    print("\n========== TOP 5 SCORELINES ==========")

    print(
        top_scores_df.to_string(index=False)
    )

    evaluate_model(result)

    print("\n========== GENERATED FILES ==========")

    print(f"Predictions: {OUT / 'knockout_predictions.csv'}")
    print(f"Probabilities: {OUT / 'probability_matrix.csv'}")
    print(f"Top scores: {OUT / 'top_scorelines.csv'}")
    print(f"Evaluation: {OUT / 'model_evaluation.csv'}")
    print(f"Confusion matrix: {OUT / 'confusion_matrix.csv'}")

    print("\nProcess completed successfully!")


if __name__ == "__main__":
    main()