# ============================================================
# evaluate_old_model_on_new100.py
#
# Train predictive failure-mechanism models on the old 200 rays,
# then test them on the new held-out 100 rays.
#
# Required files in same folder:
#   direction_analysis_200.csv
#   new100_direction_analysis_tau03.csv
#
# Main task:
#   old 200 -> train model
#   new 100 -> test accuracy
#
# ============================================================

import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)


# ------------------------------------------------------------
# File paths
# ------------------------------------------------------------

OLD_PATH = Path("direction_analysis_200.csv")
NEW_PATH = Path("new100_direction_analysis_tau03.csv")

OUTDIR = Path("old_model_on_new100_outputs")
OUTDIR.mkdir(exist_ok=True)


# ------------------------------------------------------------
# Feature sets
# ------------------------------------------------------------

RAW_FEATURES = [
    "d_a_x",
    "d_b_x",
    "d_a_y",
    "d_b_y",
    "d_c_y",
    "d_a_z",
    "d_b_z",
    "d_norm",
    "d_max_abs",
]

SENSITIVITY_FEATURES = [
    "k_prime0",
    "z_star_prime0",
    "x2_nonzero_prime0",
    "alpha_nonzero_prime0",
]

RAW_PLUS_SENSITIVITY_FEATURES = RAW_FEATURES + SENSITIVITY_FEATURES

# The sparse formula / sensitivity-only model should use these.
SPARSE_FORMULA_FEATURES = SENSITIVITY_FEATURES


# ------------------------------------------------------------
# Labels
# ------------------------------------------------------------

STABLE_LABEL = "stable nonzero fixed-point collapse"
STAT_LABEL = "statistical / attractor reorganisation"

# Positive class convention:
#   y = 1 means stable nonzero fixed-point collapse
#   y = 0 means statistical / attractor reorganisation


def load_and_prepare(path):
    df = pd.read_csv(path)

    # Keep only the two main mechanisms.
    # Exclude blow-up because it is only one/few cases and was not part of
    # the binary mechanism classifier.
    df = df[df["failure_mechanism"].isin([STABLE_LABEL, STAT_LABEL])].copy()

    df["y"] = (df["failure_mechanism"] == STABLE_LABEL).astype(int)

    return df


def check_columns(df, features, name):
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(
            f"{name} is missing columns:\n{missing}\n\n"
            f"Available columns are:\n{list(df.columns)}"
        )


def evaluate_model(model_name, model, X_train, y_train, X_test, y_test, test_df):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])

    print("\n" + "=" * 80)
    print(model_name)
    print("=" * 80)
    print(f"Held-out new100 accuracy: {acc:.4f}")
    print("\nConfusion matrix, rows=true, cols=pred, labels=[statistical, stable]:")
    print(cm)
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            pred,
            labels=[0, 1],
            target_names=["statistical / attractor reorganisation", "stable nonzero collapse"],
            zero_division=0,
        )
    )

    out = test_df[["seed", "failure_mechanism", "y"]].copy()
    out["prediction"] = pred
    out["prediction_label"] = np.where(pred == 1, STABLE_LABEL, STAT_LABEL)
    out["correct"] = out["prediction"] == out["y"]
    out["model"] = model_name

    return {
        "model": model_name,
        "accuracy": acc,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "test_stable_count": int(np.sum(y_test == 1)),
        "test_statistical_count": int(np.sum(y_test == 0)),
        "cm_true_stat_pred_stat": int(cm[0, 0]),
        "cm_true_stat_pred_stable": int(cm[0, 1]),
        "cm_true_stable_pred_stat": int(cm[1, 0]),
        "cm_true_stable_pred_stable": int(cm[1, 1]),
    }, out, model


def get_feature_names_after_poly(features):
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly.fit(np.zeros((1, len(features))))
    return poly.get_feature_names_out(features)


def export_sparse_formula(model, features, filename):
    """
    Export coefficients of the sparse polynomial logistic model.

    Pipeline structure:
      StandardScaler -> PolynomialFeatures -> LogisticRegression

    Important:
      The coefficients are in standardised sensitivity variables.
    """
    scaler = model.named_steps["scaler"]
    poly = model.named_steps["poly"]
    clf = model.named_steps["clf"]

    feature_names = poly.get_feature_names_out(features)
    coefs = clf.coef_[0]
    intercept = clf.intercept_[0]

    coef_df = pd.DataFrame({
        "term": feature_names,
        "coefficient": coefs,
        "abs_coefficient": np.abs(coefs),
    }).sort_values("abs_coefficient", ascending=False)

    coef_df = coef_df[coef_df["abs_coefficient"] > 1e-10].copy()

    scaler_df = pd.DataFrame({
        "feature": features,
        "old_train_mean": scaler.mean_,
        "old_train_scale": scaler.scale_,
    })

    coef_df.to_csv(OUTDIR / filename, index=False)
    scaler_df.to_csv(OUTDIR / filename.replace(".csv", "_standardisation.csv"), index=False)

    print("\nSparse polynomial formula terms:")
    print(f"Intercept: {intercept:.6f}")
    print(coef_df.to_string(index=False))

    return coef_df, scaler_df


def main():
    if not OLD_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {OLD_PATH}.\n"
            "Put direction_analysis_200.csv in this folder."
        )

    if not NEW_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {NEW_PATH}.\n"
            "Put new100_direction_analysis_tau03.csv in this folder."
        )

    old_df = load_and_prepare(OLD_PATH)
    new_df = load_and_prepare(NEW_PATH)

    print("=" * 80)
    print("Data loaded")
    print("=" * 80)
    print(f"Old training rows after excluding blow-up/other: {len(old_df)}")
    print(old_df["failure_mechanism"].value_counts())
    print()
    print(f"New held-out rows after excluding blow-up/other: {len(new_df)}")
    print(new_df["failure_mechanism"].value_counts())

    # Check columns
    for feature_set, name in [
        (RAW_FEATURES, "raw features"),
        (SENSITIVITY_FEATURES, "sensitivity features"),
        (RAW_PLUS_SENSITIVITY_FEATURES, "raw + sensitivity features"),
    ]:
        check_columns(old_df, feature_set, f"old_df {name}")
        check_columns(new_df, feature_set, f"new_df {name}")

    y_train = old_df["y"].to_numpy()
    y_test = new_df["y"].to_numpy()

    results = []
    prediction_tables = []

    # ------------------------------------------------------------
    # 1. Majority baseline trained on old data
    # ------------------------------------------------------------
    X_train_dummy = np.zeros((len(old_df), 1))
    X_test_dummy = np.zeros((len(new_df), 1))

    majority = DummyClassifier(strategy="most_frequent")

    row, preds, fitted = evaluate_model(
        "majority_baseline_old_train",
        majority,
        X_train_dummy,
        y_train,
        X_test_dummy,
        y_test,
        new_df,
    )
    results.append(row)
    prediction_tables.append(preds)

    # ------------------------------------------------------------
    # 2. Raw direction logistic model
    # ------------------------------------------------------------
    raw_logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=10000, solver="lbfgs")),
    ])

    row, preds, fitted_raw_logistic = evaluate_model(
        "raw_direction_logistic_old_train",
        raw_logistic,
        old_df[RAW_FEATURES],
        y_train,
        new_df[RAW_FEATURES],
        y_test,
        new_df,
    )
    results.append(row)
    prediction_tables.append(preds)

    # ------------------------------------------------------------
    # 3. Sensitivity-only logistic model
    # ------------------------------------------------------------
    sensitivity_logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=10000, solver="lbfgs")),
    ])

    row, preds, fitted_sensitivity_logistic = evaluate_model(
        "sensitivity_logistic_old_train",
        sensitivity_logistic,
        old_df[SENSITIVITY_FEATURES],
        y_train,
        new_df[SENSITIVITY_FEATURES],
        y_test,
        new_df,
    )
    results.append(row)
    prediction_tables.append(preds)

    # ------------------------------------------------------------
    # 4. Raw + sensitivity logistic model
    # ------------------------------------------------------------
    raw_plus_sensitivity_logistic = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=10000, solver="lbfgs")),
    ])

    row, preds, fitted_raw_plus_sensitivity = evaluate_model(
        "raw_plus_sensitivity_logistic_old_train",
        raw_plus_sensitivity_logistic,
        old_df[RAW_PLUS_SENSITIVITY_FEATURES],
        y_train,
        new_df[RAW_PLUS_SENSITIVITY_FEATURES],
        y_test,
        new_df,
    )
    results.append(row)
    prediction_tables.append(preds)

    # ------------------------------------------------------------
    # 5. Sparse nonlinear sensitivity formula
    #
    # This is the key one:
    #   standardise sensitivities on old 200
    #   build quadratic terms
    #   train sparse L1 logistic model on old 200
    #   test on new 100
    # ------------------------------------------------------------
    sparse_formula = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("clf", LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=2.0,
            max_iter=10000,
            random_state=0,
        )),
    ])

    row, preds, fitted_sparse_formula = evaluate_model(
        "sparse_quadratic_sensitivity_formula_old_train",
        sparse_formula,
        old_df[SPARSE_FORMULA_FEATURES],
        y_train,
        new_df[SPARSE_FORMULA_FEATURES],
        y_test,
        new_df,
    )
    results.append(row)
    prediction_tables.append(preds)

    export_sparse_formula(
        fitted_sparse_formula,
        SPARSE_FORMULA_FEATURES,
        "sparse_quadratic_formula_terms_old_train.csv",
    )

    # ------------------------------------------------------------
    # 6. Random forest comparison, not the main story
    # ------------------------------------------------------------
    rf = RandomForestClassifier(
        n_estimators=500,
        random_state=0,
        class_weight="balanced",
        min_samples_leaf=3,
    )

    row, preds, fitted_rf = evaluate_model(
        "random_forest_raw_plus_sensitivity_old_train",
        rf,
        old_df[RAW_PLUS_SENSITIVITY_FEATURES],
        y_train,
        new_df[RAW_PLUS_SENSITIVITY_FEATURES],
        y_test,
        new_df,
    )
    results.append(row)
    prediction_tables.append(preds)

    # ------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------
    results_df = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    results_df.to_csv(OUTDIR / "heldout_new100_accuracy_summary.csv", index=False)

    all_preds = pd.concat(prediction_tables, ignore_index=True)
    all_preds.to_csv(OUTDIR / "heldout_new100_predictions_by_model.csv", index=False)

    print("\n" + "=" * 80)
    print("FINAL HELD-OUT ACCURACY SUMMARY")
    print("=" * 80)
    print(results_df.to_string(index=False))

    print("\nSaved:")
    print(f"  {OUTDIR / 'heldout_new100_accuracy_summary.csv'}")
    print(f"  {OUTDIR / 'heldout_new100_predictions_by_model.csv'}")
    print(f"  {OUTDIR / 'sparse_quadratic_formula_terms_old_train.csv'}")
    print(f"  {OUTDIR / 'sparse_quadratic_formula_terms_old_train_standardisation.csv'}")


if __name__ == "__main__":
    main()