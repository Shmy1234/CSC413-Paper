"""Reproduce the constant, persistence and seasonal forecasting baselines.

Fit reference statistics using training data, select cutoffs on validation,
and evaluate fixed forecasts on test data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, precision_score, recall_score, f1_score,
                             precision_recall_curve, mean_absolute_error, mean_squared_error,
                             confusion_matrix)

SEASONAL_WINDOW = 14


def evaluate_classification(labels, scores, cutoff):
    """Calculate AP from scores and precision, recall and F1 from thresholded predictions."""
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores).reshape(-1)

    assert labels.shape == scores.shape
    assert np.isin(labels, [0, 1]).all()
    assert np.isfinite(scores).all()

    predictions = (scores >= cutoff).astype(int)

    return {
        "ap": average_precision_score(labels, scores),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels, predictions, zero_division=0
        )
    }


def evaluate_regression(actual, predictions):
    """Calculate MAE and RMSE in the original activity units."""
    actual = np.asarray(actual).reshape(-1)
    predictions = np.asarray(predictions).reshape(-1)

    assert actual.shape == predictions.shape
    assert np.isfinite(actual).all()
    assert np.isfinite(predictions).all()

    return {
        "mae": mean_absolute_error(actual, predictions),
        "rmse": np.sqrt(
            mean_squared_error(actual, predictions)
        )
    }


def select_cutoff(labels, scores):
    """Find the score cutoff that maximizes validation F1."""
    labels = np.asarray(labels).reshape(-1)
    scores = np.asarray(scores).reshape(-1)

    precision, recall, cutoffs = precision_recall_curve(
        labels, scores
    )

    f1_values = (2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12))
    best_index = np.argmax(f1_values)

    return float(cutoffs[best_index])


def inverse_activity(standardized_activity, mean, std):
    """Convert standardized log activity back to its original units."""
    standardized_activity = np.asarray(
        standardized_activity,
        dtype=np.float64
    )

    return np.expm1(standardized_activity * std + mean)


def persistence_predict(data, mean, std):
    """Forecast using the most recent valid observation in each input sequence."""
    X = data["X"]
    lengths = data["lengths"]

    num_samples = len(X)

    predicted_standardized = np.zeros(
        num_samples,
        dtype=np.float64
    )

    selected_indices = np.zeros(
        num_samples,
        dtype=np.int64
    )

    for i in range(num_samples):
        length = int(lengths[i])
        history = X[i, :length, :]
        valid_indices = np.flatnonzero(history[:, 1] == 0)
        assert len(valid_indices) > 0

        last_valid_index = valid_indices[-1]
        predicted_standardized[i] = (history[last_valid_index, 0])
        selected_indices[i] = last_valid_index

    predicted_activity = inverse_activity(predicted_standardized, mean, std)
    predicted_activity = np.maximum(predicted_activity, 0.0)

    standardized_thresholds = (np.log1p(data["threshold"]) - mean) / std
    classification_scores = (predicted_standardized - standardized_thresholds)

    return {
        "scores": classification_scores,
        "activity": predicted_activity,
        "standardized_activity": predicted_standardized,
        "selected_indices": selected_indices
    }


def calendar_day(dates):
    """Map dates to a common leap year for consistent seasonal comparisons."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    reference_dates = pd.to_datetime(dates.strftime("2000-%m-%d"), format="%Y-%m-%d")

    return reference_dates.dayofyear.to_numpy()


def seasonal_predict(data, reference, window=14):
    """Forecast from nearby calendar dates at the same station and season in training data."""
    targets = pd.DataFrame({
        "station": data["station"],
        "season": data["season"],
        "calendar_day": calendar_day(data["date"])
    })

    unique_targets = targets.drop_duplicates()

    reference_groups = {
        key: group
        for key, group in reference.groupby(["station", "season"])
    }

    lookup = {}

    for row in unique_targets.itertuples(index=False):
        key = (row.station, row.season, row.calendar_day)

        group = reference_groups[(row.station, row.season)]

        nearby = group[(group["calendar_day"] - row.calendar_day).abs() <= window]

        used_fallback = (len(nearby) == 0)

        if used_fallback:
            nearby = group

        assert len(nearby) > 0

        probability = float(nearby["y_cls"].mean())

        activity = float(nearby["activity_rate"].mean())

        lookup[key] = (probability, activity, len(nearby), used_fallback)

    results = [lookup[(row.station, row.season, row.calendar_day)]
        for row in targets.itertuples(index=False)
    ]

    return {
        "scores": np.array(
            [r[0] for r in results],
            dtype=np.float64
        ),

        "activity": np.array(
            [r[1] for r in results],
            dtype=np.float64
        ),

        "reference_counts": np.array(
            [r[2] for r in results],
            dtype=np.int64
        ),

        "used_fallback": np.array(
            [r[3] for r in results],
            dtype=bool
        )
    }


def create_prediction_table(data, scores, cutoff, predicted_activity=None):
    """Combine forecasts, actual targets and sample metadata into a table."""
    scores = np.asarray(scores).reshape(-1)

    table = pd.DataFrame({
        "station": data["station"],
        "date": data["date"],
        "season": data["season"],
        "length": data["lengths"],
        "actual_label": data["y_cls"].reshape(-1).astype(int),
        "classification_score": scores,
        "cutoff": cutoff,
        "predicted_label": (scores >= cutoff).astype(int),
        "threshold": data["threshold"],
        "actual_activity": data["actual_activity"]
    })

    if predicted_activity is not None:
        table["predicted_activity"] = np.asarray(predicted_activity).reshape(-1)

    return table


def load_arrays(path):
    """Load all arrays from a processed NPZ file."""
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def predict_all(data, constant_score, mean, std, reference):
    """Generate constant, persistence and seasonal forecasts for a dataset split."""
    return {
        "constant": {"scores": np.full(len(data["X"]), constant_score, dtype=np.float64)},
        "persistence": persistence_predict(data, mean, std),
        "seasonal": seasonal_predict(data, reference, window=SEASONAL_WINDOW),
    }


def verify_predictions(data, forecasts):
    """Check forecast shapes, numerical validity and historical observation selection."""
    n = len(data["X"])

    for name, result in forecasts.items():
        assert result["scores"].shape == (n,)
        assert np.isfinite(result["scores"]).all()

        if "activity" in result:
            assert result["activity"].shape == (n,)
            assert np.isfinite(result["activity"]).all()
            assert (result["activity"] >= 0).all()

    seasonal = forecasts["seasonal"]

    assert ((seasonal["scores"] >= 0) & (seasonal["scores"] <= 1)).all()
    assert (seasonal["reference_counts"] > 0).all()

    persistence = forecasts["persistence"]

    for i, idx in enumerate(persistence["selected_indices"]):
        length = data["lengths"][i]
        history = data["X"][i, :length]
        assert 0 <= idx < length
        assert history[idx, 1] == 0
        assert (history[idx + 1:, 1] == 1).all()
        assert np.isclose(persistence["standardized_activity"][i], history[idx, 0])


def summarize(data, forecasts, cutoffs):
    """Collect classification and regression metrics for the three baselines."""
    rows = []

    for name, result in forecasts.items():
        metrics = evaluate_classification(data["y_cls"], result["scores"], cutoffs[name])

        if "activity" in result:
            metrics.update(evaluate_regression(data["actual_activity"], result["activity"]))

        rows.append({"model": name.capitalize(), "cutoff": cutoffs[name], **metrics})

    return pd.DataFrame(rows)


def save_test_predictions(data, forecasts, cutoffs, output_dir):
    """Save aligned test prediction tables and confusion matrices for each of the three baselines."""
    for name, result in forecasts.items():
        table = create_prediction_table(data, result["scores"], cutoffs[name], result.get("activity"))

        if name == "persistence":
            table["selected_history_index"] = result["selected_indices"]

        elif name == "seasonal":
            table["reference_count"] = result["reference_counts"]
            table["used_fallback"] = result["used_fallback"]

        assert len(table) == len(data["X"])
        assert not table.duplicated(subset=["station", "date"]).any()
        assert np.array_equal(table["station"].to_numpy(), data["station"])
        assert np.array_equal(table["date"].to_numpy(), data["date"])

        table.to_csv(output_dir / f"{name}_predictions.csv", index=False)
        matrix = confusion_matrix(table["actual_label"], table["predicted_label"], labels=[0, 1])
        assert matrix.sum() == len(table)

        pd.DataFrame(matrix, index=["actual_0", "actual_1"],
                             columns=["predicted_0", "predicted_1"]).to_csv(output_dir / f"{name}_confusion.csv")


def run(processed_dir, output_dir):
    """Run the baseline pipeline, select validation cutoffs and save final results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train = load_arrays(processed_dir / "train.npz")
    validation = load_arrays(processed_dir / "validation.npz")

    with (processed_dir / "normalization.json").open() as file:
        normalization = json.load(file)

    mean, std = normalization["mean"], normalization["std"]
    assert std > 0
    assert normalization["feature_order"] == ["feature_activity", "feature_missing", "feature_threshold"]

    reference = pd.read_csv(processed_dir / "cleaned_train.csv", parse_dates=["date"])
    reference["calendar_day"] = calendar_day(reference["date"])

    assert reference["year"].between(2006, 2019).all()
    assert np.isfinite(reference["activity_rate"]).all()
    assert np.isin(reference["y_cls"], [0, 1]).all()

    constant_score = float(train["y_cls"].mean(dtype=np.float64))
    val_forecasts = predict_all(validation, constant_score, mean, std, reference)
    verify_predictions(validation, val_forecasts)

    cutoffs = {name: select_cutoff(validation["y_cls"], result["scores"])
               for name, result in val_forecasts.items()}

    val_summary = summarize(validation, val_forecasts, cutoffs)
    assert np.isclose(val_summary.loc[0, "ap"], validation["y_cls"].mean(dtype=np.float64))

    val_summary.to_csv(output_dir / "validation_metrics.csv", index=False)

    settings = {
        "constant_score": constant_score,
        "persistence_method": "most recent valid historical observation",
        "persistence_score": "standardized activity minus standardized threshold",
        "seasonal_window_days": SEASONAL_WINDOW,
        "seasonal_reference": "cleaned_train.csv",
        "seasonal_reference_year": 2000,
        "seasonal_classification": "historical positive frequency",
        "seasonal_regression": "historical mean activity",
        "seasonal_fallback": "same station and season training observations",
        "cutoff_selection": "maximum validation F1",
        "cutoffs": cutoffs,
    }

    with (output_dir / "settings.json").open("w") as file:
        json.dump(settings, file, indent=4)

    # Only evaluate test data after the validation cutoffs are fixed.
    test = load_arrays(processed_dir / "test.npz")
    test_forecasts = predict_all(test, constant_score, mean, std, reference)
    verify_predictions(test, test_forecasts)
    test_summary = summarize(test, test_forecasts, cutoffs)
    assert np.isclose(test_summary.loc[0, "ap"], test["y_cls"].mean(dtype=np.float64))

    test_summary.to_csv(output_dir / "test_metrics.csv", index=False)
    save_test_predictions(test, test_forecasts, cutoffs, output_dir)

    combined = pd.concat([val_summary.assign(split="validation"), test_summary.assign(split="test")], ignore_index=True)
    combined = combined[["split", "model", "cutoff", "ap", "precision", "recall", "f1", "mae", "rmse"]]
    combined.to_csv(output_dir / "all_metrics.csv", index=False)

    print(combined.round(4).to_string(index=False))
    print(f"Results saved to {output_dir}")


# Starting here
def main():
    """Read command line arguments and launch the baseline pipeline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.processed_dir, args.output_dir)


if __name__ == "__main__":
    main()
