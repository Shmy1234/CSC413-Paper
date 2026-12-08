import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


YEARS = {"train": list(range(2006, 2020)),
         "validation": list(range(2020, 2023)),
         "test": list(range(2023, 2026))}
SPRING_NIGHTS = 92
FALL_NIGHTS = 108
NUM_STATIONS = 10
MAX_MISSING_FRACTION = 0.05
MIN_STATION_COVERAGE = 0.95
ACTIVITY_PERCENTILE = 0.90
MIN_SEQUENCE_LENGTH = 7
MAX_SEQUENCE_LENGTH = 14
MIN_INPUT_COVERAGE = 0.75
RANDOM_SEED = 42
SEEDS = {name: RANDOM_SEED + i for i, name in enumerate(YEARS)}
REQUIRED_COLUMNS = ["station", "date", "period", "period_length", "traffic",
                    "fraction_missing", "fraction_filled"]
FEATURE_COLUMNS = ["feature_activity", "feature_missing", "feature_threshold"]
GROUP_COLUMNS = ["station", "year", "season"]


def load_yearly_data(daily_dir, years):
    """Read the required columns from each yearly CSV in chronological order."""
    frames = [pd.read_csv(daily_dir / f"{year}-daily.csv", usecols=REQUIRED_COLUMNS)
              for year in years]
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def filter_observations(raw_df):
    """Keep seasonal nighttime rows."""
    night = raw_df.loc[raw_df["period"] == "night"].copy()
    month, day = night["date"].dt.month, night["date"].dt.day
    spring = month.between(3, 5)
    fall = ((month == 8) & (day >= 15)) | month.between(9, 11)
    df = night.loc[spring | fall].copy()
    df["season"] = np.where(df["date"].dt.month.between(3, 5), "spring", "fall")
    df["year"] = df["date"].dt.year
    df["is_valid"] = (
        np.isfinite(df["traffic"]) & (df["traffic"] >= 0)
        & np.isfinite(df["period_length"]) & (df["period_length"] > 0)
        & np.isfinite(df["fraction_missing"]) & df["fraction_missing"].between(0, 1)
        & (df["fraction_missing"] <= MAX_MISSING_FRACTION)
    )
    return df


def select_stations(train):
    """Rank stations by valid coverage over the training calendar."""
    expected = len(YEARS["train"]) * (SPRING_NIGHTS + FALL_NIGHTS)
    coverage = (train.groupby("station")["is_valid"].sum() / expected)
    eligible = coverage.rename("valid_coverage").reset_index()
    eligible = eligible.loc[eligible["valid_coverage"] >= MIN_STATION_COVERAGE]
    eligible = eligible.sort_values(["valid_coverage", "station"], ascending=[False, True])
    assert len(eligible) >= NUM_STATIONS, "Not enough eligible stations."
    return eligible.head(NUM_STATIONS)["station"].tolist()


def calculate_activity(df, stations):
    """Select stations and calculate rates for valid measurements."""
    df = df.loc[df["station"].isin(stations)].copy()
    df = df.sort_values(["station", "date"]).reset_index(drop=True)
    df["activity_rate"] = np.nan
    valid = df["is_valid"]
    df.loc[valid, "activity_rate"] = (
        df.loc[valid, "traffic"] / df.loc[valid, "period_length"]
    )
    assert np.isfinite(df.loc[valid, "activity_rate"]).all()
    assert (df.loc[valid, "activity_rate"] >= 0).all()
    assert df.loc[~valid, "activity_rate"].isna().all()
    return df


def fit_training_statistics(train):
    """Fit station thresholds and pooled log normalization using training."""
    thresholds = (train.loc[train["is_valid"]].groupby("station")["activity_rate"]
                  .quantile(ACTIVITY_PERCENTILE))
    log_activity = np.log1p(train["activity_rate"])
    mean = float(log_activity.mean())
    std = float(log_activity.std(ddof=0))
    assert len(thresholds) == NUM_STATIONS
    assert np.isfinite(thresholds).all() and (thresholds > 0).all()
    assert np.isfinite(mean) and np.isfinite(std) and std > 0
    return thresholds, mean, std


def transform_nightly_observations(df, thresholds, mean, std):
    """Apply fitted statistics to every chronological split."""
    df = df.copy()
    df["threshold"] = df["station"].map(thresholds)
    df["log_activity"] = np.log1p(df["activity_rate"])
    df["standardized_activity"] = (df["log_activity"] - mean) / std
    df["feature_activity"] = df["standardized_activity"].fillna(0.0)
    df["feature_missing"] = (~df["is_valid"]).astype(np.int64)
    df["feature_threshold"] = (np.log1p(df["threshold"]) - mean) / std
    df["y_reg"] = df["standardized_activity"]
    df["y_cls"] = np.nan
    valid = df["is_valid"]
    df.loc[valid, "y_cls"] = (df.loc[valid, "activity_rate"] >
                               df.loc[valid, "threshold"]).astype(np.int64)
    return df


def verify_prepared_data(df, expected_years, selected_stations):
    """Check feature validity and missing target encoding."""
    valid_mask = df["is_valid"]
    invalid_mask = ~valid_mask
    assert set(df['station'].unique()).issubset(set(selected_stations))
    assert set(df['year'].unique()).issubset(set(expected_years))
    assert df.duplicated(subset=['station', 'date']).sum() == 0
    assert np.isfinite(df[FEATURE_COLUMNS].to_numpy()).all()
    assert (df.loc[valid_mask, 'feature_missing'] == 0).all()
    assert (df.loc[invalid_mask, 'feature_missing'] == 1).all()
    assert (df.loc[invalid_mask, 'feature_activity'] == 0).all()
    assert df.loc[invalid_mask, ['y_cls', 'y_reg']].isna().all().all()
    assert df.loc[valid_mask, ['y_cls', 'y_reg']].notna().all().all()
    assert set(df.loc[valid_mask, 'y_cls'].unique()).issubset({0, 1})
    assert np.isfinite(df.loc[valid_mask, 'y_reg']).all()
    print("All verification checks passed.")


def create_seasonal_calendar(years):
    """Build the spring and fall calendar for each year."""
    calendars = []
    for year in years:
        spring_dates = pd.date_range(start=f'{year}-03-01', end=f'{year}-05-31', freq='D')
        fall_dates = pd.date_range(start=f'{year}-08-15', end=f'{year}-11-30', freq='D')
        calendars.extend(spring_dates)
        calendars.extend(fall_dates)

    return pd.DatetimeIndex(calendars)


def verify_calendar(df, years, stations):
    """Reject missing, duplicate or unexpected dates in the calendar."""
    calendar = create_seasonal_calendar(years)
    assert len(calendar) == len(years) * (SPRING_NIGHTS + FALL_NIGHTS)
    expected = pd.MultiIndex.from_product([stations, calendar], names=["station", "date"])
    actual = pd.MultiIndex.from_frame(df[["station", "date"]])
    assert actual.is_unique
    assert expected.difference(actual).empty, "Missing calendar dates."
    assert actual.difference(expected).empty, "Unexpected calendar dates."
    df = df.sort_values(GROUP_COLUMNS + ["date"]).reset_index(drop=True)
    differences = df.groupby(GROUP_COLUMNS)["date"].diff().dropna()
    assert (differences == pd.Timedelta(days=1)).all()
    sizes = df.groupby(GROUP_COLUMNS).size().reset_index(name="nights")
    assert (sizes["nights"] == sizes["season"].map({"spring": SPRING_NIGHTS,
                                                    "fall": FALL_NIGHTS})).all()
    return df


def construct_sequences(df, seed=RANDOM_SEED):
    """Select one eligible history per valid target."""
    rng = np.random.default_rng(seed)
    samples = []
    statistics = {
        "total_nights": 0,
        "insufficient_history": 0,
        "invalid_targets": 0,
        "insufficient_coverage": 0,
        "created_samples": 0
    }
    for _, group in df.groupby(
        GROUP_COLUMNS,
        sort=True
    ):
        group = group.sort_values('date').reset_index(drop=True)
        features = group[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        validity = group['is_valid'].to_numpy(dtype=bool)
        statistics["total_nights"] += len(group)
        for target_idx in range(len(group)):

            if target_idx < MIN_SEQUENCE_LENGTH:
                statistics["insufficient_history"] += 1
                continue

            if not validity[target_idx]:
                statistics["invalid_targets"] += 1
                continue

            maximum_length = min(MAX_SEQUENCE_LENGTH, target_idx)
            eligible_lengths = []

            for length in range(
                MIN_SEQUENCE_LENGTH,
                maximum_length + 1
            ):
                start_idx = target_idx - length
                historical_validity = validity[start_idx:target_idx]
                coverage = historical_validity.mean()
                if coverage >= MIN_INPUT_COVERAGE:
                    eligible_lengths.append(length)

            if not eligible_lengths:
                statistics["insufficient_coverage"] += 1
                continue

            length = int(rng.choice(eligible_lengths))
            start_idx = target_idx - length

            sequence = features[start_idx:target_idx].copy()

            target = group.iloc[target_idx]

            sample = {
                "X": sequence,
                "length": length,
                "y_cls": int(target["y_cls"]),
                "y_reg": float(target["y_reg"]),
                "station": target["station"],
                "date": target["date"],
                "threshold": float(
                    target["threshold"]
                ),
                "actual_activity": float(
                    target["activity_rate"]
                ),
                "input_start_date": group.iloc[
                    start_idx
                ]["date"],
                "input_end_date": group.iloc[
                    target_idx - 1
                ]["date"],
                "input_coverage": float(
                    validity[
                        start_idx:target_idx
                    ].mean()
                ),
                "year": int(target["year"]),
                "season": target["season"]
            }
            samples.append(sample)
            statistics["created_samples"] += 1

    return samples, statistics


def verify_sequences(samples, prepared_df, LOG_ACTIVITY_MEAN, LOG_ACTIVITY_STD):
    """Check every sample against source dates, features and targets."""
    assert len(samples) > 0
    source = prepared_df.set_index(['station', 'date'], verify_integrity=True)
    seen_targets = set()
    lengths_found = set()
    for sample in samples:
        X = sample["X"]
        length = sample["length"]
        lengths_found.add(length)

        assert MIN_SEQUENCE_LENGTH <= length
        assert length <= MAX_SEQUENCE_LENGTH
        assert X.shape == (length, len(FEATURE_COLUMNS))
        assert X.dtype == np.float32

        assert np.isfinite(X).all()
        assert np.isfinite(sample["y_reg"])
        assert sample["y_cls"] in [0, 1]
        assert np.isfinite(sample['actual_activity'])
        assert sample["actual_activity"] >= 0

        assert sample['date'] - sample['input_end_date'] == pd.Timedelta(days=1)

        assert sample['input_end_date'] - sample['input_start_date'] == pd.Timedelta(days=length - 1)

        assert np.isin(X[:, 1], [0, 1]).all()
        coverage = 1.0 - X[:, 1].mean(dtype=np.float64)
        assert coverage >= MIN_INPUT_COVERAGE
        assert np.isclose(coverage, sample['input_coverage'])

        assert (X[X[:, 1] == 1, 0] == 0).all()

        assert np.allclose(X[:, 2], X[0, 2])

        expected_threshold_feature = (
            np.log1p(sample["threshold"]) -
            LOG_ACTIVITY_MEAN
        ) / LOG_ACTIVITY_STD
        assert np.allclose(X[:, 2], expected_threshold_feature)

        expected_class = int(sample['actual_activity'] > sample['threshold'])
        assert sample['y_cls'] == expected_class

        expected_regression = (
            np.log1p(sample["actual_activity"]) -
            LOG_ACTIVITY_MEAN
        ) / LOG_ACTIVITY_STD
        assert np.isclose(sample['y_reg'], expected_regression)

        target_key = (sample['station'], sample['date'])
        target_row = source.loc[target_key]
        assert bool(target_row["is_valid"])
        assert np.isclose(target_row['activity_rate'], sample['actual_activity'])

        history_dates = pd.date_range(
            end=sample["date"] - pd.Timedelta(days=1),
            periods=length,
            freq="D"
        )
        history_index = pd.MultiIndex.from_product(
            [[sample["station"]], history_dates],
            names=["station", "date"]
        )
        history = source.loc[history_index]
        assert (history['year'] == sample['year']).all()
        assert (history['season'] == sample['season']).all()
        expected_features = history[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        assert np.array_equal(X, expected_features)

        assert target_key not in seen_targets
        seen_targets.add(target_key)

    assert lengths_found == set(range(MIN_SEQUENCE_LENGTH, MAX_SEQUENCE_LENGTH + 1))
    print("Samples verified:", len(samples))
    print('Sequence lengths present:', sorted(lengths_found))
    print("All sequence verification checks passed.")


def create_padded_arrays(samples):
    """Right pad histories and retain aligned targets and metadata."""
    n = len(samples)
    X = np.zeros((n, MAX_SEQUENCE_LENGTH, len(FEATURE_COLUMNS)), dtype=np.float32)
    lengths = np.array([sample["length"] for sample in samples], dtype=np.int64)
    for i, sample in enumerate(samples):
        X[i, :lengths[i], :] = sample["X"]
    arrays = {"X": X, "lengths": lengths}
    for key in ("y_cls", "y_reg"):
        arrays[key] = np.array([sample[key] for sample in samples], dtype=np.float32).reshape(n, 1)
    for key in ("station", "season"):
        arrays[key] = np.array([sample[key] for sample in samples], dtype=str)
    for key in ("date", "input_start_date", "input_end_date"):
        arrays[key] = np.array([sample[key].strftime("%Y-%m-%d") for sample in samples], dtype=str)
    for key in ("threshold", "actual_activity", "input_coverage"):
        arrays[key] = np.array([sample[key] for sample in samples], dtype=np.float64)
    arrays["year"] = np.array([sample["year"] for sample in samples], dtype=np.int64)
    order = ("X", "lengths", "y_cls", "y_reg", "station", "date", "threshold",
             "actual_activity", "input_start_date", "input_end_date", "input_coverage",
             "year", "season")
    return {key: arrays[key] for key in order}


def verify_padded_arrays(arrays, samples):
    """Check array shapes, types, padding and sample alignment."""
    num_samples = len(samples)
    num_features = len(FEATURE_COLUMNS)
    X = arrays["X"]
    lengths = arrays["lengths"]

    assert X.shape == (num_samples, MAX_SEQUENCE_LENGTH, num_features)
    assert lengths.shape == (num_samples,)
    assert arrays['y_cls'].shape == (num_samples, 1)
    assert arrays['y_reg'].shape == (num_samples, 1)

    for name, array in arrays.items():
        assert array.shape[0] == num_samples
        assert array.dtype.kind != "O"

    assert X.dtype == np.float32
    assert lengths.dtype == np.int64
    assert arrays["y_cls"].dtype == np.float32
    assert arrays["y_reg"].dtype == np.float32

    assert (lengths >= MIN_SEQUENCE_LENGTH).all()
    assert (lengths <= MAX_SEQUENCE_LENGTH).all()

    assert np.isfinite(X).all()
    assert np.isfinite(arrays["y_cls"]).all()
    assert np.isfinite(arrays["y_reg"]).all()
    assert np.isfinite(arrays["threshold"]).all()
    assert np.isfinite(arrays["actual_activity"]).all()
    assert np.isin(arrays['y_cls'], [0, 1]).all()

    positions = np.arange(MAX_SEQUENCE_LENGTH)[None, :]
    actual_mask = positions < lengths[:, None]
    padding_mask = ~actual_mask

    assert (X[padding_mask] == 0).all()

    assert np.isin(X[:, :, 1][actual_mask], [0, 1]).all()

    for i, sample in enumerate(samples):
        length = sample["length"]
        assert lengths[i] == length
        assert np.array_equal(X[i, :length, :], sample['X'])
        assert arrays['y_cls'][i, 0] == sample['y_cls']
        assert np.isclose(arrays['y_reg'][i, 0], sample['y_reg'])
        assert arrays['station'][i] == sample['station']
        assert arrays['date'][i] == sample['date'].strftime('%Y-%m-%d')
        assert arrays['threshold'][i] == sample['threshold']
        assert arrays['actual_activity'][i] == sample['actual_activity']

    print("Samples verified:", num_samples)
    print("Actual historical positions:", actual_mask.sum())
    print("Artificial padded positions:", padding_mask.sum())
    print('Padding percentage:', 100 * padding_mask.mean())
    print("All padded array verification checks passed.")


def verify_saved_dataset(path, original_arrays):
    """Reload each archive and compare every array."""
    with np.load(
        path,
        allow_pickle=False
    ) as loaded:

        assert set(loaded.files) == set(original_arrays.keys())

        for name, original in original_arrays.items():
            restored = loaded[name]
            assert restored.shape == original.shape
            assert restored.dtype == original.dtype
            assert np.array_equal(restored, original)

    print(path.name, 'successfully reloaded and verified.')


def save_json(path, value):
    """Write a JSON supporting file."""
    with path.open("w") as file:
        json.dump(value, file, indent=4)
    with path.open() as file:
        assert json.load(file) == value


def save_supporting_files(output_dir, train, thresholds, mean, std, stations, counts):
    """Create and save useful files."""
    normalization = {"transformation": "log1p", "mean": mean, "std": std,
                     "ddof": 0, "training_years": YEARS["train"],
                     "feature_order": FEATURE_COLUMNS}
    threshold_dict = {station: float(value) for station, value in thresholds.items()}
    assert set(threshold_dict) == set(stations)
    save_json(output_dir / "normalization.json", normalization)
    save_json(output_dir / "thresholds.json", threshold_dict)
    config = {
        "dataset": "Dark Ecology Dataset",
        "dataset_version": "1.1.0",
        "dataset_url": "https://zenodo.org/records/18433334",
        "training_years": YEARS["train"],
        "validation_years": YEARS["validation"],
        "test_years": YEARS["test"],
        "selected_stations": stations,
        "number_of_stations": NUM_STATIONS,
        "observation_period": "night",
        "spring_window": {"start": "03-01", "end": "05-31"},
        "fall_window": {"start": "08-15", "end": "11-30"},
        "maximum_missing_fraction": MAX_MISSING_FRACTION,
        "minimum_station_coverage": MIN_STATION_COVERAGE,
        "minimum_input_coverage": MIN_INPUT_COVERAGE,
        "activity_definition": "traffic / period_length",
        "station_threshold_percentile": ACTIVITY_PERCENTILE,
        "classification_rule": "activity_rate > station_threshold",
        "activity_transformation": "log1p",
        "normalization": "global training mean and standard deviation",
        "minimum_sequence_length": MIN_SEQUENCE_LENGTH,
        "maximum_sequence_length": MAX_SEQUENCE_LENGTH,
        "prediction_horizon_nights": 1,
        "sequence_length_selection": "uniform random selection among eligible lengths",
        "sequence_random_seeds": SEEDS,
        "padding_direction": "right",
        "padding_value": 0.0,
        "missing_activity_placeholder": 0.0,
        "feature_order": FEATURE_COLUMNS,
        "sample_counts": counts,
    }
    save_json(output_dir / "config.json", config)
    columns = ["station", "date", "year", "season", "activity_rate", "threshold", "y_cls"]
    cleaned = train.loc[train["is_valid"], columns]
    path = output_dir / "cleaned_train.csv"
    cleaned.to_csv(path, index=False)
    assert len(pd.read_csv(path)) == len(cleaned)


def run_pipeline(daily_dir, output_dir):
    """Fit on training data and then independently construct and verify each split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train = filter_observations(load_yearly_data(daily_dir, YEARS["train"]))
    stations = select_stations(train)
    train = calculate_activity(train, stations)
    thresholds, mean, std = fit_training_statistics(train)
    print("Selected stations:", stations)
    print("Training log mean and standard deviation:", mean, std)

    counts, all_keys, summary = {}, set(), []
    for name, years in YEARS.items():
        print(f"\nProcessing {name}...")
        if name == "train":
            nightly = train
        else:
            nightly = calculate_activity(filter_observations(load_yearly_data(daily_dir, years)), stations)
        prepared = transform_nightly_observations(nightly, thresholds, mean, std)
        verify_prepared_data(prepared, years, stations)
        if name == "train":
            cleaned_source = prepared
        prepared = verify_calendar(prepared, years, stations)
        samples, stats = construct_sequences(prepared, seed=SEEDS[name])
        assert sum(value for key, value in stats.items() if key != "total_nights") == stats["total_nights"]
        verify_sequences(samples, prepared, mean, std)
        arrays = create_padded_arrays(samples)
        verify_padded_arrays(arrays, samples)
        keys = set(zip(arrays["station"], arrays["date"]))
        assert len(keys) == len(samples) and all_keys.isdisjoint(keys)
        all_keys.update(keys)
        path = output_dir / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        verify_saved_dataset(path, arrays)
        counts[name] = len(samples)
        summary.append({"split": name, "samples": len(samples),
                        "average_length": arrays["lengths"].mean(),
                        "earliest_target": pd.to_datetime(arrays["date"]).min(),
                        "latest_target": pd.to_datetime(arrays["date"]).max()})
        print("Sequence accounting:", stats)

    save_supporting_files(output_dir, cleaned_source, thresholds, mean, std, stations, counts)
    print("\nAll seven output files generated and verified.")
    print(pd.DataFrame(summary).to_string(index=False))


# Begins here
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    run_pipeline(args.daily_dir, args.output_dir)


if __name__ == "__main__":
    main()
