"""Reproduce an hourly rental forecast on the UCI Bike Sharing benchmark."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from io import BytesIO, TextIOWrapper
from math import nan
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

VALIDATION_START = datetime(2012, 1, 1)
TEST_START = datetime(2012, 7, 1)
SNAPSHOT_SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
MODEL_IDS = ("calendar", "calendar_lags")
ALL_FORECASTS = ("hour_median", "persistence", *MODEL_IDS)
LAGS = (1, 2, 24, 168)


@dataclass(frozen=True)
class Hour:
    time: datetime
    working_day: int
    count: int


def load_hours(path):
    source = path.read_bytes()
    fingerprint = hashlib.sha256(source).hexdigest()
    rows = []
    with ZipFile(BytesIO(source)) as archive:
        with archive.open("hour.csv") as data, TextIOWrapper(data, "utf-8-sig") as file:
            reader = csv.DictReader(file)
            required = {"dteday", "hr", "workingday", "cnt"}
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"hour.csv: missing columns {', '.join(sorted(missing))}")
            for record in reader:
                try:
                    date = datetime.strptime(record["dteday"], "%Y-%m-%d")
                    hour = int(record["hr"])
                    working_day = int(record["workingday"])
                    count = int(record["cnt"])
                    if not (0 <= hour < 24 and working_day in (0, 1) and count >= 0):
                        raise ValueError("invalid hour, working day or rental count")
                    time = date.replace(hour=hour)
                    if rows and time <= rows[-1].time:
                        raise ValueError(f"{time}: duplicate or out-of-order hour")
                except (TypeError, ValueError) as error:
                    raise ValueError(f"hour.csv:{reader.line_num}: {error}") from error
                rows.append(Hour(time, working_day, count))
    if not rows:
        raise ValueError("hour.csv: no observations")
    return rows, fingerprint


def periods(rows):
    blocks = ([], [], [])
    for row in rows:
        index = 0 if row.time < VALIDATION_START else 1 if row.time < TEST_START else 2
        blocks[index].append(row)
    if not all(blocks):
        sizes = tuple(map(len, blocks))
        raise ValueError(f"Expected train, validation and test periods, got sizes {sizes}")
    return blocks


def features(rows):
    """Create predictors using the calendar and exact earlier clock hours."""
    calendar, lagged = [], []
    history = {}
    for row in rows:
        date = row.time
        current = [date.hour, date.weekday(), row.working_day, date.month]
        previous = [history.get(date - timedelta(hours=lag), nan) for lag in LAGS]
        calendar.append(current)
        lagged.append(current + previous)
        history[date] = row.count
    return {"calendar": np.asarray(calendar), "calendar_lags": np.asarray(lagged)}


def baseline_predictions(fit_rows, forecast_rows, lag_one):
    grouped = defaultdict(list)
    for row in fit_rows:
        grouped[row.time.hour, row.working_day].append(row.count)
    by_hour = {key: median(counts) for key, counts in grouped.items()}
    fallback = median([row.count for row in fit_rows])
    profiles = np.asarray([
        by_hour.get((row.time.hour, row.working_day), fallback) for row in forecast_rows
    ])
    return {"hour_median": profiles, "persistence": np.where(np.isnan(lag_one), profiles, lag_one)}


def model_forecasts(matrices, counts, fit_end, forecast_end):
    predictions = {}
    for key, matrix in matrices.items():
        model = HistGradientBoostingRegressor(
            loss="poisson",
            learning_rate=0.07,
            max_iter=160,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
        with threadpool_limits(limits=1):
            model.fit(matrix[:fit_end], counts[:fit_end])
            predictions[key] = model.predict(matrix[fit_end:forecast_end])
    return predictions


def errors(actual, predicted):
    delta = predicted - actual
    scale = np.abs(actual).sum()
    return {
        "n": int(len(actual)),
        "mae": float(np.abs(delta).mean()),
        "rmse": float(np.sqrt(np.square(delta).mean())),
        "wape": float(np.abs(delta).sum() / scale) if scale else None,
    }


def evaluate(rows):
    train, validation, test = periods(rows)
    counts = np.asarray([row.count for row in rows])
    matrices = features(rows)
    lag_one = matrices["calendar_lags"][:, 4]
    train_end = len(train)
    validation_end = train_end + len(validation)

    validation_forecasts = baseline_predictions(
        train, validation, lag_one[train_end:validation_end]
    )
    validation_forecasts.update(model_forecasts(matrices, counts, train_end, validation_end))
    validation_scores = {
        key: errors(counts[train_end:validation_end], estimate)
        for key, estimate in validation_forecasts.items()
    }
    selected = min(MODEL_IDS, key=lambda key: validation_scores[key]["mae"])

    forecasts = baseline_predictions(train + validation, test, lag_one[validation_end:])
    forecasts.update(model_forecasts(matrices, counts, validation_end, len(rows)))
    actual = counts[validation_end:]
    groups = defaultdict(list)
    for index, row in enumerate(test):
        groups[row.time.strftime("%Y-%m")].append(index)
        if row.working_day and row.time.hour in (7, 8, 9, 16, 17, 18):
            groups["working_day_peak"].append(index)

    summary = {
        "selected_model": selected,
        "periods": {
            key: {"n": len(block), "first": block[0].time.isoformat(),
                  "last": block[-1].time.isoformat()}
            for key, block in (("train", train), ("validation", validation), ("test", test))
        },
        "validation": validation_scores,
        "test": {key: errors(actual, estimate) for key, estimate in forecasts.items()},
        "test_segments": {
            key: {name: errors(actual[indices], forecasts[name][indices])
                  for name in ("hour_median", "persistence", selected)}
            for key, indices in groups.items()
        },
    }
    return summary, test, forecasts


def display_number(value):
    return f"{value:.2f}"


def report(summary):
    selected = summary["selected_model"]
    lines = [
        "# BikeCast · прогноз аренд на час вперёд",
        "",
        f"По валидационному MAE выбрана модель `{selected}`.",
        "Метрики ниже рассчитаны на более позднем тесте после переобучения.",
        f"Тестовых часов: {summary['periods']['test']['n']}.",
        "",
        "| Метод | MAE на валидации | MAE на тесте | RMSE на тесте |",
        "|---|---:|---:|---:|",
    ]
    for key in ALL_FORECASTS:
        validation = summary["validation"][key]
        test = summary["test"][key]
        lines.append(
            f"| {key} | {display_number(validation['mae'])} | "
            f"{display_number(test['mae'])} | {display_number(test['rmse'])} |"
        )
    lines.extend([
        "",
        "## Ошибка по периодам",
        "",
        "| Период | Часов | MAE модели | MAE медианы | MAE последнего часа |",
        "|---|---:|---:|---:|---:|",
    ])
    for key, block in sorted(summary["test_segments"].items()):
        label = "Пиковые часы рабочих дней" if key == "working_day_peak" else key
        lines.append(
            f"| {label} | {block[selected]['n']} | {display_number(block[selected]['mae'])} | "
            f"{display_number(block['hour_median']['mae'])} | "
            f"{display_number(block['persistence']['mae'])} |"
        )
    lines.extend([
        "",
        "MAE и RMSE выражены в арендах за час. Прогнозы в CSV привязаны к началу",
        "целевого часа. Пропущенные часы исходного архива не входят в оценку.",
        "",
        f"SHA-256 архива UCI: `{summary['dataset_sha256']}`.",
        f"Версия кода CI: `{summary['revision']}`.",
    ])
    return "\n".join(lines) + "\n"


def write_results(destination, summary, test, forecasts):
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["hour_start", "actual", *ALL_FORECASTS])
        for index, row in enumerate(test):
            values = [str(float(forecasts[key][index])) for key in ALL_FORECASTS]
            writer.writerow([row.time.isoformat(), row.count, *values])
    (destination / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (destination / "report.md").write_text(report(summary), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/bike-sharing.zip"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-data", help="audit the bundled dataset and split coverage")
    run = commands.add_parser("train", help="train, evaluate and export predictions")
    run.add_argument("--output", type=Path, default=Path("dist"))
    run.add_argument("--revision", default="local")
    args = parser.parse_args()

    rows, fingerprint = load_hours(args.data)
    sizes = [len(block) for block in periods(rows)]
    if args.command == "check-data":
        if fingerprint != SNAPSHOT_SHA256 or len(rows) != 17_379:
            raise SystemExit(f"Unexpected UCI snapshot: sha256={fingerprint}, rows={len(rows)}")
        span = int((rows[-1].time - rows[0].time).total_seconds() // 3600) + 1
        print(f"UCI snapshot verified: sha256={fingerprint}, train/validation/test={sizes}")
        print(f"Unique observed hours: {len(rows)}, unobserved hours: {span - len(rows)}")
    else:
        summary, test, forecasts = evaluate(rows)
        summary.update(dataset_sha256=fingerprint, revision=args.revision)
        write_results(args.output, summary, test, forecasts)
        print(f"Selected model: {summary['selected_model']}; train/validation/test={sizes}")
        for key, error in summary["test"].items():
            print(f"{key}: test MAE={error['mae']:.3f}, RMSE={error['rmse']:.3f}")
        print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
