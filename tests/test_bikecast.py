import csv
import json
import unittest
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from bikecast import (
    ALL_FORECASTS,
    TEST_START,
    VALIDATION_START,
    Hour,
    errors,
    evaluate,
    features,
    load_hours,
    periods,
    write_results,
)


def block(start, hours=96):
    rows = []
    for offset in range(hours):
        time = start + timedelta(hours=offset)
        workday = int(time.weekday() < 5)
        demand = 10 + 3 * time.hour + 5 * workday
        rows.append(Hour(time, workday, demand))
    return rows


class ForecastTests(unittest.TestCase):
    def test_exact_lags_remain_missing_across_clock_gaps(self):
        pivot = datetime(2012, 1, 2, 8)
        rows = [Hour(pivot - timedelta(hours=24), 1, 4),
                Hour(pivot - timedelta(hours=2), 1, 17), Hour(pivot, 1, 99)]
        lag = features(rows)["calendar_lags"][-1]
        self.assertTrue(np.isnan(lag[4]), "Previous row is not the previous clock hour")
        self.assertEqual(lag[5], 17)
        self.assertEqual(lag[6], 4)

    def test_target_and_future_counts_cannot_change_current_features(self):
        rows = block(TEST_START, 30)
        changed = rows[:25] + [replace(row, count=10_000) for row in rows[25:]]
        old = features(rows)["calendar_lags"]
        new = features(changed)["calendar_lags"]
        np.testing.assert_array_equal(old[:26], new[:26])
        self.assertNotEqual(old[26, 4], new[26, 4])

    def test_duplicate_hour_is_rejected_with_line_number(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "duplicate.zip"
            row = "2011-01-01,0,0,12\n"
            with ZipFile(path, "w") as archive:
                archive.writestr("hour.csv", "dteday,hr,workingday,cnt\n" + row * 2)
            with self.assertRaisesRegex(ValueError, "hour.csv:3.*duplicate"):
                load_hours(path)

    def test_holdout_labels_never_change_first_forecast_or_selected_model(self):
        rows = block(datetime(2011, 6, 1)) + block(VALIDATION_START) + block(TEST_START)
        train, validation, test = periods(rows)
        self.assertLess(train[-1].time, validation[0].time)
        self.assertLess(validation[-1].time, test[0].time)
        baseline, held_out, predicted = evaluate(rows)
        changed = train + validation + [replace(row, count=5_000) for row in test]
        alternate, _, altered = evaluate(changed)
        self.assertEqual(baseline["selected_model"], alternate["selected_model"])
        self.assertEqual(baseline["validation"], alternate["validation"])
        for key in ALL_FORECASTS:
            self.assertEqual(predicted[key][0], altered[key][0])
            self.assertTrue(np.all(predicted[key] >= 0))

        with TemporaryDirectory() as folder:
            destination = Path(folder)
            baseline.update(dataset_sha256="fixture", revision="test-run")
            write_results(destination, baseline, held_out, predicted)
            with (destination / "predictions.csv").open(newline="", encoding="utf-8") as file:
                exported = list(csv.DictReader(file))
            summary = json.loads((destination / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual([row["hour_start"] for row in exported],
                             [row.time.isoformat() for row in held_out])
            actual = np.asarray([int(row["actual"]) for row in exported])
            for key in ALL_FORECASTS:
                estimate = np.asarray([float(row[key]) for row in exported])
                self.assertEqual(errors(actual, estimate), summary["test"][key])
            self.assertTrue((destination / "report.md").is_file())


if __name__ == "__main__":
    unittest.main()
