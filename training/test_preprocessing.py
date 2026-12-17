"""Exercise the preprocessing notebook on synthetic frames only.

Run python -m unittest test_preprocessing.py from the notebook directory.
No archive, training backend, disk fixtures or network access are needed.
"""
import json
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


def load_functions():
    notebook = json.loads(Path(__file__).with_name("1_preprocessing.ipynb").read_text(encoding="utf-8"))
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or "run-preprocessing" in cell["metadata"].get("tags", []):
            continue
        if cell["outputs"] or cell["execution_count"] is not None:
            raise AssertionError("clear notebook outputs before distribution")
        exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
    return namespace


def synthetic(seconds=2):
    # Both players stationary and clear of all objects. One has two presses.
    t = np.arange(0, seconds * 1000, 2) / 1000
    d = pd.DataFrame({"timestamp": t})
    for i in (0, 1):
        d[f"pos{i}"] = 300 * i
        d[f"button{i}"] = 0
        d[f"shadow_delta{i}"] = 150
        d[f"static_object_{i}"] = 100 + 300 * i
        d[f"motor_{i}_vibrate_software"] = 0
    d.loc[d.timestamp.isin([0.58, 0.8]), "button0"] = 1
    return d


class PreprocessingTest(unittest.TestCase):
    def setUp(self):
        self.api = load_functions()

    def test_every_millisecond_and_float_edges(self):
        ms = np.arange(60001)
        bins = self.api["step_indices"]
        np.testing.assert_array_equal(bins(ms / 1000), ms // 20)
        t = np.array([0, .019999999, .02, .58, 1.16])
        np.testing.assert_array_equal(bins(t), [0, 0, 1, 29, 58])
        np.testing.assert_array_equal(bins(t, True), np.floor(t / .02))
        self.assertEqual(self.api["first_click"](t, [0, 0, 0, 1, 1]), 29)
        self.assertEqual(self.api["first_click"](t, [0, 0, 0, 1, 1], True), 28)

    def test_wrap_and_empty_bins(self):
        move, buzz = self.api["to_steps"]([.02, .025, .06], [599, 1, 599], [0, 1, 1])
        np.testing.assert_array_equal(move, [0, 2, 0, -2])
        np.testing.assert_array_equal(buzz, [0, .5, .5, 1])

    def test_first_bin_first_press_late_press_and_absence(self):
        trajectories = []
        for presses in ([0, 2], [1, 2], [3], []):
            d = synthetic().iloc[:40].copy()
            d.loc[[10 * k for k in presses], "button0"] = 1
            pair, _ = self.api["process_game"](d, "synthetic")
            trajectories.append(pair[0])
        X, moves, clicks, weights = self.api["make_examples"](trajectories)
        self.assertEqual(X.shape, (4, 3, 2))
        self.assertTrue((moves == 20).all())
        np.testing.assert_array_equal(clicks[:, :, 0], [[0,0,0],[1,0,0],[0,0,1],[0,0,0]])
        np.testing.assert_array_equal(weights, [[0,0,0],[1,0,0],[1,1,1],[1,1,1]])

    def test_invalid_recordings(self):
        d = synthetic()
        process = self.api["process_game"]
        for bad, text in [
            (d.drop(columns="button0"), "missing"),
            (d.iloc[:0], "empty"),
            (d.iloc[:5], "two steps"),
            (d.iloc[::-1], "nondecreasing"),
            (d.assign(timestamp=-1), "nonnegative"),
            (d.assign(pos1=np.nan), "finite"),
            (d.assign(button0=2), "binary"),
            (d.assign(motor_1_vibrate_software=-1), "binary"),
        ]:
            with self.subTest(reason=text), self.assertRaisesRegex(ValueError, text):
                process(bad, "synthetic")
        for values in ([], [0, np.inf], [0, 150000]):
            with self.assertRaises(ValueError):
                self.api["step_indices"](values)

    def test_buzz_cutoff_filters_whole_game(self):
        d = synthetic()
        d.loc[:49, "motor_1_vibrate_software"] = 1
        self.assertEqual(len(self.api["process_game"](d, "synthetic")[0]), 2)
        d.loc[50, "motor_1_vibrate_software"] = 1
        self.assertEqual(self.api["process_game"](d, "synthetic")[0], [])

    def test_bad_partitions_and_unequal_lengths(self):
        prepare = self.api["prepare"]
        with self.assertRaisesRegex(ValueError, "no retained"):
            prepare([], {})
        pair, _ = self.api["process_game"](synthetic(), "synthetic")
        with self.assertRaisesRegex(ValueError, "empty split"):
            prepare(pair, {})
        short, _ = self.api["process_game"](synthetic(1), "short")
        with self.assertRaisesRegex(ValueError, "uneven lengths"):
            prepare(pair + short, {})

    def test_selection_pair_disjointness_and_npz(self):
        # Mock both discovery and parsing. No actual recording is opened.
        files = [Path(f"pair_mock-{j}_trial_{k}.csv") for j in range(10) for k in range(2)]
        files.append(Path("pair_00000099999_trial_demo.csv"))
        self.api["EXCLUDE_PAIRS"] = (99999,)
        with patch.object(Path, "glob", return_value=files), patch.object(pd, "read_csv", return_value=synthetic()) as read:
            trajectories, counts = self.api["read_games"](Path("synthetic"))
        self.assertEqual(read.call_count, 20)
        self.assertEqual(counts["excluded_by_selection"], 1)
        arrays = self.api["prepare"](trajectories, counts)
        repeated = self.api["prepare"](trajectories, counts)
        memory = BytesIO()
        np.savez_compressed(memory, **arrays)
        memory.seek(0)
        seen = set()
        with np.load(memory, allow_pickle=False) as data:
            for part, n in [("train", 7), ("val", 2), ("test", 1)]:
                tokens = data[f"pair_{part}"]
                np.testing.assert_array_equal(tokens, repeated[f"pair_{part}"])
                self.assertEqual(len(set(tokens)), n)
                self.assertFalse(seen.intersection(tokens))
                seen.update(tokens)
                self.assertEqual(data[f"X_{part}"].shape, (4*n, 99, 2))
                self.assertEqual(data[f"y_click_{part}"].sum(), 2*n)
            self.assertEqual(json.loads(data["preprocessing_json"].item())["pairs"], 10)
        self.assertEqual(len(seen), 10)


if __name__ == "__main__":
    unittest.main()
