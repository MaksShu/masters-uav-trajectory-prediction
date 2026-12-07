import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiments.kaggle.dataset import build_dataset


class DatasetTests(unittest.TestCase):
    def fixture(self, directory, conflict=False, gap=False):
        sources = []
        annotations = []
        for i, split in enumerate(("train", "validation", "test")):
            sources.append(
                dict(
                    video_id=f"v{i}",
                    source_group_id="g" if conflict else f"g{i}",
                    split=split,
                    width=100,
                    height=200,
                    provenance_verified=1,
                )
            )
            for k in range(330):
                if gap and i == 0 and 65 <= k <= 90:
                    continue
                annotations.append(
                    dict(
                        video_id=f"v{i}",
                        object_id="uav",
                        timestamp_s=k / 30,
                        x=10 + i + k * 0.1,
                        y=20 + i,
                        verified=1,
                    )
                )
        for name, rows in [("sources", sources), ("annotations", annotations)]:
            with open(directory / f"{name}.csv", "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return directory / "annotations.csv", directory / "sources.csv"

    def test_common_anchor_and_normalization(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            a, s = self.fixture(p)
            m = build_dataset(a, s, p / "out")
            with np.load(m.parent / "master.npz") as z:
                self.assertEqual(z["X"].shape[1:], (60, 2))
                self.assertEqual(z["Y"].shape[1:], (90, 2))
                self.assertAlmostEqual(float(z["X"][0, -1, 0]), 0.159, places=6)
                self.assertAlmostEqual(float(z["Y"][0, 0, 0]), 0.16, places=6)
                self.assertAlmostEqual(z["anchor_s"][0], 59 / 30)
                self.assertEqual(set(z["split"]), {"train", "validation", "test"})

    def test_twenty_hz_source_uses_observed_anchors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            a, s = self.fixture(p)
            with open(a) as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                r["timestamp_s"] = float(r["timestamp_s"]) * 1.5
            with open(a, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            m = build_dataset(a, s, p / "out")
            with np.load(m.parent / "master.npz") as z:
                self.assertTrue(
                    np.allclose(z["anchor_s"] * 20, np.round(z["anchor_s"] * 20))
                )
                self.assertAlmostEqual(z["anchor_s"][0], 2.0)

    def test_invalid_sampling_rejected(self):
        for kwargs in (
            {"hz": float("nan")},
            {"hz": 0},
            {"max_gap_s": float("inf")},
            {"stride": 1.5},
            {"stride": 0},
            {"histories": (1.5,)},
            {"horizons": ()},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_dataset("unused", "unused", "unused", **kwargs)

    def test_source_leak_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            a, s = self.fixture(p, conflict=True)
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                build_dataset(a, s, p / "out")

    def test_long_gap_windows_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            a, s = self.fixture(p, gap=True)
            m = build_dataset(a, s, p / "out")
            import json

            result = json.loads(m.read_text())
            self.assertGreater(result["rejections"]["gap_or_noncausal_windows"], 0)

    def test_history_cannot_interpolate_from_future(self):
        # At t=59/30 the last observation is at 58/30: the sample at 60/30
        # must not be used to fill the endpoint of the observed history.
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            a, s = self.fixture(p)
            with open(a) as f:
                rows = list(csv.DictReader(f))
            rows = [
                r
                for r in rows
                if not (
                    r["video_id"] == "v0"
                    and abs(float(r["timestamp_s"]) - 59 / 30) < 1e-8
                )
            ]
            with open(a, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            m = build_dataset(a, s, p / "out")
            with np.load(m.parent / "master.npz") as z:
                self.assertFalse(
                    np.any((z["video_id"] == "v0") & np.isclose(z["anchor_s"], 59 / 30))
                )


if __name__ == "__main__":
    unittest.main()
