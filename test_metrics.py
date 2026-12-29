import unittest
import numpy as np
from metrics import segmentation_metrics, summarize


class MetricsTest(unittest.TestCase):
    def test_mask_and_threshold(self):
        score = segmentation_metrics(np.array([.5, .2, .8, .1, .9]),
                                     np.array([1, 1, 0, 0, 0]),
                                     np.array([1, 1, 1, 1, 0]))
        self.assertEqual(len(score), 6)
        for key, value in score.items():
            self.assertAlmostEqual(value, 1/3 if key == "iou" else .5)

    def test_empty_foreground(self):
        z = np.zeros(3)
        self.assertEqual(segmentation_metrics(z, z, z + 1)["dice"], 1)

    def test_invalid_mask(self):
        z = np.zeros(3)
        for mask in (z, np.ones(2)):
            with self.assertRaises(ValueError):
                segmentation_metrics(z, z, mask)

    def test_summary(self):
        stats = summarize([{"dice": 0}, {"dice": 1}])
        self.assertEqual(stats["dice_mean"], .5)
        self.assertAlmostEqual(stats["dice_std"], .5 ** .5)


class ArchiveTest(unittest.TestCase):
    def test_archive(self):
        from io import BytesIO
        from evaluate import evaluate

        def archive(**arrays):
            stream = BytesIO()
            np.savez(stream, **arrays)
            stream.seek(0)
            return stream

        data = dict(prob=[[.5, .8]], target=[[255, 0]])
        self.assertAlmostEqual(evaluate(archive(**data))["dice"], 2 / 3)
        self.assertEqual(evaluate(archive(**data, valid=[[1, 0]]))["dice"], 1)
        with self.assertRaises(ValueError):
            evaluate(archive(prob=[[np.nan]], target=[[0]]))
        with self.assertRaises(ValueError):
            evaluate(archive(**data), 1.1)
