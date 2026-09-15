import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from verify_artifact import seed_means, verify


class EvidenceTests(unittest.TestCase):
    def test_paper_numbers(self):
        report = verify()
        self.assertAlmostEqual(report['benchmark_500']['SA-LAC']['uploads']['mean'], 22.99)
        self.assertAlmostEqual(report['controls_400']['both']['uploads']['mean'], 23.11)

    def test_missing_scenario_rejected(self):
        with self.assertRaises(ValueError):
            seed_means([], ['uploads'])

    def test_duplicate_scenario_rejected(self):
        data = [{'training_seed': s, 'scenario_seed': t, 'uploads': 1}
                for s in [101, 202, 303, 404, 505] for t in range(9000, 9020)]
        data[-1] = data[-2].copy()
        with self.assertRaises(ValueError):
            seed_means(data, ['uploads'])


if __name__ == '__main__':
    unittest.main()
