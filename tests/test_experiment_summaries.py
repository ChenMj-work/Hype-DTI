"""Exercise the result layouts with synthetic scores and no GPU."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import summarize_experiments as summary


class Summaries(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def save(self, folder, obj, marker, name="result.json"):
        d = self.root / folder / "attempt"
        d.mkdir(parents=True)
        payload = json.dumps(obj).encode()
        (d / name).write_bytes(payload)
        (d / "completed.json").write_text(json.dumps(dict(
            marker, success=True, result_sha256=hashlib.sha256(payload).hexdigest())))

    def test_figure2(self):
        for seed in range(5):
            for fold in range(5):
                ds = f"ago_10shots_{fold}"
                meta = dict(dataset=ds, seed=seed)
                key = Path(ds) / f"seed_{seed}"
                scores = {"deployed": {"test": {"aupr": 0.4 + 0.01 * fold + 0.1 * seed}}}
                self.save("revision_runs" / key / "full", dict(meta, protocol="hype_revision_v1_1",
                          fingerprint="fixture", variant="full", policies=scores), dict(fingerprint="fixture"))
                self.save("mosedti" / key, dict(meta, ap=0.5), {})
        result = summary.figure2(self.root, "ago")
        self.assertAlmostEqual(result["mean_difference_pp"], 12)
        self.assertAlmostEqual(result["left_sample_sd"], 250 ** 0.5)
        self.assertEqual(result["left_higher"], 4)

    def test_table2b_pairs_by_seed_and_partition(self):
        for seed in range(3):
            for fold in range(5):
                ds = f"ago_10shots_{fold}"
                for variant, expert, deployed in (("full", 0.7, 0.6), ("no_forward_filter", 0.5, 0.65)):
                    policies = {"self": {"test": {"aupr": expert}},
                                "deployed": {"test": {"aupr": deployed if fold else 0.6}}}
                    result = dict(dataset=ds, seed=seed, protocol="hype_revision_v1_1",
                                  variant=variant, fingerprint="test", policies=policies)
                    self.save(f"revision_runs/{ds}/seed_{seed}/{variant}", result, {"fingerprint": "test"})
        result = summary.table2b(self.root, "ago")
        self.assertEqual(result["self"]["full_higher"], 15)
        self.assertAlmostEqual(result["self"]["full_minus_A6_pp"], 20)
        self.assertAlmostEqual(result["deployed"]["full_minus_A6_pp"], -4)
        self.assertEqual(result["deployed"]["equal"], 3)
        self.assertEqual(result["deployed"]["A6_higher"], 12)
        path = self.root / "revision_runs" / ds / "seed_2/no_forward_filter/attempt/result.json"
        record = json.loads(path.read_text())
        record["seed"] = 0
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "Wrong dataset or seed"):
            summary.table2b(self.root, "ago")

    def test_table3(self):
        for fold in range(5):
            ds = f"ago_10shots_{fold}"
            pair = dict(identical_gate_init=True, identical_complete_initial_state=True,
                        identical_training_dataset=True, frozen_esm_kg_identical=True)
            for arm, ap in (("frozen", 0.8), ("joint", 0.6)):
                pair[arm] = dict(dataset=ds, seed=0, joint=arm == "joint",
                                 primary_record="corrected_evaluation",
                                 corrected_evaluation=dict(deployment_test=dict(aupr=ap)))
            self.save(f"paired_joint15_20261130/{ds}/seed_0/full", pair, {}, "paired_result.json")
        self.assertAlmostEqual(summary.table3(self.root, "ago")["mean_difference_pp"], 20)

    def test_table4(self):
        for fold in range(5):
            ds = f"bio_cluster_20261204_ago_p{fold}"
            for method, name in (("full", "historical_deployment_on_final_state"), ("mosedti", "deployed")):
                meta = dict(dataset=ds, seed=0)
                scores = {name: dict(aupr=0.75, auc=0.7, acc=0.65)}
                self.save(f"cluster/{ds}/{method}", dict(meta, final_state_test=scores),
                          dict(meta, method=method, split_sha256="same"))
        self.assertAlmostEqual(summary.table4(self.root)["aupr"]["left_mean"], 75)
        self.assertEqual(summary.table4(self.root)["auc"]["left_higher"], 0)

    def test_incomplete_and_duplicate_attempts(self):
        with self.assertRaises(ValueError):
            summary.one(self.root)
        for folder in ("a", "b"):
            self.save(folder, {}, {})
            (self.root / folder / "attempt").rename(self.root / (folder + "_done"))
        with self.assertRaises(ValueError):
            summary.one(self.root)


if __name__ == "__main__":
    unittest.main()
