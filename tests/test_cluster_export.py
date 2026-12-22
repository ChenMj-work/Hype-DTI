"""Exercise the Table 4 exporter and the training reader on the public inputs."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE / "experiments"))
import budget_protocol as protocol
import prepare_clusters as clusters


class ClusterExport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        here = root / "experiments"
        for name in ("experiments/configs/resources.json", "experiments/configs/sequence_groups.txt",
                     "var_data/entities.dict", "var_data/ent_id2seq.csv"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(SOURCE / name, root / name)
        for i in range(5):
            folder = "var_data/ago_10shots_" + str(i)
            shutil.copytree(SOURCE / folder, root / folder)
        overrides = patch.multiple(clusters, ROOT=root, HERE=here, OUT=root / "output")
        overrides.start()
        self.addCleanup(overrides.stop)

    def test_export_matches_training_reader(self):
        clusters.main()
        configs = self.root / "experiments/configs/resources.json"
        expected = json.loads(configs.read_bytes())["cluster_manifests"]
        self.assertEqual(len(expected), 5)
        for i, digest in enumerate(expected):
            dataset = "bio_cluster_20261204_ago_p" + str(i)
            path = self.root / "experiments/split_manifests" / (dataset + ".json")
            manifest = json.loads(path.read_bytes())
            self.assertEqual(manifest.pop("sha256"), digest)
            self.assertEqual(protocol.digest(manifest), digest)
            actual = protocol.read_dataset(self.root, dataset)
            self.assertEqual(set(actual), set(protocol.FILES))
            for name in protocol.FILES:
                with self.subTest(partition=i, split=name):
                    rows = manifest["files"][name]
                    self.assertTrue(rows)
                    self.assertEqual([list(t) for t in actual[name]], rows)
                    self.assertTrue(all(len(t) == 3 for t in actual[name]))

    def test_conflicting_file_is_preserved(self):
        folder = self.root / "var_data/bio_cluster_20261204_ago_p0"
        folder.mkdir()
        path = folder / "train.tsv"
        old = b"drug\\tDTI\\ttarget\\n"
        path.write_bytes(old)
        with self.assertRaisesRegex(ValueError, "Conflicting split"):
            clusters.main()
        self.assertEqual(path.read_bytes(), old)


if __name__ == "__main__":
    unittest.main()
