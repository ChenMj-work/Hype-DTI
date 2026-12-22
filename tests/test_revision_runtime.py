"""CPU checks for costly experiment selection, pairing and scheduling logic."""
import ast
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "revision_runtime"))
import revision_core as core
from revision_rules import authorize_gate


class RevisionTests(unittest.TestCase):
    def test_launcher_streams_and_saves_logs_before_job_finishes(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="revision_live_log_", dir=str(ROOT / "tmp")) as directory:
            root = Path(directory)
            runtime = root / "revision_runtime"
            runtime.mkdir()
            (runtime / "revision_core.py").write_bytes((ROOT / "revision_runtime/revision_core.py").read_bytes())
            (runtime / "revision_support.py").write_text(
                "import sys,time\nfrom pathlib import Path\n"
                "seed=int(sys.argv[sys.argv.index('--seed')+1])\n"
                "print('LIVE epoch=0 loss=0.25',flush=True)\n"
                "print('诊断信息 stderr',file=sys.stderr,flush=True)\n"
                "if seed==1: sys.exit(7)\n"
                "deadline=time.monotonic()+6\n"
                "while not Path('release').exists() and time.monotonic()<deadline: time.sleep(0.02)\n"
                "sys.exit(0 if Path('release').exists() else 8)\n", encoding="utf-8")
            core.write_json(root / "configs/revision/full_runs.json", {
                "runs": [{"dataset": "ago_10shots_0", "config_relative": "reference.json"}]})
            core.write_json(root / "reference.json", {})
            command = [sys.executable, "-u", str(ROOT / "tools/run_revision_experiments.py"),
                       "--project-root", str(root), "--datasets", "ago_10shots_0", "--seeds", "0", "1",
                       "--variants", "full", "--devices", "0", "--execute"]
            environment = dict(os.environ, PYTHONIOENCODING="utf-8")
            environment.pop("CUDA_VISIBLE_DEVICES", None)
            process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            output = ""
            try:
                for line in process.stdout:
                    output += line
                    if "LIVE epoch=0" in line:
                        self.assertIsNone(process.poll())
                        log = next((root / "output/revision_runs/ago_10shots_0/seed_0/full").glob("launcher_*.log"))
                        self.assertIn("LIVE epoch=0 loss=0.25", log.read_text(encoding="utf-8"))
                        (root / "release").touch()
                        break
                else:
                    self.fail("Training log did not reach the terminal while the job was running: " + output)
                rest, _ = process.communicate(timeout=15)
                output += rest
                self.assertEqual(process.returncode, 1, output)
                self.assertIn("[GPU 0 | ago_10shots_0 | seed 0 | full] LIVE epoch=0", output)
                self.assertIn("诊断信息 stderr", output)
                self.assertIn("[ok]", output)
                self.assertIn("[FAILED exit_code=7]", output)
                logs = list((root / "output/revision_runs").rglob("launcher_*.log"))
                self.assertEqual(len(logs), 2)
                for log in logs:
                    saved = log.read_text(encoding="utf-8")
                    self.assertIn("LIVE epoch=0 loss=0.25", saved)
                    self.assertIn("诊断信息 stderr", saved)
                    self.assertIn("[launcher] exit_code=", saved)
            finally:
                (root / "release").touch()
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=10)

    def test_direct_runtime_isolates_devices_and_cpu_hides_all_gpus(self):
        from revision_support import isolate_device
        for physical in (0, 2):
            with mock.patch.dict(os.environ):
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                self.assertEqual(isolate_device(physical), 0)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], str(physical))
        with mock.patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with self.assertRaisesRegex(ValueError, "GPU 1 is unavailable"):
                isolate_device(1)
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,2"
            self.assertEqual(isolate_device(1), 0)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "2")
            self.assertEqual(isolate_device(-1), -1)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")

    def test_completed_runs_deduplicates_and_rejects_inconsistent_attempts(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="revision_completion_", dir=str(ROOT / "tmp")) as directory:
            root = Path(directory)
            result = {"protocol": core.PROTOCOL, "dataset": "ago_10shots_0", "seed": 0,
                      "variant": "full", "fingerprint": "same", "selection": {"predictor": "gate"},
                      "policies": {"deployed": {"aupr": 0.7}}}
            for name in ("first", "second", "incomplete"):
                core.write_json(root / name / "result.json", result)
                if name != "incomplete":
                    core.write_json(root / name / "completed.json", {"fingerprint": "same"})
            self.assertEqual(len(core.completed_runs(root)), 1)
            changed = dict(result, policies={"deployed": {"aupr": 0.8}})
            core.write_json(root / "second/result.json", changed)
            with self.assertRaisesRegex(ValueError, "different results"):
                core.completed_runs(root)
            core.write_json(root / "second/result.json", dict(result, fingerprint="other"))
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                core.completed_runs(root)
            core.write_json(root / "second/completed.json", {"fingerprint": "other"})
            with self.assertRaisesRegex(ValueError, "Multiple configurations"):
                core.completed_runs(root)

    def test_stage_seeds_fit_dgl_signed_integer_range(self):
        self.assertGreater(core.stable_seed(0, "train_self:selection"), 2 ** 31 - 1)
        for seed in range(5):
            for stage in ("train_self:selection", "train_relation:optimization", "gate_candidate_union"):
                self.assertTrue(0 <= core.stage_seed(seed, stage) <= 2 ** 31 - 1)

    def test_launcher_isolates_allowed_gpu_and_rejects_gpu1(self):
        temporary_root = ROOT / "tmp"
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="revision_launcher_", dir=str(temporary_root)) as directory:
            root = Path(directory)
            runtime = root / "revision_runtime"
            runtime.mkdir()
            (runtime / "revision_core.py").write_bytes((ROOT / "revision_runtime/revision_core.py").read_bytes())
            (runtime / "revision_support.py").write_text(
                "import json,os,sys\nfrom pathlib import Path\n"
                "output=Path(sys.argv[sys.argv.index('--output')+1])\n"
                "(output/'probe.json').write_text(json.dumps({'visible':os.environ.get('CUDA_VISIBLE_DEVICES'),"
                "'device':sys.argv[sys.argv.index('--device')+1]}))\n", encoding="utf-8")
            (root / "configs/revision").mkdir(parents=True)
            core.write_json(root / "configs/revision/full_runs.json", {
                "runs": [{"dataset": "ago_10shots_0", "config_relative": "reference.json"}]})
            core.write_json(root / "reference.json", {})
            command = [sys.executable, str(ROOT / "tools/run_revision_experiments.py"),
                       "--project-root", str(root), "--datasets", "ago_10shots_0", "--seeds", "0",
                       "--variants", "full", "--execute", "--devices"]
            environment = dict(os.environ)
            environment.pop("CUDA_VISIBLE_DEVICES", None)
            for device in (0, 2):
                process = subprocess.run(command + [str(device)], env=environment, capture_output=True, text=True)
                self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                probe = json.loads((root / "output/revision_runs/ago_10shots_0/seed_0/full/probe.json").read_text())
                self.assertEqual(probe, {"visible": str(device), "device": "0"})
            process = subprocess.run(command + ["1"], env=environment, capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("GPU 1 is unavailable", process.stderr)
            process = subprocess.run(command + ["0", "--seeds", str(2 ** 31)], env=environment, capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn("DGL compatibility", process.stderr)

    def test_tied_ranking_metrics(self):
        values = core.metrics([1, 0, 1, 0], [0.9, 0.8, 0.8, 0.1])
        self.assertAlmostEqual(values["aupr"], 5 / 6)
        self.assertAlmostEqual(values["auc"], 0.875)
        chance = core.metrics([0, 1, 0, 1], [0.5] * 4)
        self.assertEqual(chance["aupr"], 0.5)
        self.assertEqual(chance["auc"], 0.5)
        self.assertEqual(chance["acc"], 0.5)

    def test_large_cartesian_sampling_has_stable_ids(self):
        drugs, targets = dict.fromkeys(range(5000)), dict.fromkeys(range(7000))
        sample = core.sample_cartesian(drugs, targets, 9, 0.02, 4, "relation", 100)
        reordered = core.sample_cartesian(dict(reversed(list(drugs.items()))), targets, 9, 0.02, 4, "relation", 100)
        self.assertEqual(sample, reordered)
        self.assertEqual(len(sample), 100)
        self.assertEqual(len(set(sample)), 100)
        self.assertNotEqual(sample, core.sample_cartesian(drugs, targets, 9, 0.02, 5, "relation", 100))

    def test_unfiltered_forward_is_balanced_and_disjoint(self):
        predictions = [((index, 0, index + 100), 1 - index / 100) for index in range(100)]
        positive, negative = core.unfiltered_forward(predictions, 7, 7, 0)
        self.assertEqual(len(positive), 7)
        self.assertEqual(len(negative), 7)
        self.assertFalse(set(triple for triple, _ in positive) & set(triple for triple, _ in negative))

    def test_pairing_rejects_label_and_identity_conflicts(self):
        left = {("d", "DTI", "t"): {"label": 1}}
        with self.assertRaises(ValueError):
            core.align_predictions(left, {("d", "DTI", "t"): {"label": 0}})
        with self.assertRaises(ValueError):
            core.assert_disjoint(left, {("d", "other", "t"): {"label": 1}})

    def test_bootstrap_indices_are_paired_and_stratified(self):
        labels = [1] * 3 + [0] * 7
        draws = core.stratified_indices(labels, random.Random(1))
        self.assertEqual(len(draws), 10)
        self.assertEqual(sum(labels[index] for index in draws), 3)

    def test_gate_on_synthetic_metrics(self):
        path = ROOT / "experiments/configs/original_full/ago_10shots_0.json"
        config = SimpleNamespace(**json.loads(path.read_text(encoding="utf-8")))
        weak, strong = [0.5] * 3, [0.9] * 3
        for name, other in (("self", "relation"), ("relation", "self")):
            experts = {name: strong, other: weak}
            self.assertEqual(authorize_gate(weak, experts, config, 40)["predictor"], name)
            self.assertEqual(authorize_gate([1.0] * 3, experts, config, 40)["predictor"], "gate")

    def execute_actual_selection_loop(self, initial_aupr, epoch_aupr, test_aupr, distill=False):
        source = (ROOT / "revision_runtime/pipeline.py").read_text(encoding="utf-8")
        start = source.index("        selected = rev.BestState()")
        end = source.index("        after_valid_aupr = None", start)
        import textwrap
        block = textwrap.dedent(source[start:end])

        class FakeModel:
            def __init__(self):
                self.state, self.counter = -1, -1

            def train_epoch(self, *args):
                self.counter += 1
                self.state = self.counter
                return 0.2

            train_distill_epoch = train_epoch

            def evaluate(self, loader, args):
                value = (initial_aupr if self.state == -1 else epoch_aupr[self.state]) if loader == "valid" else test_aupr[self.state]
                return 0.7, 0.8, value

        model = FakeModel()
        temporary_root = ROOT / "tmp"
        temporary_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="revision_selection_", dir=str(temporary_root)) as directory:
            Path(directory).resolve().relative_to(temporary_root.resolve())
            args = SimpleNamespace(s2r_distill=distill, s2r_distill_weight=0.2,
                s2r_distill_weight_up=1.2, s2r_distill_weight_max=0.6, s2r_distill_weight_min=0.02,
                s2r_distill_weight_down=0.5, s2r_distill_valid_delta=0.0,
                revision_run_dir=directory, seed=0, revision_variant="full")
            namespace = {"rev": core, "model": model, "args": args, "Path": Path,
                "fun": "train_relation" if distill else "train_projector", "should_track_rollback": distill,
                "rollback_valid_aupr": initial_aupr, "max_ephs": len(epoch_aupr), "train_dataloader": None,
                "optimizer": None, "loss_fn": None, "valid_dataloader": "valid", "test_dataloader": "test",
                "clone_state_dict": lambda value: value.state,
                "restore_state_dict": lambda value, state: setattr(value, "state", state),
                "es": lambda *args: (False, False), "train_dataset": list(range(20))}
            exec(compile(block, "actual_revision_selection_loop", "exec"), namespace)
            return model.state, namespace["test_aupr"]

    def test_actual_training_loop_never_selects_by_test_score(self):
        state, result = self.execute_actual_selection_loop(0.1, [0.9, 0.8, 0.9], {0: 0.4, 1: 0.99, 2: 0.98})
        self.assertEqual(state, 0)
        self.assertEqual(result, 0.4)

    def test_inner_guard_preserves_initial_state_when_all_updates_regress(self):
        state, result = self.execute_actual_selection_loop(0.95, [0.8, 0.7], {-1: 0.6, 0: 0.99, 1: 0.98}, True)
        self.assertEqual(state, -1)
        self.assertEqual(result, 0.6)

    def test_runtime_and_tools_support_python38_syntax(self):
        paths = list((ROOT / "revision_runtime").glob("*.py"))
        paths += [ROOT / "tools" / name for name in ("run_revision_experiments.py", "analyze_revision_results.py", "replay_revision_validation.py")]
        for path in paths:
            with self.subTest(path=path.name):
                ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 8))

    def test_release_configs_are_pinned(self):
        manifest = json.loads((ROOT / "configs/revision/full_runs.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["runs"]), 15)
        for row in manifest["runs"]:
            config = ROOT / row["config_relative"]
            self.assertEqual(core.sha256(config), row["config_sha256"])
            self.assertEqual(json.loads(config.read_text())["dataset"], row["dataset"])


if __name__ == "__main__":
    unittest.main()
