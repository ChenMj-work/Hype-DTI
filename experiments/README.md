# Training the principal HYPE-DTI comparisons

Run from the repository root on Linux with the environment in [environment.yml](../environment.yml).
Start with a clean checkout retaining Git line endings. Use Python without `-O` because the
training code checks assertions. The examples use a machine with GPU 0 available.
Commands that schedule training print plans by default. Append `--execute` to start them.

| Manuscript result | Training entry | Unit of analysis |
| --- | --- | --- |
| Figure 2, HYPE-DTI | [run_revision_experiments.py](../tools/run_revision_experiments.py), [pipeline.py](../revision_runtime/pipeline.py) | 15 partitions x 5 seeds |
| Figure 2, MoseDTI | [train_comparisons.py](../tools/train_comparisons.py) with `mosedti`, [matched.py](../baseline/matched.py) | Same 75 jobs |
| Table 2B and Table S9D | [run_revision_experiments.py](../tools/run_revision_experiments.py) with `full` and `no_forward_filter` | 15 partitions x 3 seeds x 2 variants |
| Table 3 | [run_historical.py](run_historical.py) with `--paired-joint`, [gate_stage.py](gate_stage.py) | 15 frozen/joint pairs at seed 0 |
| Table 4 | [train_comparisons.py](../tools/train_comparisons.py) with `cluster`, [run_budget.py](run_budget.py) | 5 AGO partitions x 2 methods at seed 0 |

These are fresh training runs. The original benchmark in Tables 1 and 2A and the five-seed
experiment use different training protocols. Figure 2 seed 0 is a fresh run.
The legacy `kge/std_main.py` and `tools/run_all_folds.py` examples in the root README do
not implement the paired comparisons. Avoid taking the maximum test AP printed by
a legacy training loop. Use the validation-selected records listed below.
The release covers the paired comparisons and selected transfer controls. It does not
include every supplementary experiment, other external baselines, or the original run outputs.

## Setup and checks

```bash
conda env create -f environment.yml
conda activate hype-dti
python tools/download_kge_checkpoint.py
python tools/precompute_self_embeddings.py --device cuda:0
python tools/check_artifacts.py
python -c "import esm; esm.pretrained.esm1b_t33_650M_UR50S()"
```

The [root README](../README.md) describes the external weights and embedding caches.
Use the same Torch Hub directory for setup and training. The following checks run without
a GPU, model downloads or training. Cluster preparation writes generated files to
`var_data/bio_cluster_*`, `experiments/split_manifests/` and `output/`.

```bash
python -m unittest discover -s tests
python experiments/prepare_clusters.py
```

## Figure 2

```bash
python tools/run_revision_experiments.py --all-folds --seeds 0 1 2 3 4 --variants full --devices 0
python tools/train_comparisons.py mosedti
```

Run one short HYPE-DTI integration test or one formal MoseDTI job with the following commands.
The smoke run caps sampling at 512 candidates and limits training to one epoch per stage.
Its scores are excluded from the formal summary. The MoseDTI example below runs a full job.
If you run it, exclude that job from later batches or use an independent checkout.

```bash
python tools/run_revision_experiments.py --datasets ago_10shots_0 --seeds 0 --variants full --devices 0 --smoke --execute
python tools/train_comparisons.py mosedti --datasets ago_10shots_0 --seeds 0 --execute
```

The HYPE-DTI launcher accepts `--resume` for matching completed runs. It preserves the
original device restrictions and excludes physical GPU 1. The matched comparator uses
GPU 0. Allow space for checkpoints and prediction files. Restrict the datasets and seeds
to run smaller batches. The [manifest](../configs/revision/full_runs.json) maps dataset
names to the [per-partition settings](configs/original_full) and six split file hashes.
The matched drivers use stage-specific random streams, filter protected pairs and track
the best validation AP separately from the stopping rule. The gate learning rates are
0.001 for HYPE-DTI and 0.01 for MoseDTI. These comparisons measure whole systems.

## Table 2B and Table S9D

Pair Full with A6 at seeds 0 through 2 on each of the five partitions per task.
The Full runs are shared with Figure 2. To reuse completed matching runs, keep the
same run root and use `--resume`. Add `--execute` for training.

```bash
python tools/run_revision_experiments.py --all-folds --seeds 0 1 2 --variants full no_forward_filter --devices 0 --resume
```

Use the following command to include the two additional Table S9A variants.

```bash
python tools/run_revision_experiments.py --all-folds --seeds 0 1 2 --variants full no_forward_filter no_reverse no_outer_rollback --devices 0 --resume
```

## Table 3

```bash
python experiments/run_historical.py --root . --variants full --paired-joint --no-joint-pilot --device 0 --seeds 0
```

Add `--datasets ago_10shots_0` for one partition. Add `--check-only` to check the first
job's input files, environment and code transformations. Use `--resume` with `--execute`
to reuse matching completed attempts. The driver regenerates the upstream expert states.
For each pair, it restores the same experts and random state for the joint branch and checks
gate initialisation, training identities and frozen backbone parameters. Both arms use
the complete validation-selected S4 state for deployment. The [source transformations](source_patch.py)
are applied in memory to [source_basis](source_basis). The portable driver omits checks
against private historical logs and a previous pilot trajectory. It records this in the
provenance and paired output. Neither input is needed to run the paired comparison.

## Table 4

```bash
python tools/train_comparisons.py cluster
```

Use `--partitions 0` for one partition or `--methods full` or `--methods mosedti` for a
single arm. The launcher uses GPU 0, prepares both methods' splits and verifies the
[resource hashes](configs/resources.json). A regenerated embedding cache may serialize
differently. After checking its provenance, `--allow-rebuilt-features` allows only the
two cache files to differ and records their actual hashes in `preflight.json`. This flag
does not establish numerical equivalence. The auxiliary KG remains available.

[prepare_clusters.py](prepare_clusters.py) reconstructs the sequence groups from
[integer assignments](configs/sequence_groups.txt). Each row maps a zero-based sequence
index to its component representative in sorted unique sequence SHA-256 order. Unlisted
indices represent themselves. Sequences come from the public entity mapping. All five
partition hashes must match before training. The exporter also reads all 30 generated
TSV files with the training loader and checks each triple against the corresponding
manifest. The regression test runs in a temporary directory using the public inputs.

If you generated cluster TSV files with commit `fa0aeebb`, run the corrected exporter in
a fresh checkout. That version wrote literal escape sequences into the TSV files. The
exporter leaves conflicting files untouched. The archived assignments are unchanged.

To repeat the sequence search, install MMseqs2 on PATH and run
`python experiments/prepare_clusters.py --search` in a fresh
checkout. The script records the command and checks the resulting partitions. Search
versions can change observed alignments. The cluster worker uses the instrumented
[source_basis](source_basis) and [baseline_basis](baseline_basis) pipelines.

## Reading results

After the corresponding full set of jobs completes, use these commands. The summary
requires exactly one completed attempt per job under the chosen output directory.
Use `--root PATH` for a separate output tree. Keep independent repetitions separate.

```bash
python tools/summarize_experiments.py figure2
python tools/summarize_experiments.py table2b
python tools/summarize_experiments.py table3
python tools/summarize_experiments.py table4
```

Scores are percentages. Differences are left minus right in percentage points before
rounding. `aupr` denotes average precision. The summary reads the following paths below
`output/`, using only attempts with a `completed.json` marker.

| Result | Subdirectory and record | Field |
| --- | --- | --- |
| Figure 2 left | `revision_runs/<dataset>/seed_N/full/<attempt>/result.json` | `policies.deployed.test.aupr` |
| Figure 2 right | `mosedti/<dataset>/seed_N/<attempt>/result.json` | `ap` |
| Table 2B and S9D | `revision_runs/<dataset>/seed_N/<variant>/<attempt>/result.json` | Test AP under `policies.self.test.aupr` and `policies.deployed.test.aupr` for full and no_forward_filter |
| Table 3 left and right | `paired_joint15_20261130/<dataset>/seed_0/full/<attempt>/paired_result.json` | `frozen` and `joint` then `corrected_evaluation.deployment_test.aupr` |
| Table 4 left and right | `cluster/<dataset>/<method>/<attempt>/result.json` | `final_state_test.historical_deployment_on_final_state` for full and `final_state_test.deployed` for MoseDTI |

Figure 2 averages the five partitions within each seed, then reports the mean and sample SD
across the five seed means. Table 2B reports Full minus A6 for the molecular expert and
the deployed predictor, each averaged over 15 matched comparisons per task.
Tables 3 and 4 use five partition scores per task. Table 4 also reports AUROC and
accuracy. The summary aggregates new runs and does not download
or embed manuscript scores. Hardware, package builds and recomputed features can affect
training outcomes. A successful plan or unit test alone does not validate the numerical results.

## Source and changes

The models and loaders build on [MoseDTI at 4e1970e8](https://github.com/BUPT-GAMMA/MoseDTI/tree/4e1970e8a9ef70b3e1660739eb55148185134f44).
The project retains its [GPL-3.0 license](../LICENSE). This distribution (2026-12-22)
includes HYPE-DTI's training changes and the adapted matched comparator, portable job
launchers, relative paths, input checks, split reconstruction, checkpoint verification,
tests and summaries. The legacy entry point also creates its model directory and imports
the standard pickle module explicitly in its saving utility.
