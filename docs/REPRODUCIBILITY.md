# Reproducibility

## Profiles

| Configuration | Profile | Use |
|---|---|---|
| `configs/default.yaml` | `strict` | Retraining and ranking with an explicit numerical contract |
| `configs/legacy_features.yaml` | `legacy` | Working with saved historical features |
| Library APIs without a reproducibility configuration | `legacy` | Compatibility with existing callers |

Inference must use the same pipeline YAML/profile and compatible feature artifacts as its training workspace. The `config` field in scoring settings selects that YAML; see [scoring](SCORING.md).

Strict mode establishes a baseline for new runs. It does not recover historical unseeded conformers or bf16 execution. Use a fresh process after changing profiles or seeds, and an unused `paths.work` for each independent validation run or incompatible change to inputs, settings, models or runtime.

## Numerical and artifact contract

The default YAML names each seed scope: global and tree seeds 0, Monroe and Atom-JEPA conformers 42, Kumo context and orientation sampling 0, and Kumo run generators 1 and 2. Atom-JEPA requests one conformer. A top-level `seed` alone controls the tree seed; use `reproducibility.seeds` for the full plan.

Strict inference uses fp32 and math SDPA, disables TF32 and cuDNN autotuning, and enables `torch.use_deterministic_algorithms(True, warn_only=False)`. Atom-JEPA disables automatic cuEquivariance and compilation. RF/ET fit in parallel but predict in a fixed serial tree order; LightGBM uses deterministic, column-wise execution. Model recipes, Kumo orientation and rank averaging remain as specified in [METHOD.md](METHOD.md).

Unsupported deterministic operators and unexpected execution failures stop the run with their cause. There is no automatic GPU-to-CPU retry. Set `reproducibility.device: cpu` for an explicit CPU run where supported; MiniMol's upstream constructor also requires `CUDA_VISIBLE_DEVICES=''` to select CPU.

Monroe builds seeded 3D graphs sequentially, without a timeout or silent 2D fallback. Classified chemistry failures retain `NaN` rows and fixed failure codes. Atom-JEPA records invalid SMILES, missing force-field parameters and insufficient conformers in the same way; it requests the configured conformer count once. MiniMol/SAND errors do not trigger alternative batching. Training drops allowed missing rows. Failed Atom-JEPA library rows are replaced by the mean of valid library vectors; the original failure codes, failed rows and imputed rows remain recorded.

Setup downloads Atom-JEPA revision `bf14d025fc864d689dbad1ac9c55b8b7054af11e`, verifies its config and weights, and writes the local `ATOMJEPA_CHECKPOINT` path to `env.sh`. Strict producers verify both files before model imports and never resolve mutable HF `main`. The SHA-256 contract is in [`src/pgk2delml/artifacts.py`](../src/pgk2delml/artifacts.py); environment and source pins are described in [embedding setup](../environments/embeddings.md).

Cache manifests bind compound rows/order, numerical settings, producer runtime, source/model identities and output hashes. Producers validate that identity before reusing a cache. Changing the producer stack requires recomputation; arrays without the required manifest cannot establish a strict run. Fitted tree models are persisted atomically under `<training_workspace>/models/<ensemble>/<job>.joblib` with content-bound manifests and CPU/thread `runtime_env` metadata so subsequent libraries reuse verified estimators without refitting (preserving `serial_prediction` for RF/ET in strict mode). Both training and scoring jobs also archive pre-percentile raw predictions (`preds_raw/`) and Kumo per-run raw probabilities/orientation diagnostics (`preds_diagnostics/kumo/`).

Consumers of frozen artifacts validate their stored bytes, current compound rows/order and configured numerical profile. They do not load embedding models, initialize a GPU or compare current external weights with the producer's weights. The manifest describes the stack that produced those bytes; installing the models is unnecessary merely to consume a verified frozen artifact.

Keep encoder batch sizes and Kumo query chunks fixed when comparing runs. With `delml.kumo_query_chunk: null`, strict mode uses 512 queries per chunk and legacy mode uses 20,000; a positive integer overrides this. Smaller query chunks do not reduce the full context, whose fp32 attention computation must still fit device memory.

## Validate a subset

Run the staged harness with the model environments and weights already set up, challenge files in `data/raw/`, and curated inputs in `data/reference/`. Use a CUDA-capable machine for the example's `--device cuda`. The fixture root must not exist. `ACCEPTANCE_SOURCE` may point to another checkout containing the inputs and `env.sh`.

```bash
HARNESS_ROOT="$PWD"
ACCEPTANCE_SOURCE="${ACCEPTANCE_SOURCE:-$HARNESS_ROOT}"
source "$ACCEPTANCE_SOURCE/env.sh"
export PYTHONPATH="$HARNESS_ROOT/src"
FIXTURE="$HARNESS_ROOT/work_acceptance_001"

"$PGK2_PY_CORE" "$HARNESS_ROOT/scripts/check_reproducibility.py" prepare \
  --root "$FIXTURE" --source-root "$ACCEPTANCE_SOURCE" \
  --negatives 256 --positives 40 --n-query 96 --n-jobs 5 --batch-size 32 \
  --device cuda --atomjepa-checkpoint "$ATOMJEPA_CHECKPOINT"

for run in A B; do
  for stage in fingerprints kumo-isolation encoders trees kumo select; do
    "$PGK2_PY_CORE" "$HARNESS_ROOT/scripts/check_reproducibility.py" "$stage" \
      --root "$FIXTURE" --run "$run"
  done
done

# Required reuse checks in additional fresh processes; recomputation is an error.
for stage in fingerprints kumo-isolation encoders trees kumo; do
  "$PGK2_PY_CORE" "$HARNESS_ROOT/scripts/check_reproducibility.py" "$stage" \
    --root "$FIXTURE" --run A --reuse-only
done
"$PGK2_PY_CORE" "$HARNESS_ROOT/scripts/check_reproducibility.py" compare --root "$FIXTURE"
```

The launcher uses `PGK2_PY_CORE`, `PGK2_PY_KUMO` and each `PGK2_PY_<MODEL>` interpreter, starting fresh workers for every stage and encoder. The ECFP4-only Kumo isolation check runs before the encoders. The fixture uses actual curated labels, active-learning rows and frozen reference/docking inputs while retaining production estimator counts and recipes. Its reduced context and query counts limit what the check establishes.

Retain `fixture.json`, both run configurations, `A/reports/`, `B/reports/`, cache manifests and `comparison.json`. Comparison requires exact native array bytes by default, including dtype and nonfinite masks, plus failure codes, raw encoder chunks, tree probabilities, per-run Kumo probabilities/orientation decisions, aggregate scores, selected IDs and final CSV bytes. All cached stages, including all five encoders, must pass fresh-process reuse checks; selection is rebuilt and compared.

Raw Kumo probabilities are under `work/diagnostics/{kumo-isolation,kumo}/`; `work/raw_predictions/kumo/` holds the aggregate rank output. Equal ranks or selected IDs alone do not establish numerical repeatability. Nonzero `compare --atol`/`--rtol` relax finite floating-point array comparisons only; input hashes, metadata, nonfinite masks and final CSV bytes still require exact agreement.

For a smaller encoder check, use the matching interpreter and a new output directory after preparing the fixture:

```bash
"$PGK2_PY_MONROE" "$HARNESS_ROOT/scripts/check_determinism.py" \
  --model monroe --n 16 --batch-size 16 --work "$FIXTURE/A/work" \
  --config "$FIXTURE/A/config.yaml" --output "$HARNESS_ROOT/probe_monroe_001"
```

This computes raw embeddings in two fresh processes without pipeline cache reuse. `--reverse-diagnostic` adds an input-order check. The probe covers one encoder; the staged harness also exercises fitting, selection and cache reuse. Reusable CPU contract tests are in `tests/test_reproducibility.py` and `tests/test_reproducibility_checker.py`.

## Full runs and limits

After [setup](../README.md) and [input preparation](../data/raw/README.md), select a YAML with an unused `paths.work` and launch the SLURM workflow:

```bash
FRESH_WORK=1 bash scripts/submit_all.sh
```

Set `CONFIG` to choose another YAML and `INPUT_MANIFEST` for its expected input hashes. The launcher checks inputs and records the configuration and checked hashes under `paths.work/.pgk2-run/`. To compare against a file you produced, supply its digest as `EXPECTED_SCORE_SHA256` when submitting, or verify a completed output directly:

```bash
uv run --locked pgk2delml verify --sha256 "$expected_sha256" --new path/to/test_submission.csv
```

A mismatch returns a nonzero exit status. Pass a reference CSV as the positional argument to `verify` for ranking and selection comparisons. Comparisons with archived challenge results have separate limitations described in [Challenge reference](REFERENCE.md).

Retain the Python/package versions, CUDA/Torch versions, device/GPU, thread settings, profile, seeds, batch/chunk sizes and artifact/source hashes with each validation run. Kumo subset validation used installed Torch **2.14+cu126**; its uv lock now selects that build. Matching dependency versions do not establish numerical equality for a fresh installation. Both uv and the conda fallback pin SDM source `5d663369ff8ead4a78c910dbb8483d558e46627b` and use Kumo checkpoint `v1.0.0`.

Bounded strict repeatability controls do not prove invariance to different batching, historical byte recovery, or byte identity across arbitrary devices, architectures, or package upgrades. Validate independent fresh runs on the intended stack before treating their outputs as a baseline. Challenge ranking reads the checksum-pinned docking table. New libraries skip this ranker by default. You can [supply precomputed scores](SCORING.md#precomputed-docking-scores) for a new library.
