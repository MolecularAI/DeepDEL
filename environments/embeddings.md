# Embedding environments

Each encoder runs in its own environment. The entry point reads `work/compounds.csv` and writes `work/features/<model>.npy` with provenance manifests. Always pass the pipeline YAML used for training or inference.

| Model | Dimension | Source / weights | Local configuration |
|---|---|---|---|
| Monroe | 720 | [blazejba/Monroe](https://github.com/blazejba/Monroe), pretrained checkpoint | `MONROE_HOME`, optional `MONROE_CKPT` |
| MiniMol | 512 | [graphcore-research/minimol](https://github.com/graphcore-research/minimol), package-managed weights | No checkpoint variable |
| SAND | 512 | [pfizer-opensource/SAND](https://github.com/pfizer-opensource/SAND), `sand_k256_m32` | `SAND_HOME`, optional `SAND_CKPT` |
| CheMeleon | 2048 | [JacksonBurns/chemeleon](https://github.com/JacksonBurns/chemeleon), Zenodo weights | `CHEMELEON_CKPT` |
| Atom-JEPA | 768 | [khelverskovp/atom-jepa](https://github.com/khelverskovp/atom-jepa), `molecules` checkpoint | `reproducibility.atomjepa_checkpoint` or `ATOMJEPA_CHECKPOINT` |

## Setup

Run setup with `uv`, `git` and internet access available so weights are downloaded before offline execution:

```bash
bash scripts/setup_envs.sh
source env.sh
export PYTHONPATH="$PWD/src"
```

Setup creates the core and Kumo environments plus one per encoder, using each project's `pyproject.toml` and `uv.lock`. For a subset, pass names such as `bash scripts/setup_envs.sh monroe atomjepa`. Core and MiniMol use Python 3.11.15; the other scoring environments use Python 3.12.13. Generated `env.sh` records `PGK2_PY_<MODEL>` and the local source/checkpoint paths.

The pinned uv route is the canonical installation path. The conda YAML alternatives are unlocked and do not define an equivalent Torch/CUDA build; they require independent validation.

Setup stops before syncing an existing environment with incompatible CUDA package owners. Use a fresh checkout rather than updating a mixed CUDA installation in place; uninstalling an overlapping owner can remove another package's libraries.

Setup verifies checkpoint/config bytes against [`configs/model_artifacts.json`](../configs/model_artifacts.json). MiniMol's wheel already bundles its weights; verification reads its distribution files without constructing a model.

After preparing a workspace, run an encoder with its matching interpreter:

```bash
"$PGK2_PY_MONROE" -m pgk2delml.embeddings monroe \
  --work work --config configs/default.yaml --batch-size 128
```

Use the configured work path instead of `work` for other workspaces. Output and intermediate chunks are validated before reuse; use a fresh workspace after incompatible changes to the producer stack.

## Pins and compatibility

Setup pins external Monroe source to `57238edfffea03808abe761a00cd9a75fa41bb95` and SAND source to `5d753d3a42758550f1d0f5aaf24317a26e25fbc7`, with the SAND `v1.0.0` checkpoint. Atom-JEPA config/weights come from immutable HF revision `bf14d025fc864d689dbad1ac9c55b8b7054af11e`. Setup writes the verified local snapshot to `ATOMJEPA_CHECKPOINT`; strict producers check both SHA-256 digests against [`pgk2delml.artifacts`](../src/pgk2delml/artifacts.py) before model imports.

Keep the locked dependencies together. Atom-JEPA pins RDKit `2026.9.1` because ETKDG conformers depend on its release. MiniMol pins NumPy `1.26.4`, SciPy `1.12.0` and runtime setuptools `75.1.0` for Graphium's float16 sparse matrices and `pkg_resources` import; its isolated source builds use separately pinned tools. Its PyG extensions use the Torch 2.6.0/CUDA 12.4 wheel index specified in `environments/minimol/pyproject.toml`. SAND and Monroe also require their import-time dependencies, including `faiss`/`zarr` and `wandb`, respectively.

The cu126 environments target Linux x86_64 and pin Torch **2.13.0** for Monroe/SAND, **2.14.0** for CheMeleon/Kumo, and **2.11.0** for Atom-JEPA, with their matching Triton/CUDA dependencies. Atom-JEPA requires Python 3.11 or later because of its CUDA binding dependency; setup uses 3.12.13. Core and MiniMol retain their separate existing locks.

Kumo uses checkpoint `v1.0.0` and SDM source `5d663369ff8ead4a78c910dbb8483d558e46627b`. Its isolated source builds pin the build toolchain separately from runtime dependencies. Subset validation used installed Torch **2.14+cu126**. A matching lock fixes installation inputs; fresh installations still require numerical validation, and the per-run manifest records the actual producer runtime.

## Profiles and validation

`configs/default.yaml` selects `strict`: conformer seeds 42, one Atom-JEPA conformer, fp32 inference, math SDPA, deterministic algorithms, and automatic cuEquivariance/compilation disabled for Atom-JEPA. Configure seeds and device through the pipeline YAML before launching a fresh process. Training and inference must share that profile and compatible feature artifacts; see the [reproducibility contract and validation commands](../docs/REPRODUCIBILITY.md#profiles).

Classified Monroe and Atom-JEPA chemistry failures retain `NaN` rows and fixed codes; unexpected failures stop the run. Atom-JEPA requests the configured conformer count once. MiniMol/SAND errors propagate without changing batches. Training drops allowed missing rows; failed Atom-JEPA library rows use the recorded mean-vector imputation policy.

For `profile: legacy` or encoder factories called without configuration, these environment options remain available:

| Variable | Effect |
|---|---|
| `MONROE_CONFORMER_SEED=<int>` | Seed each molecule's Monroe conformer; unset preserves upstream unseeded behavior |
| `ATOMJEPA_DETERMINISTIC=1` | Use fp32 and deterministic algorithms instead of automatic GPU precision |
| `ATOMJEPA_CONFORMER_SEED=<int>` | Atom-JEPA conformer seed, default 42 |
| `ATOMJEPA_NCONF=<int>` | Atom-JEPA conformer count, default 1 |

Strict YAML settings take precedence over these legacy options. Changing them changes the embedding artifact and requires validation. `scripts/check_determinism.py` compares fresh encoder processes; `scripts/check_reproducibility.py` also checks model fitting, selection and cache reuse. `slurm/check_embeddings.sbatch` compares samples with stored matrices, which serves a different purpose from strict repeatability validation. No profile guarantees byte identity across hardware, runtime upgrades or batching changes.
