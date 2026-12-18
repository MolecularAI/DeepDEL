# Shared settings for the SLURM scripts. Submit every script from the repository root:  sbatch slurm/<script>.sbatch
# Python of each environment and the locations of external code/weights come from env.sh, which scripts/setup_envs.sh writes
# (uv setup). Without it, point the PGK2_PY_* variables below to your own environments (conda: environments/*.yml).
export PGK2_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -f "$PGK2_ROOT/env.sh" ]; then
    source "$PGK2_ROOT/env.sh"
fi
export PGK2_PY_CORE="${PGK2_PY_CORE:-python}"          # environments/core.yml
export PGK2_PY_KUMO="${PGK2_PY_KUMO:-python}"          # environments/kumo.yml (GPU)
export PYTHONPATH="$PGK2_ROOT/src:${PYTHONPATH:-}"
cd "$PGK2_ROOT"

PGK2_CLI_OPTIONS=()
if [ -n "${CONFIG:-}" ]; then
    PGK2_CLI_OPTIONS+=(--config "$CONFIG")
fi
if [ -n "${MODE:-}" ]; then
    PGK2_CLI_OPTIONS+=(--mode "$MODE")
fi

pgk2_workdir() {
    "$PGK2_PY_CORE" -c 'import sys
from pgk2delml.config import Workspace, load_config
print(Workspace.from_config(load_config(sys.argv[1] or None)).work)' "${CONFIG:-}"
}

# Environments of the pretrained embedding models (environments/embeddings.md) and the local copies of their code.
export PGK2_PY_MONROE="${PGK2_PY_MONROE:-python}";       export MONROE_HOME="${MONROE_HOME:-}"
export PGK2_PY_MINIMOL="${PGK2_PY_MINIMOL:-python}"
export PGK2_PY_SAND="${PGK2_PY_SAND:-python}";           export SAND_HOME="${SAND_HOME:-}"
export PGK2_PY_CHEMELEON="${PGK2_PY_CHEMELEON:-python}"
export PGK2_PY_ATOMJEPA="${PGK2_PY_ATOMJEPA:-python}"
