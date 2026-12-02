#!/usr/bin/env bash
# Recria do zero os dois ambientes do projeto (PPO e FastTD3).
#
#   scripts/setup_envs.sh            # usa os lockfiles (versoes exatas)
#   scripts/setup_envs.sh --fresh    # resolve versoes de novo e reescreve os lockfiles
#
# Nao precisa de sudo nem de python3-venv: o venv e criado com --without-pip e o
# pip e instalado nele pelo pip do sistema.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
FRESH=0; [[ "${1:-}" == "--fresh" ]] && FRESH=1

PLAYGROUND_COMMIT=56420458c8d81acd6942779d9dab327382117175   # google-deepmind/mujoco_playground
FASTTD3_COMMIT=229ed59bbf43ea2f7a2d5d90d1076314839944d7      # younggyoseo/FastTD3

clone_at() {  # url dir commit patch
  local url="$1" dir="$2" commit="$3" patch="$4"
  if [[ ! -d "$dir/.git" ]]; then
    git clone "$url" "$dir"
  fi
  git -C "$dir" fetch -q origin "$commit" 2>/dev/null || true
  git -C "$dir" checkout -q "$commit"
  if git -C "$dir" apply --check "$ROOT/$patch" 2>/dev/null; then
    git -C "$dir" apply "$ROOT/$patch"
    echo "patch aplicado: $patch"
  elif git -C "$dir" apply --reverse --check "$ROOT/$patch" 2>/dev/null; then
    echo "patch ja aplicado: $patch"
  else
    echo "ERRO: $patch nao se aplica em $dir" >&2; exit 1
  fi
}

mkdir -p external
clone_at https://github.com/google-deepmind/mujoco_playground external/mujoco_playground \
  "$PLAYGROUND_COMMIT" envs/patches/playground-raw-obs.patch
clone_at https://github.com/younggyoseo/FastTD3 external/FastTD3 \
  "$FASTTD3_COMMIT" envs/patches/fasttd3-playground-0.2.patch

make_venv() {  # nome
  local v=".venvs/$1"
  if [[ ! -x "$v/bin/python" ]]; then
    python3 -m venv --without-pip "$v"
    pip --python "$v/bin/python" install -q pip
  fi
}

PG="external/mujoco_playground/rss2025"

# --- PPO (Brax/JAX) --------------------------------------------------------
make_venv ppo
P=.venvs/ppo/bin/python
if [[ $FRESH == 0 && -f envs/ppo.lock.txt ]]; then
  $P -m pip install -r envs/ppo.lock.txt
else
  # jax<0.10: brax 0.14.2 ainda usa jax.device_put_replicated (removido no 0.10)
  $P -m pip install "jax[cuda12]==0.9.2" "flax<0.12.12"
  $P -m pip install tensorboardX wandb rliable pandas
fi
$P -m pip install --no-deps -e "$PG"
[[ $FRESH == 1 ]] && $P -m pip freeze --exclude-editable > envs/ppo.lock.txt

# --- FastTD3 (PyTorch + JAX) -----------------------------------------------
make_venv fasttd3
P=.venvs/fasttd3/bin/python
if [[ $FRESH == 0 && -f envs/fasttd3.lock.txt ]]; then
  $P -m pip install -r envs/fasttd3.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu128
else
  # torch >= 2.7 com cu128 e o minimo para Blackwell (sm_120)
  $P -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
  $P -m pip install "jax[cuda12]==0.9.2" "flax<0.12.12"
  $P -m pip install tensordict "gymnasium<1.0.0" matplotlib moviepy pandas \
    protobuf tqdm wandb tyro loguru rliable
fi
$P -m pip install --no-deps -e "$PG"
[[ $FRESH == 1 ]] && $P -m pip freeze --exclude-editable > envs/fasttd3.lock.txt

echo
echo "Verificando..."
XLA_PYTHON_CLIENT_PREALLOCATE=false .venvs/ppo/bin/python scripts/check_env.py 2>&1 | grep -E "^(jax|Go1|compil|[0-9]+ passos|OK)"
XLA_PYTHON_CLIENT_PREALLOCATE=false .venvs/fasttd3/bin/python scripts/check_env.py --torch 2>&1 | grep -E "^(jax|torch|dlpack|Go1|compil|[0-9]+ passos|OK)"
