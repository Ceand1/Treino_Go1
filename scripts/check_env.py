import argparse
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

parser = argparse.ArgumentParser()
parser.add_argument("--torch", action="store_true", help="testa PyTorch e dlpack")
parser.add_argument("--env", default="Go1JoystickFlatTerrain")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--impl", default="jax", choices=["jax", "warp"],
                    help="backend de fisica (train-jax-ppo usa 'jax' por padrao)")
args = parser.parse_args()

import jax 
import jax.numpy as jp 

print(f"jax {jax.__version__}  devices={jax.devices()}  backend={jax.default_backend()}")
assert jax.default_backend() == "gpu", "JAX nao encontrou a GPU"
x = jp.ones((2048, 2048))
print("jax matmul ok:", float((x @ x).sum()))

if args.torch:
    import torch

    cap = torch.cuda.get_device_capability(0)
    print(f"torch {torch.__version__}  cuda={torch.version.cuda}  "
          f"gpu={torch.cuda.get_device_name(0)}  capability={cap}")
    assert cap == (12, 0), f"capability inesperada: {cap}"
    assert "sm_120" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print("torch bf16 matmul ok:", float((a @ a).float().abs().mean()))
    # dlpack JAX <-> torch (usado pelo FastTD3)
    t = torch.utils.dlpack.from_dlpack(jp.arange(8.0))
    back = jax.dlpack.from_dlpack(t * 2)
    assert float(back.sum()) == 56.0
    print("dlpack jax<->torch ok")

from mujoco_playground import registry, wrapper  

assert args.env in registry.locomotion.ALL_ENVS, registry.locomotion.ALL_ENVS
cfg = registry.get_default_config(args.env)
cfg.impl = args.impl
env = registry.load(args.env, config=cfg)
print(f"{args.env} [impl={args.impl}]: obs={env.observation_size} act={env.action_size} "
      f"episode_length={cfg.episode_length} ctrl_dt={cfg.ctrl_dt}")

benv = wrapper.wrap_for_brax_training(
    env, episode_length=cfg.episode_length, action_repeat=cfg.action_repeat,
    randomization_fn=None,
)
keys = jax.random.split(jax.random.PRNGKey(0), args.num_envs)
reset = jax.jit(benv.reset)
step = jax.jit(benv.step)

t0 = time.time()
state = reset(keys)
act = jp.zeros((args.num_envs, env.action_size))
state = step(state, act)
jax.block_until_ready(state.obs)
print(f"compilacao (reset+step): {time.time() - t0:.1f}s")
assert "raw_obs" in state.info, "patch raw_obs nao aplicado"

n = 200
t0 = time.time()
for _ in range(n):
    state = step(state, act)
jax.block_until_ready(state.obs)
dt = time.time() - t0
print(f"{n} passos x {args.num_envs} envs em {dt:.2f}s -> {n * args.num_envs / dt:,.0f} passos/s")
print("OK")
