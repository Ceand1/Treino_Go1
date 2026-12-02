import argparse
import json
import sys
from pathlib import Path

import jax
import torch
import torch.utils.dlpack as tpack

SCRIPTS_DIR = Path(__file__).resolve().parent
FASTTD3_DIR = SCRIPTS_DIR.parent / "external" / "FastTD3" / "fast_td3"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(FASTTD3_DIR))
import pipeline_common as pc 
from fast_td3 import Actor  
from fast_td3_utils import EmpiricalNormalization  

SCRIPT = str(Path(__file__).resolve())
TRAIN_SCRIPT = str(FASTTD3_DIR / "train.py")

# Padroes do FastTD3 para o Go1 (Go1JoystickFlatTerrainArgs + MuJoCoPlaygroundArgs):
# lr 3e-4, num_updates 8, num_steps 1, std 0.2-0.8, policy_noise 0.2, gamma 0.97.
CONFIGS = {
    "A_padrao": {},
    "B_utd_baixo": {"num_updates": 4},
    "C_nstep3_menos_ruido": {"num_steps": 3, "std_max": 0.4, "policy_noise": 0.1},
}
FIXED_ARGS = {
    "buffer_size": 4096,     # por ambiente (o artigo usa 10240); ~5,2 GB de VRAM com 1024 envs
    "batch_size": 8192,      # o artigo usa 32768
    "num_eval_envs": 16,     # avaliacao interna desligada; so evita alocar 1024 envs
    "eval_interval": 0,
    "render_interval": 0,
}  # save_interval sai do orcamento (ver train_args): NUM_CHECKPOINTS intermediarios
DEFAULT_BUDGET = 20_000  # iteracoes (cada uma = num_envs passos; ~26 min com 1024 envs)
QUICK = {"budget": 1_500, "tune_seeds": [100], "test_seeds": [1, 2], "episodes": 256}


class TorchPolicy:
    """Politica deterministica do FastTD3 vista como funcao JAX -> JAX (via dlpack)."""

    def __init__(self, actor, normalizer=None):
        self.actor = actor
        self.normalizer = normalizer

    @torch.no_grad()
    def __call__(self, obs):
        o = obs["state"] if isinstance(obs, dict) else obs
        x = tpack.from_dlpack(o)
        if self.normalizer is not None:
            x = self.normalizer(x, update=False)
        act = self.actor(x).float().contiguous()  
        return jax.dlpack.from_dlpack(act)


def final_checkpoint(run_dir: Path) -> Path:
    ckpts = sorted((run_dir / "models").glob("*_final.pt"))
    assert len(ckpts) == 1, f"esperava 1 checkpoint final em {run_dir / 'models'}: {ckpts}"
    return ckpts[0]


def load_checkpoint(path: Path) -> dict:
    ck = torch.load(path, map_location="cuda", weights_only=False)
    # Checagem: um checkpoint gravado antes da copia GPU->CPU terminar sai zerado.
    assert ck["actor_state_dict"]["fc_mu.0.weight"].abs().sum() > 0, \
        f"checkpoint com ator zerado: {path}"
    norm_state = ck.get("obs_normalizer_state")
    assert norm_state is None or int(norm_state["count"]) > 0, \
        f"checkpoint com normalizador nao treinado: {path}"
    return ck


def build_policy(ck: dict, n_obs: int, n_act: int) -> TorchPolicy:
    targs = ck["args"]
    device = torch.device("cuda")
    actor = Actor(
        n_obs=n_obs, n_act=n_act, num_envs=targs["num_envs"],
        init_scale=targs["init_scale"], hidden_dim=targs["actor_hidden_dim"],
        std_min=targs["std_min"], std_max=targs["std_max"],
        sim_type=targs.get("sim_type", ""), sim_dimension=targs.get("sim_dimension", 64),
        seq_len=targs.get("actor_seq_len", 8), device=device,
    )
    actor.load_state_dict(ck["actor_state_dict"])
    actor.eval()

    normalizer = None
    if ck.get("obs_normalizer_state") is not None:
        normalizer = EmpiricalNormalization(shape=n_obs, device=device)
        normalizer.load_state_dict(ck["obs_normalizer_state"])
        normalizer.eval()
    return TorchPolicy(actor, normalizer)


def load_policy(ckpt_path: Path, env) -> TorchPolicy:
    """Politica deterministica de um checkpoint."""
    obs_size = env.observation_size
    n_obs = obs_size["state"][0] if isinstance(obs_size, dict) else obs_size
    return build_policy(load_checkpoint(ckpt_path), n_obs, env.action_size)


def list_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """(passos de ambiente, arquivo) de cada checkpoint, em ordem; o ultimo e o final."""
    ckpts = []
    for f in (run_dir / "models").glob("*.pt"):
        meta = torch.load(f, map_location="cpu", weights_only=False)
        ckpts.append((meta["global_step"] * meta["args"]["num_envs"], f))
    return sorted(ckpts)


def cmd_eval(a):
    run_dir = Path(a.run_dir)
    ckpt = final_checkpoint(run_dir)
    env, _ = pc.make_eval_env(a.impl)
    policy_fn = load_policy(ckpt, env)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)

    res = pc.evaluate_policy(policy_fn, a.key, a.episodes, a.impl)
    rc = pc.read_json(run_dir / "run_config.json")
    res.update(config=rc["config"], train_seed=rc["seed"], global_step=ck["global_step"])
    pc.write_json(Path(a.out_json), res)


def train_args(cfg_name, seed, budget, num_envs) -> list[str]:
    """Argumentos de linha de comando do train.py original."""
    a = {"env_name": pc.ENV_NAME, "exp_name": f"pipeline_{cfg_name}", "seed": seed,
         "num_envs": num_envs, "total_timesteps": budget,
         # salva em 10%, 20%, ..., 90%; o train.py grava o 100% como *_final.pt
         "save_interval": max(budget // pc.NUM_CHECKPOINTS, 1),
         **FIXED_ARGS, **CONFIGS[cfg_name]}
    cli = []
    for k, v in a.items():
        cli += [f"--{k}", str(v)]
    return cli + ["--no-use_wandb"]


def train_cmd(args, cfg_name, seed, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    cli = train_args(cfg_name, seed, args.budget, args.num_envs)
    pc.write_json(run_dir / "run_config.json", {
        "config": cfg_name, "seed": seed, "impl": args.impl,
        "hparams": {**FIXED_ARGS, **CONFIGS[cfg_name]}, "train_cli": cli})
    env_extra = {"PLAYGROUND_IMPL": args.impl}
    overrides = pc.ENV_OVERRIDES.get(pc.ENV_NAME)
    if overrides:
        env_extra["PLAYGROUND_CONFIG_OVERRIDES"] = json.dumps(overrides)
    return [sys.executable, TRAIN_SCRIPT, *cli], env_extra, run_dir


def eval_cmd(args, run_dir, key, out_json):
    cmd = [sys.executable, SCRIPT, "_eval", "--run_dir", str(run_dir), "--impl", args.eval_impl,
           "--key", str(key), "--episodes", str(args.episodes), "--out_json", str(out_json)]
    return cmd, pc.eval_env_vars(args.eval_impl), None


def parse_eval_args(argv: list[str]):
    p = argparse.ArgumentParser(prog="pipeline_fasttd3.py _eval")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--impl", required=True)
    p.add_argument("--key", type=int, required=True)
    p.add_argument("--episodes", type=int, required=True)
    p.add_argument("--out_json", required=True)
    return p.parse_args(argv)


def parse_pipeline_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    pc.add_common_args(p, DEFAULT_BUDGET, "iteracoes por run de treino (x num_envs = passos)")
    args = p.parse_args()
    if args.quick:
        vars(args).update(QUICK)
    return args


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_eval":
        return cmd_eval(parse_eval_args(sys.argv[2:]))

    args = parse_pipeline_args()
    configs = {k: CONFIGS[k] for k in (args.configs or CONFIGS)}
    pc.run_pipeline(algo="fasttd3", configs=configs, args=args,
                    train_cmd=train_cmd, eval_cmd=eval_cmd)


if __name__ == "__main__":
    main()
