import argparse
import csv
import functools
import sys
import time
from pathlib import Path

import jax
from brax.io import model
from brax.training import types
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_common as pc 

SCRIPT = str(Path(__file__).resolve())
CKPT_DIR = "checkpoints"  

# Valores publicados pelo Playground para o Go1 (locomotion_params.py):
# lr 3e-4, entropia 1e-2, desconto 0.97, unroll 20, 4 epocas por lote, clip 0.3.
CONFIGS = {
    "A_padrao": {},
    "B_conservador": {"learning_rate": 1e-4, "entropy_cost": 5e-3, "clipping_epsilon": 0.2},
    "C_horizonte_longo": {"discounting": 0.99, "unroll_length": 32, "learning_rate": 5e-4},
}
# Arquitetura fixa em todas as configuracoes (nao faz parte da busca):
# ator 512-256-128 (igual ao FastTD3); critico com as mesmas camadas ocultas do
# critico do FastTD3 (1024-512-256). O padrao do Playground e 512-256-128.
POLICY_HIDDEN = (512, 256, 128)
VALUE_HIDDEN = (1024, 512, 256)
# Passos de ambiente por run
DEFAULT_BUDGET = 100_000_000
QUICK = {"budget": 16_384_000, "tune_seeds": [100], "test_seeds": [1, 2], "episodes": 256}


def ppo_params(cfg_name: str, num_timesteps: int, num_envs: int):
    p = locomotion_params.brax_ppo_config(pc.ENV_NAME)
    p.num_timesteps = num_timesteps
    p.num_envs = num_envs
    # Frequencia do log de treino e dos checkpoints (a avaliacao interna fica
    # desligada). O Brax chama o callback no passo 0 e depois de cada um dos
    # num_evals - 1 blocos: com NUM_CHECKPOINTS + 1 saem 0%, 10%, ..., 100%.
    p.num_evals = pc.NUM_CHECKPOINTS + 1
    p.network_factory.policy_hidden_layer_sizes = POLICY_HIDDEN
    p.network_factory.value_hidden_layer_sizes = VALUE_HIDDEN
    for k, v in CONFIGS[cfg_name].items():
        p[k] = v
    p.num_timesteps = round_budget(p, num_timesteps)
    return p


def round_budget(p, num_timesteps: int) -> int:
    """Orcamento que o Brax realmente executa, arredondado para o mais proximo.
    """
    block = (p.batch_size * p.unroll_length * p.num_minibatches * p.action_repeat
             * max(p.num_resets_per_eval, 1) * (p.num_evals - 1))
    return max(round(num_timesteps / block), 1) * block


def make_networks(p, env):
    preprocess = (running_statistics.normalize if p.normalize_observations
                  else types.identity_observation_preprocessor)
    return ppo_networks.make_ppo_networks(
        env.observation_size, env.action_size,
        preprocess_observations_fn=preprocess, **p.network_factory)


class CurveLogger:
    """progress_fn do Brax: grava a curva de treino em CSV e imprime o retorno."""

    def __init__(self, path: Path):
        self.file = open(path, "w", newline="")
        self.writer = None
        self.t0 = time.time()

    def __call__(self, step, metrics):
        row = {"env_steps": step, "seconds": round(time.time() - self.t0, 1),
               **{k: float(v) for k, v in metrics.items()
                  if k.startswith(("episode/", "training/"))}}
        if self.writer is None:
            self.writer = csv.DictWriter(self.file, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow({k: row.get(k) for k in self.writer.fieldnames})
        self.file.flush()
        print(f"{step}: {row.get('episode/sum_reward', float('nan')):.3f} "
              f"({row['seconds']:.0f}s)", flush=True)

    def close(self):
        self.file.close()


class CheckpointSaver:
    """policy_params_fn do Brax: salva (normalizador, politica, valor) a cada log."""

    def __init__(self, ckpt_dir: Path):
        self.dir = ckpt_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, step, make_policy, params):
        model.save_params(str(self.dir / f"step_{int(step):012d}.pkl"), params)


def cmd_train(a):
    run_dir = Path(a.run_dir)
    p = ppo_params(a.config, a.budget, a.num_envs)
    cfg = registry.get_default_config(pc.ENV_NAME)
    cfg.impl = a.impl
    env = pc.load_env(cfg)

    params = {k: v for k, v in p.to_dict().items() if k not in ("network_factory", "num_eval_envs")}
    network_factory = functools.partial(ppo_networks.make_ppo_networks, **p.network_factory)

    curve = CurveLogger(run_dir / "train_curve.csv")
    try:
        _, trained, _ = ppo.train(
            environment=env, **params, network_factory=network_factory, seed=a.seed,
            wrap_env_fn=wrapper.wrap_for_brax_training, progress_fn=curve,
            policy_params_fn=CheckpointSaver(run_dir / CKPT_DIR),
            run_evals=False,          # avaliacao interna usa chave derivada da seed: desligada
            log_training_metrics=True,
        )
    finally:
        curve.close()
    model.save_params(str(run_dir / "params.pkl"), trained)
    pc.write_json(run_dir / "run_config.json",
                  {"config": a.config, "hparams": p.to_dict(), "seed": a.seed, "impl": a.impl})


def deterministic_actions(policy, obs):
    key = jax.random.PRNGKey(0)  # ignorada: politica deterministica
    return policy(obs, key)[0]


def load_policy(run_dir: Path, params_path: Path, env):
    """Politica deterministica de um arquivo de pesos."""
    rc = pc.read_json(run_dir / "run_config.json")
    p = ppo_params(rc["config"], 1, 1)
    params = model.load_params(str(params_path))
    policy = ppo_networks.make_inference_fn(make_networks(p, env))(params, deterministic=True)
    return jax.jit(functools.partial(deterministic_actions, policy))


def list_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """(passos de ambiente, arquivo) de cada checkpoint, em ordem; o ultimo e o final."""
    ckpts = [(int(f.stem.split("_")[1]), f) for f in sorted((run_dir / CKPT_DIR).glob("step_*.pkl"))]
    if not ckpts and (run_dir / "params.pkl").exists():  # run antigo, sem intermediarios
        rc = pc.read_json(run_dir / "run_config.json")
        ckpts = [(int(rc["hparams"]["num_timesteps"]), run_dir / "params.pkl")]
    return ckpts


def cmd_eval(a):
    run_dir = Path(a.run_dir)
    rc = pc.read_json(run_dir / "run_config.json")
    env, _ = pc.make_eval_env(a.impl)
    policy_fn = load_policy(run_dir, run_dir / "params.pkl", env)

    res = pc.evaluate_policy(policy_fn, a.key, a.episodes, a.impl)
    res.update(config=rc["config"], train_seed=rc["seed"])
    pc.write_json(Path(a.out_json), res)


def train_cmd(args, cfg_name, seed, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, SCRIPT, "_train", "--run_dir", str(run_dir), "--impl", args.impl,
           "--config", cfg_name, "--seed", str(seed), "--budget", str(args.budget),
           "--num_envs", str(args.num_envs)]
    return cmd, None, None


def eval_cmd(args, run_dir, key, out_json):
    cmd = [sys.executable, SCRIPT, "_eval", "--run_dir", str(run_dir), "--impl", args.eval_impl,
           "--key", str(key), "--episodes", str(args.episodes), "--out_json", str(out_json)]
    return cmd, pc.eval_env_vars(args.eval_impl), None


def parse_subcommand(sub: str, argv: list[str]):
    p = argparse.ArgumentParser(prog=f"pipeline_ppo.py {sub}")
    p.add_argument("--run_dir", required=True)
    p.add_argument("--impl", required=True)
    if sub == "_train":
        p.add_argument("--config", required=True, choices=list(CONFIGS))
        p.add_argument("--seed", type=int, required=True)
        p.add_argument("--budget", type=int, required=True)
        p.add_argument("--num_envs", type=int, required=True)
    else:
        p.add_argument("--key", type=int, required=True)
        p.add_argument("--episodes", type=int, required=True)
        p.add_argument("--out_json", required=True)
    return p.parse_args(argv)


def parse_pipeline_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    pc.add_common_args(p, DEFAULT_BUDGET, "passos de ambiente por run de treino")
    args = p.parse_args()
    if args.quick:
        vars(args).update(QUICK)
    return args


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_train":
        return cmd_train(parse_subcommand("_train", sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "_eval":
        return cmd_eval(parse_subcommand("_eval", sys.argv[2:]))

    args = parse_pipeline_args()
    configs = {k: CONFIGS[k] for k in (args.configs or CONFIGS)}
    pc.run_pipeline(algo="ppo", configs=configs, args=args,
                    train_cmd=train_cmd, eval_cmd=eval_cmd)


if __name__ == "__main__":
    main()
