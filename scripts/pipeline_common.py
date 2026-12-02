from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jp
import numpy as np
from mujoco_playground import registry
from scipy.stats import trim_mean

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV = "Go1JoystickFlatTerrain"
# Ambiente do Playground; trocar com PIPELINE_ENV=Go1JoystickRoughTerrain (herdado
# pelos subprocessos de treino e avaliacao).
ENV_NAME = os.environ.get("PIPELINE_ENV", DEFAULT_ENV)

PIPELINE_DIR = ROOT / "results" / ("pipeline" if ENV_NAME == DEFAULT_ENV
                                   else f"pipeline_{ENV_NAME}")

ANALYSIS_DIR = ROOT / "results" / ("analysis" if ENV_NAME == DEFAULT_ENV
                                   else f"analysis_{ENV_NAME}")
ENV_LABELS = {"Go1JoystickFlatTerrain": "terreno plano",
              "Go1JoystickRoughTerrain": "terreno acidentado"}
ENV_LABEL = ENV_LABELS.get(ENV_NAME, ENV_NAME)


ENV_OVERRIDES = {"Go1JoystickRoughTerrain": {"njmax": 200}}

TUNE_SEEDS = (100, 101)          # treino na fase de ajuste
TEST_SEEDS = (1, 2, 3, 4, 5)     # treino na fase de teste
VAL_KEY = 10_000                 # episodios de validacao
TEST_KEY = 20_000                # episodios de teste
NUM_EVAL_EPISODES = 1024

# Checkpoints intermediarios por run de treino 
NUM_CHECKPOINTS = 10

CURVE_KEY = 30_000     # episodios das curvas de aprendizado 
COMMAND_KEY = 40_000   # estados iniciais da grade de comandos 
NO_RESAMPLE = 10**6    # passos ate o ambiente sortear outro comando

SUBPROCESS_ENV = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "WANDB_MODE": "offline"}


def check_splits(tune_seeds, test_seeds, val_key, test_key):
    tune, test = set(tune_seeds), set(test_seeds)
    assert not tune & test, f"seeds de ajuste e de teste se sobrepoem: {tune & test}"
    train_keys = tune | test
    assert val_key not in train_keys, "VAL_KEY coincide com uma seed de treino"
    assert test_key not in train_keys, "TEST_KEY coincide com uma seed de treino"
    assert val_key != test_key, "VAL_KEY e TEST_KEY precisam ser diferentes"


def make_eval_env(impl: str):
    cfg = registry.get_default_config(ENV_NAME)
    cfg.impl = impl
    return load_env(cfg), cfg


def load_env(cfg):
    return registry.load(ENV_NAME, config=cfg, config_overrides=ENV_OVERRIDES.get(ENV_NAME))


def _masked(alive, value):
    return jp.where(alive, value, 0.0)


def _eval_step(env, state, action, alive, acc):
    """Um passo do lote de episodios, acumulando as metricas dos ainda vivos."""
    nxt = jax.vmap(env.step)(state, action)
    cmd = nxt.info["command"]
    linvel = jax.vmap(env.get_local_linvel)(nxt.data)[:, :2]
    yaw = jax.vmap(env.get_gyro)(nxt.data)[:, 2]
    acc = {
        "ret": acc["ret"] + _masked(alive, nxt.reward),
        "length": acc["length"] + _masked(alive, 1.0),
        "lin_err": acc["lin_err"] + _masked(alive, jp.linalg.norm(linvel - cmd[:, :2], axis=-1)),
        "yaw_err": acc["yaw_err"] + _masked(alive, jp.abs(yaw - cmd[:, 2])),
        "act_rate": acc["act_rate"] + _masked(alive, jp.sum((action - acc["prev_act"]) ** 2, -1)),
        "prev_act": action,
    }
    alive = alive & (nxt.done < 0.5)
    return nxt, alive, acc


def fix_command(state, command):
    """Fixa o comando de velocidade (um por episodio ou um para todos) e
    impede o ambiente de sortear outro."""
    info = {**state.info,
            "command": jp.broadcast_to(command, state.info["command"].shape).astype(jp.float32),
            "steps_until_next_cmd": jp.full_like(state.info["steps_until_next_cmd"], NO_RESAMPLE)}
    return state.replace(info=info)


@functools.lru_cache(maxsize=None)
def compiled_eval_env(impl: str):
    """Ambiente e funcoes jitadas, compilados uma vez por processo e backend."""
    env, cfg = make_eval_env(impl)
    return {"env": env, "episode_length": cfg.episode_length,
            "reset": jax.jit(jax.vmap(env.reset)),
            "step": jax.jit(functools.partial(_eval_step, env)),
            "fix_command": jax.jit(fix_command)}


def run_episodes(policy_fn: Callable, key: int, num_episodes: int, impl: str,
                 commands=None) -> dict:
    """Roda episodios completos em lote; devolve as metricas POR EPISODIO.
    """
    c = compiled_eval_env(impl)
    n = num_episodes
    state = c["reset"](jax.random.split(jax.random.PRNGKey(key), n))
    alive = jp.ones(n, dtype=bool)
    zeros = jp.zeros(n)
    acc = {"ret": zeros, "length": zeros, "lin_err": zeros, "yaw_err": zeros,
           "act_rate": zeros, "prev_act": jp.zeros((n, c["env"].action_size))}
    if commands is not None:
        commands = jp.asarray(commands, dtype=jp.float32)
        state = c["fix_command"](state, commands)

    for _ in range(c["episode_length"]):
        action = policy_fn(state.obs)
        state, alive, acc = c["step"](state, action, alive, acc)
        if commands is not None:
            state = c["fix_command"](state, commands)
    jax.block_until_ready(acc["ret"])

    length = acc["length"]
    steps = jp.maximum(length, 1.0)
    per_ep = {
        "return": acc["ret"],
        "length": length,
        "lin_vel_err": acc["lin_err"] / steps,
        "yaw_rate_err": acc["yaw_err"] / steps,
        "action_rate": acc["act_rate"] / steps,
        "fell": (length < c["episode_length"]).astype(jp.float32),
    }
    return {k: np.asarray(v) for k, v in per_ep.items()}


def summarize_episodes(per_ep: dict) -> dict:
    out = {f"{k}_mean": float(v.mean()) for k, v in per_ep.items()}
    out["return_std"] = float(per_ep["return"].std())
    return out


def evaluate_policy(policy_fn: Callable, key: int, num_episodes: int, impl: str) -> dict:
    """Avaliacao padrao: `num_episodes` episodios com comandos sorteados, resumidos."""
    t0 = time.time()
    out = summarize_episodes(run_episodes(policy_fn, key, num_episodes, impl))
    out.update(eval_key=key, num_episodes=num_episodes, impl=impl,
               eval_seconds=time.time() - t0)
    return out


def iqm(x) -> float:
    return float(trim_mean(np.asarray(x, dtype=float), 0.25))


def bootstrap_ci(x, stat=iqm, n=5000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = [stat(rng.choice(x, size=len(x), replace=True)) for _ in range(n)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def mean_of(rows: list[dict], field: str) -> float:
    return sum(r[field] for r in rows) / len(rows)


def write_json(path: Path, obj):
    """Grava de forma atomica (arquivo temporario + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text())


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_subprocess(cmd: list[str], log_path: Path, env_extra: dict | None = None,
                   cwd: Path | None = None) -> float:
    """Roda um comando com log em arquivo; erro se falhar. Retorna a duracao em s."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **SUBPROCESS_ENV, **(env_extra or {})}
    t0 = time.time()
    with open(log_path, "w") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    dt = time.time() - t0
    if proc.returncode != 0:
        tail = "".join(log_path.read_text(errors="replace").splitlines(keepends=True)[-25:])
        raise RuntimeError(f"falhou (codigo {proc.returncode}): {' '.join(cmd)}\n"
                           f"log: {log_path}\n--- fim do log ---\n{tail}")
    return dt


def eval_env_vars(eval_impl: str) -> dict:
    """Variaveis de ambiente do subprocesso de avaliacao."""
    if eval_impl == "jax":
        return {"XLA_FLAGS": "--xla_gpu_deterministic_ops=true"}
    return {}


def _output_dir(algo: str, args) -> Path:
    if args.out:
        out = Path(args.out)
    else:
        out = PIPELINE_DIR / algo / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _write_protocol(out: Path, algo: str, configs: dict, args):
    write_json(out / "protocol.json", {
        "algo": algo, "env": ENV_NAME, "train_impl": args.impl, "eval_impl": args.eval_impl,
        "eval_deterministic": args.eval_impl == "jax",
        "tune_seeds": list(args.tune_seeds), "test_seeds": list(args.test_seeds),
        "val_key": args.val_key, "test_key": args.test_key,
        "num_eval_episodes": args.episodes, "budget": args.budget,
        "configs": configs, "command": sys.argv,
    })


def _train_and_eval(out: Path, args, train_cmd: Callable, eval_cmd: Callable,
                    cfg_name: str, seed: int, phase: str, key: int, split: str) -> dict:
    """Treina (se ainda nao treinou) e avalia um run em `split` com a chave `key`.

    Runs ja concluidos sao pulados: o pipeline pode ser interrompido e retomado
    com o mesmo --out.
    """
    run_dir = out / phase / cfg_name / f"seed{seed}"
    res_path = run_dir / f"{split}.json"
    if res_path.exists():
        log(f"  [pulado] {phase}/{cfg_name}/seed{seed} ({split} ja avaliado)")
        return read_json(res_path)

    done_path = run_dir / "train_done.json"
    if not done_path.exists():
        log(f"  treinando {cfg_name} seed={seed} ...")
        cmd, env_extra, cwd = train_cmd(args, cfg_name, seed, run_dir)
        dt = run_subprocess(cmd, run_dir / "train.log", env_extra, cwd)
        write_json(done_path, {"train_seconds": dt})
        log(f"    treino: {dt / 60:.1f} min")

    log(f"  avaliando no conjunto de {split} (chave {key}) ...")
    cmd, env_extra, cwd = eval_cmd(args, run_dir, key, res_path)
    run_subprocess(cmd, run_dir / f"{split}.log", env_extra, cwd)
    res = read_json(res_path)
    res["train_seconds"] = read_json(done_path)["train_seconds"]
    write_json(res_path, res)
    log(f"    {split}: retorno={res['return_mean']:.3f} queda={res['fell_mean']:.1%} "
        f"erro_vel={res['lin_vel_err_mean']:.3f}")
    return res


def _tune_phase(out: Path, configs: dict, args, train_cmd: Callable, eval_cmd: Callable):
    """Fase 1: cada configuracao treina nas seeds de ajuste e e medida na VALIDACAO."""
    log("== Fase 1: ajuste (treino com seeds de ajuste, medida na validacao)")
    selection = {}
    for cfg_name in configs:
        vals = [_train_and_eval(out, args, train_cmd, eval_cmd, cfg_name, s,
                                "tune", args.val_key, "validation")
                for s in args.tune_seeds]
        selection[cfg_name] = {
            "val_return_per_seed": [v["return_mean"] for v in vals],
            "val_return_mean": mean_of(vals, "return_mean"),
            "val_fell_mean": mean_of(vals, "fell_mean"),
            "val_lin_vel_err_mean": mean_of(vals, "lin_vel_err_mean"),
        }

    val_returns = {c: s["val_return_mean"] for c, s in selection.items()}
    best = max(val_returns, key=val_returns.get)
    write_json(out / "selection.json",
               {"criterion": "val_return_mean", "best": best, "configs": selection})
    log(f"== Configuracao escolhida pela validacao: {best}")
    for c, r in val_returns.items():
        log(f"   {c:<22} val_return={r:.3f}  {'<- escolhida' if c == best else ''}")
    return best, selection


def _test_phase(out: Path, algo: str, best: str, selection: dict, args,
                train_cmd: Callable, eval_cmd: Callable) -> dict:
    """Fase 2: so a configuracao escolhida, seeds novas, episodios de TESTE."""
    log("== Fase 2: teste (configuracao escolhida, seeds de teste, medida no teste)")
    tests = [_train_and_eval(out, args, train_cmd, eval_cmd, best, s,
                             "test", args.test_key, "test")
             for s in args.test_seeds]
    rets = [t["return_mean"] for t in tests]
    lo, hi = bootstrap_ci(rets)
    summary = {
        "algo": algo, "best_config": best, "test_seeds": list(args.test_seeds),
        "test_return_per_seed": rets,
        "test_return_iqm": iqm(rets), "test_return_iqm_ci95": [lo, hi],
        "test_return_mean": mean_of(tests, "return_mean"),
        "test_fell_mean": mean_of(tests, "fell_mean"),
        "test_lin_vel_err_mean": mean_of(tests, "lin_vel_err_mean"),
        "test_yaw_rate_err_mean": mean_of(tests, "yaw_rate_err_mean"),
        "test_action_rate_mean": mean_of(tests, "action_rate_mean"),
        "train_minutes_mean": mean_of(tests, "train_seconds") / 60,
        "val_return_of_best": selection[best]["val_return_mean"],
    }
    write_json(out / "summary.json", summary)
    log(f"== Teste ({best}): IQM={summary['test_return_iqm']:.3f} "
        f"IC95=[{lo:.3f}, {hi:.3f}]  queda={summary['test_fell_mean']:.1%}")
    log(f"   (validacao da escolhida: {summary['val_return_of_best']:.3f}; "
        f"a diferenca para o teste mostra o otimismo da selecao)")
    return summary


def run_pipeline(*, algo: str, configs: dict, args, train_cmd: Callable, eval_cmd: Callable):
    """Pipeline completo: ajuste (treino + validacao) -> escolha -> teste."""
    check_splits(args.tune_seeds, args.test_seeds, args.val_key, args.test_key)
    out = _output_dir(algo, args)
    _write_protocol(out, algo, configs, args)
    log(f"{algo}: resultados em {out}")

    best, selection = _tune_phase(out, configs, args, train_cmd, eval_cmd)
    _test_phase(out, algo, best, selection, args, train_cmd, eval_cmd)
    return out


def add_common_args(p, default_budget: int, budget_help: str):
    p.add_argument("--out", help="diretorio de saida (reusar um existente retoma o pipeline)")
    p.add_argument("--impl", default="warp", choices=["warp", "jax"],
                   help="backend de fisica do TREINO")
    p.add_argument("--eval_impl", default="jax", choices=["warp", "jax"],
                   help="backend da AVALIACAO. 'jax' + XLA deterministico da o mesmo "
                        "resultado bit a bit em repeticoes; 'warp' varia ~1%% entre "
                        "repeticoes (somas atomicas no contato)")
    p.add_argument("--budget", type=int, default=default_budget, help=budget_help)
    p.add_argument("--num_envs", type=int, default=1024)
    p.add_argument("--episodes", type=int, default=NUM_EVAL_EPISODES,
                   help="episodios por avaliacao")
    p.add_argument("--tune_seeds", type=int, nargs="+", default=list(TUNE_SEEDS))
    p.add_argument("--test_seeds", type=int, nargs="+", default=list(TEST_SEEDS))
    p.add_argument("--val_key", type=int, default=VAL_KEY)
    p.add_argument("--test_key", type=int, default=TEST_KEY)
    p.add_argument("--configs", nargs="+", help="rodar so estas configuracoes")
    p.add_argument("--quick", action="store_true",
                   help="teste de fumaca: orcamento minimo, 1 seed de ajuste, 2 de teste")
