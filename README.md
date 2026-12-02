# PPO x FastTD3 no Unitree Go1: treinamento

Como montar o ambiente e rodar os pipelines de treino dos dois algoritmos no MuJoCo Playground, nos terrenos plano e acidentado.

## Conteúdo da pasta

```
scripts/
  setup_envs.sh        monta tudo do zero (repositórios externos e venvs)
  check_env.py         verifica GPU, JAX, PyTorch e o ambiente do Go1
  pipeline_common.py   seeds, divisão validação/teste, avaliador, orquestração
  pipeline_ppo.py      pipeline do PPO (Brax/JAX)
  pipeline_fasttd3.py  pipeline do FastTD3 (PyTorch)
envs/
  ppo.lock.txt         versões exatas do venv do PPO
  fasttd3.lock.txt     versões exatas do venv do FastTD3
  patches/             patches aplicados nos repositórios externos
```

As pastas `external/`, `.venvs/` e `results/` são criadas pelos scripts.

## 1. Pré-requisitos

- Linux x86_64.
- GPU NVIDIA com driver que suporte **CUDA 12.8 ou superior**. Foi testado numa RTX 5060 Ti de 8 GB. Placas Blackwell (série 50) exigem exatamente as versões dos lockfiles, ou mais novas.
- Python **3.12**, como `python3`.
- `git`.
- Cerca de **20 GB** livres em disco.
- Não precisa de `sudo`, nem do pacote `python3-venv`.

Para conferir o driver:

```bash
nvidia-smi
```

## 2. Montar o ambiente

Rode a partir da raiz desta pasta:

```bash
scripts/setup_envs.sh
```

O script faz quatro coisas:

1. Clona o [mujoco_playground](https://github.com/google-deepmind/mujoco_playground) e o [FastTD3](https://github.com/younggyoseo/FastTD3) em `external/`, em commits fixos, e aplica os patches de `envs/patches/`.
2. Cria dois venvs com as versões dos lockfiles:
   - `.venvs/ppo`: JAX e Brax;
   - `.venvs/fasttd3`: PyTorch e JAX.
3. Instala o Playground nos dois venvs. Assim, os dois algoritmos usam o mesmo código de ambiente.
4. Roda uma verificação rápida.

Para conferir manualmente:

```bash
.venvs/ppo/bin/python     scripts/check_env.py
.venvs/fasttd3/bin/python scripts/check_env.py --torch
```

As duas verificações devem terminar com `OK`.

## 3. Rodar o treinamento

> Rode **um pipeline por vez**: os dois juntos não cabem numa GPU de 8 GB.

### 3.1 Teste rápido (recomendado antes)

Usa orçamento mínimo, só para confirmar que o fluxo funciona:

```bash
.venvs/ppo/bin/python     scripts/pipeline_ppo.py     --quick
.venvs/fasttd3/bin/python scripts/pipeline_fasttd3.py --quick
```

### 3.2 Pipelines completos

Terreno plano:

```bash
.venvs/ppo/bin/python     scripts/pipeline_ppo.py      
.venvs/fasttd3/bin/python scripts/pipeline_fasttd3.py   
```

Terreno acidentado (use a variável `PIPELINE_ENV`):

```bash
PIPELINE_ENV=Go1JoystickRoughTerrain .venvs/ppo/bin/python     scripts/pipeline_ppo.py      
PIPELINE_ENV=Go1JoystickRoughTerrain .venvs/fasttd3/bin/python scripts/pipeline_fasttd3.py 
```


Cada pipeline segue estas etapas:

1. Treina 3 configurações de hiperparâmetros com as seeds 100 e 101.
2. Escolhe a melhor pelos episódios de validação.
3. Treina a escolhida do zero com as seeds 1 a 5.
4. Avalia nos 1024 episódios de teste.


## 4. Problemas comuns

- **Falta de memória na GPU:** feche outros programas que usam a GPU, ou reduza `--num_envs`.
- **Pipeline interrompido:** rode de novo com `--out` apontando para a pasta dele. As runs já concluídas são puladas.
- **Erro ao aplicar patch no setup:** apague `external/` e rode `scripts/setup_envs.sh` de novo.
