# Panda ManiSkill VLA

A Panda robot in ManiSkill, driven by your keyboard or by a VLA (SmolVLA) over a websocket.

<img src=docs/sim_env.png width="450">

## The Architecture

They talk over a websocket:

```
sim_client.py                                   vla_server.py
  cameras + robot state + prompt  ──────────▶   SmolVLA
  execute 10 actions, repeat      ◀──────────   chunk of actions
```

The sim never sends the task's hidden goal position, only what a real robot would see.

## Random control

```bash
pms-sim --sim-mode normal  
```
<img src=docs/teleop_pick.png width="450">

## Run SmolVLA on ManiSkill ENV

```bash
# one-time: separate env for the VLA
conda create -n smolvla python=3.12 -y
conda run -n smolvla pip install "lerobot[smolvla]" websockets
conda run -n smolvla pip install --no-deps -e .

# terminal 1
pms-vla-server

# terminal 2
pms-sim --sim-mode vla
```

To change the task, pass flags to the sim: `--env-id PushCube-v1 --task "push the cube"`.

Useful flags: `--actions-per-chunk` (how many actions to run before asking again),
`--max-steps`, `--seed`, `--checkpoint` on the server for your own fine-tuned model.

## Fine-tune SmolVLA on PickCube

[`train.py`](train.py) fine-tunes [`lerobot/smolvla_base`](https://huggingface.co/lerobot/smolvla_base)
on the ManiSkill PickCube dataset [`KelinLiIC/maniskill-pickcube`](https://huggingface.co/datasets/KelinLiIC/maniskill-pickcube)
(300 episodes, split 80/20 by episode into train/val).

```bash
conda run -n smolvla python train.py --epochs 5 --batch-size 8
```

After every epoch it saves `last/`, and `best/` when the val loss improves, under the output dir.
Run the fine-tuned model with:

```bash
pms-vla-server --checkpoint outputs/train/smolvla_pickcube/best
```

Main parameters:

| Flag | Default | What it does |
|---|---|---|
| `--epochs` | 1 | passes over the train episodes |
| `--batch-size` | 8 | samples per step (lower it if you run out of GPU memory) |
| `--num-workers` | 4 | dataloader worker processes |
| `--output-dir` | `outputs/train/smolvla_pickcube` | where checkpoints are saved |

The optimizer, learning rate and gradient clipping come from SmolVLA's own config preset; the seed (42) is fixed in the script.

## Results: SmolVLA on LIBERO tasks

Evaluated `HuggingFaceVLA/smolvla_libero` directly in LIBERO Spatial with
`lerobot-eval` on CUDA. The run covered 10 tasks with 2 episodes per task and a
batch size of 1.

| Metric | Result |
|---|---:|
| Overall success rate | **70.0% (14/20 episodes)** |
| 95% Wilson confidence interval | 48.1%–85.5% |
| Mean total reward per episode | 0.70 |
| Mean peak reward per episode | 0.70 |
| Total evaluation time | 15 min 30.6 s |
| Evaluation time per episode | 47.53 s |

| Task ID | Episode 0 | Episode 1 | Success rate |
|---:|---|---|---:|
| 0 | Pass | Fail | 50% |
| 1 | Pass | Pass | 100% |
| 2 | Pass | Pass | 100% |
| 3 | Pass | Fail | 50% |
| 4 | Pass | Fail | 50% |
| 5 | Pass | Fail | 50% |
| 6 | Pass | Fail | 50% |
| 7 | Pass | Pass | 100% |
| 8 | Pass | Pass | 100% |
| 9 | Pass | Fail | 50% |

The raw metrics are in `results/libero_eval/eval_info.json`. All 20 episode
recordings are under `results/libero_eval/videos/`.

## Results: zero-shot `smolvla_libero` on PickCube-v1

Recorded with an earlier version of this code (ZeroMQ, with extra metrics); kept as a record.

3 unseen seeds (0,  42, 123) with 10 episodes per seed, 200-step limit. "Plain" = `pick up the red cube`

| Run | Success (95% CI) | Grasp | Progress | Inference p50 / p95 | Steps/s |
|---|---|---|---|---|---|
| Zero actions | 0% (0–16%) | 0% | 0.06 | – | 20.0 |
| Random actions | 0% (0–16%) | 0% | 0.11 | – | 20.0 |
| SmolVLA, plain prompt, k=10 | 0% (0–16%) | 0% | 0.08 | 428 / 480 ms | 10.9 |

Findings:

- **Zero-shot cross-simulator transfer fails.** SmolVLA trained on LIBERO does not grasp the
  cube in ManiSkill (0/20 for every setting), even with the same robot and action type. Scene,
  objects, camera placement and frame conventions all differ from its training data.

Videos of the first two LIBERO-prompt episodes: `results/videos/`.
