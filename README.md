# Panda ManiSkill VLA

A Panda robot in ManiSkill, driven by a VLA (SmolVLA).

| Base (zero-shot `smolvla_libero`) | Fine-tuned (`smolvla_base` + `train.py`) |
|:---:|:---:|
| <img src=docs/base_zero_shot.gif width="400"> | <img src=docs/fine_tuned.gif width="400"> |
| never grasps the cube | grasps and lifts the cube |

## The Architecture

```
sim_client.py  --- cameras, state, prompt -->  vla_server.py (SmolVLA)
               <-- chunk of actions ---------  
```

The sim runs 10 actions from the chunk, then asks again (over a websocket).

## Install

```bash
# one-time: separate env for the VLA
conda create -n smolvla python=3.12 -y
conda run -n smolvla pip install "lerobot[smolvla]" websockets
conda run -n smolvla pip install --no-deps -e .

## Random control

```bash

pms-sim --sim-mode normal  
```
<img src=docs/teleop_pick.png width="450">

## Run SmolVLA on ManiSkill ENV

```bash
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
# --epochs (default 1), --batch-size (default 8),
# --num-workers (default 4), --output-dir (default outputs/train/smolvla_pickcube)
python train.py --epochs 10 --batch-size 32
```

After every epoch it saves `last/`, and `best/` when the val loss improves, under the output dir.
Run the fine-tuned model with:

```bash
pms-vla-server --checkpoint outputs/train/smolvla_pickcube/best
```

The optimizer, learning rate and gradient clipping come from SmolVLA's own config preset; the seed (42) is fixed in the script.

## Evaluation test

Every PickCube experiment uses the same test:

| Setting | Value |
|---|---|
| Task | `PickCube-v1`, `panda_wristcam`, 2 cameras, 3 seeds (0, 42, 123) × 10 episodes = 30; each episode gets its own scene (`seed + episode`) |
| Step limit | 200 steps (10 s at 20 Hz),  k = 10 (of the 50 the model predicts), then ask again |
| Success rate | the cube was held 5 cm above the table at any point; the episode ends there |

```bash
#terminal 1
pms-vla-server --checkpoint outputs/train/smolvla_pickcube/best     

#terminal 2
pms-sim --sim-mode vla --control-mode pd_joint_pos \
       --camera-size 480 \
        --prompt "Pick up the cube and move it to the goal position." 
```


## Results

| Experiment | Model | Episodes | Success |
|---|---|---|---:|
| LIBERO Spatial Benchmark | `smolvla_libero` | 20 | **70%** |
| PickCube, random actions | – | 20 | 0% |
| PickCube, zero-shot, k=10 | `smolvla_libero` | 20 | 0% |
| PickCube, fine-tuned 10 epochs | `smolvla_pickcube` (custom) | 30 | 100% | 

Fine-tuning: 240 train / 60 val episodes, batch size 8; val loss went from 0.128 (epoch 1) to 0.067 (epoch 10).

Findings:

- **Zero-shot transfer from LIBERO fails**: the robot never grasps the cube in ManiSkill.
- **Fine-tuning on ManiSkill demos works for pick and lift**: it grasped and lifted the cube in all 30 episodes.

LIBERO raw metrics: `results/libero_eval/eval_info.json`, videos under `results/libero_eval/videos/`.
PickCube videos: `results/videos/`.
