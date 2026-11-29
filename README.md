# Panda ManiSkill VLA

A Panda robot in ManiSkill, driven by your keyboard or by a VLA (SmolVLA) over a websocket.

<img src=docs/sim_env.png width="450">

## Two files

| File | Runs in | What it does |
|---|---|---|
| [`sim_client.py`](src/panda_maniskill_vla/sim_client.py) | conda `sb3` (ManiSkill) | the sim; keyboard control, or asks the VLA server for actions |
| [`vla_server.py`](src/panda_maniskill_vla/vla_server.py) | conda `smolvla` (LeRobot) | loads SmolVLA, turns observations into actions |

They run in different conda envs because ManiSkill and LeRobot don't share one, and talk over a websocket:

```
sim_client.py                                   vla_server.py
  cameras + robot state + prompt  ──────────▶   SmolVLA
  execute 10 actions, repeat      ◀──────────   chunk of actions
```

The sim never sends the task's hidden goal position, only what a real robot would see.

## Keyboard control

```bash
pms-sim        # W/S A/D Q/Z move, E/C open/close gripper, R reset, Esc quit
```
<img src=docs/teleop_pick.png width="450">

## Run SmolVLA

```bash
# one-time: separate env for the VLA
conda create -n smolvla python=3.12 -y
conda run -n smolvla pip install "lerobot[smolvla]" websockets
conda run -n smolvla pip install --no-deps -e .

# terminal 1
conda run -n smolvla --live-stream pms-vla-server

# terminal 2
pms-sim --vla ws://localhost:8765 --episodes 10 --videos 2 --render
```

To change the task, pass flags to the sim: `--env-id PushCube-v1 --task "push the cube"`.

Useful flags: `--actions-per-chunk` (how many actions to run before asking again),
`--max-steps`, `--seed`, `--checkpoint` on the server for your own fine-tuned model.

## LIBERO scene (`--scene libero`)

`HuggingFaceVLA/smolvla_libero` was trained on LIBERO (same Panda robot, different sim).
`--scene libero` moves the sim's cameras and start pose to match LIBERO. Pass it to both:

```bash
pms-vla-server --scene libero
pms-sim --vla ws://localhost:8765 --scene libero --task "pick up the red block and place it on the plate"
```

`vla_server.py` also converts between the two sims:
- **state:** ManiSkill gripper pose → LIBERO's 8-D state (frame offset per scene).
- **actions:** LIBERO moves 0.0105 m / 0.115 rad per step for an action of 1.0, ManiSkill
  0.039 m / −0.038 rad. ManiSkill's rotation is **inverted**, and the gripper sign is flipped.

## Results: zero-shot `smolvla_libero` on PickCube-v1

Recorded with an earlier version of this code (ZeroMQ, with extra metrics); kept as a record.

20 unseen seeds (1000–1019) per row, 200-step limit, RTX 4070 Laptop (8 GB). "Plain" = `pick up the red cube`,
"LIBERO" = `pick up the red block and place it on the plate`; k = actions executed per predicted chunk.

| Run | Success (95% CI) | Grasp | Progress | Inference p50 / p95 | Steps/s |
|---|---|---|---|---|---|
| Zero actions | 0% (0–16%) | 0% | 0.06 | – | 20.0 |
| Random actions | 0% (0–16%) | 0% | 0.11 | – | 20.0 |
| SmolVLA, plain prompt, k=10 | 0% (0–16%) | 0% | 0.08 | 428 / 480 ms | 10.9 |

Findings:

- **Zero-shot cross-simulator transfer fails.** SmolVLA trained on LIBERO does not grasp the
  cube in ManiSkill (0/20 for every setting), even with the same robot and action type. Scene,
  objects, camera placement and frame conventions all differ from its training data.
- **The prompt changes behaviour, not the score.** With a LIBERO-style instruction the policy
  performs a recognisable pick primitive (descend → close gripper → lift) but closes ~13 cm
  above the cube, so the dense reward does not move.
- **Chunk length trades reactivity for control rate.** Inference is ~435 ms per chunk, so
  re-planning every 5 actions gives 7.4 steps/s, every 50 gives 17.0 steps/s.
  (An earlier run without GPU contention measured ~270 ms per chunk.)
- **Next step:** fine-tune on ~100 ManiSkill motion-planner demos (no teleoperation needed) and
  re-run with `pms-vla-server --checkpoint <your model>`.

Videos of the first two LIBERO-prompt episodes: `results/videos/`.
