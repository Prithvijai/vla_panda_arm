"""Panda sim in ManiSkill, driven by your keyboard or by a VLA server.

    pms-sim                                        # keyboard control
    pms-sim --vla ws://localhost:8765 --episodes 10 --task "pick up the red cube"

With --vla, the loop is:
    1. send the cameras + robot state + prompt to the server
    2. get back a chunk of actions
    3. execute the first --actions-per-chunk of them, then go to 1
"""

import argparse
import io
import threading
import time

import gymnasium as gym
import mani_skill.envs  # noqa: F401  (registers the ManiSkill tasks)
import numpy as np
from mani_skill.utils import sapien_utils

# --scene libero: camera placement, field of view and start pose copied from LIBERO,
# so a policy trained on LIBERO sees something closer to its training data.
LIBERO_CAMERA_EYE, LIBERO_CAMERA_TARGET = (0.7036, 0.0, 0.6984), (-0.176, 0.0, -0.012)
LIBERO_CAMERA_FOV, LIBERO_WRIST_FOV = 45.0, 75.0  # degrees
LIBERO_START_JOINTS = (0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.2267522, np.pi / 4)


# ------------------------------------------------------------------------------ env


def make_env(env_id="PickCube-v1", scene="maniskill", render=False):
    cameras = {"width": 256, "height": 256}
    if scene == "libero":
        cameras["base_camera"] = dict(
            pose=sapien_utils.look_at(LIBERO_CAMERA_EYE, LIBERO_CAMERA_TARGET),
            fov=np.deg2rad(LIBERO_CAMERA_FOV),
        )
        cameras["hand_camera"] = dict(fov=np.deg2rad(LIBERO_WRIST_FOV))
    env = gym.make(
        env_id,
        robot_uids="panda_wristcam",  # Panda with a wrist camera
        obs_mode="rgb",
        control_mode="pd_ee_delta_pose",  # action = [dx, dy, dz, drx, dry, drz, gripper]
        render_mode="human" if render else "rgb_array",
        reward_mode="normalized_dense",
        sensor_configs=cameras,
    )
    return env.unwrapped  # no time-limit wrapper: the loops below decide when to stop


def reset(env, seed, scene="maniskill"):
    raw, _ = env.reset(seed=seed)
    if scene == "libero":
        noise = np.random.default_rng(seed).normal(0.0, 0.02, 7)
        joints = np.r_[np.add(LIBERO_START_JOINTS, noise), 0.04, 0.04]  # + open gripper
        env.agent.reset(joints[None].astype(np.float32))
        env.agent.controller.reset()
        raw = env.get_obs(env.get_info())
    return raw


def numpy(x):
    """ManiSkill returns torch tensors with a batch axis of 1: drop both."""
    return x[0].cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)[0]


def get_obs(raw):
    """What the VLA is allowed to see. (The task's goal position stays hidden.)"""
    return {
        "base_camera": numpy(raw["sensor_data"]["base_camera"]["rgb"]),
        "hand_camera": numpy(raw["sensor_data"]["hand_camera"]["rgb"]),
        "tcp_pose": numpy(raw["extra"]["tcp_pose"]),  # gripper xyz + quaternion (wxyz)
        "qpos": numpy(raw["agent"]["qpos"]),  # 7 arm joints + 2 fingers
    }


def as_bool(x):
    return bool(x.item() if hasattr(x, "item") else x)


# ------------------------------------------------------------------------ VLA mode


def pack(**arrays) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def unpack(message: bytes) -> dict:
    with np.load(io.BytesIO(message), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def run_vla(env, args):
    from websockets.sync.client import connect

    successes = 0
    with connect(args.vla, max_size=None) as server:
        for episode in range(args.episodes):
            seed = args.seed + episode
            obs = get_obs(reset(env, seed, args.scene))
            frames = [np.hstack([obs["base_camera"], obs["hand_camera"]])]
            success, grasped, steps = False, False, 0

            while not success and steps < args.max_steps:
                server.send(pack(**obs, prompt=args.task, reset=steps == 0))
                actions = unpack(server.recv())["actions"]

                for action in actions[: args.actions_per_chunk]:
                    raw, _, _, _, info = env.step(action)
                    obs = get_obs(raw)
                    steps += 1
                    success = as_bool(info.get("success", False))
                    grasped |= as_bool(info.get("is_grasped", False))
                    frames.append(np.hstack([obs["base_camera"], obs["hand_camera"]]))
                    if args.render:
                        env.render()
                    if success or steps >= args.max_steps:
                        break

            successes += success
            result = "SUCCESS" if success else "fail"
            print(f"episode {episode + 1}/{args.episodes} (seed {seed}): {result} after "
                  f"{steps} steps, grasped cube: {grasped}")
            if episode < args.videos:
                import imageio.v2 as imageio

                imageio.mimsave(f"episode_{seed}.mp4", frames, fps=20)
                print(f"  saved episode_{seed}.mp4")

    print(f"success rate: {successes}/{args.episodes}")


# ------------------------------------------------------------------- keyboard mode

KEYS = {  # key -> gripper direction in the world frame
    "w": (1, 0, 0), "s": (-1, 0, 0),  # forward / back
    "a": (0, 1, 0), "d": (0, -1, 0),  # left / right
    "q": (0, 0, 1), "z": (0, 0, -1),  # up / down
}


def keyboard_action(pressed, gripper, speed=0.1):
    move = np.sum([KEYS[k] for k in pressed if k in KEYS] or [(0, 0, 0)], axis=0)
    if np.linalg.norm(move) > 0:
        move = move / np.linalg.norm(move) * speed
    return np.array([*move, 0, 0, 0, gripper], np.float32)


def run_keyboard(env, args):
    from pynput import keyboard

    pressed, state = set(), {"gripper": 1.0, "reset": False, "quit": False}
    lock = threading.Lock()

    def on_press(key):
        if key == keyboard.Key.esc:
            state["quit"] = True
            return
        char = (getattr(key, "char", None) or "").lower()
        with lock:
            if char in KEYS:
                pressed.add(char)
            elif char in ("e", "c"):
                state["gripper"] = 1.0 if char == "e" else -1.0
            elif char == "r":
                state["reset"] = True

    def on_release(key):
        with lock:
            pressed.discard((getattr(key, "char", None) or "").lower())

    seed = args.seed
    reset(env, seed, args.scene)
    print("W/S A/D Q/Z: move | E/C: open/close | R: reset | Esc: quit")
    with keyboard.Listener(on_press=on_press, on_release=on_release):
        while not state["quit"]:
            with lock:
                action = keyboard_action(pressed, state["gripper"])
            _, _, _, _, info = env.step(action)
            env.render()
            if as_bool(info.get("success", False)) or state["reset"]:
                print("success!" if as_bool(info.get("success", False)) else "reset")
                state["reset"] = False
                seed += 1
                reset(env, seed, args.scene)
            time.sleep(0.05)  # ~20 Hz


# ---------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vla", help="VLA server address, e.g. ws://localhost:8765. "
                                      "Leave out to drive with the keyboard.")
    parser.add_argument("--env-id", default="PickCube-v1")
    parser.add_argument("--task", default="pick up the red cube", help="prompt for the VLA")
    parser.add_argument("--scene", choices=("maniskill", "libero"), default="maniskill",
                        help="must match the server's --scene")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000, help="first episode's seed")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--actions-per-chunk", type=int, default=10)
    parser.add_argument("--videos", type=int, default=0, help="save the first N episodes")
    parser.add_argument("--render", action="store_true", help="open the 3D viewer (VLA mode)")
    args = parser.parse_args()

    env = make_env(args.env_id, args.scene, render=args.render or not args.vla)
    try:
        if args.vla:
            run_vla(env, args)
        else:
            run_keyboard(env, args)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
