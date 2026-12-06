"""Panda sim in ManiSkill, driven by your keyboard or by a VLA server.

    pms-sim                                        # keyboard control
    pms-sim --vla ws://localhost:8765 --episodes 10 --prompt "pick up the red cube"
"""

import argparse
import io
import threading
import time
from pathlib import Path

import gymnasium as gym
import mani_skill.envs  
import numpy as np
from mani_skill.utils import sapien_utils

from websockets.sync.client import connect
from .websocket import pack, unpack
import imageio.v2 as imageio

def numpy(x):
    """ManiSkill returns torch tensors with a batch axis of 1: drop both."""
    return x[0].cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)[0]

def get_obs_compact(raw):
    """What the VLA is allowed to see. (The task's goal position stays hidden.)"""
    return {
        "base_camera": numpy(raw["sensor_data"]["base_camera"]["rgb"]),
        "hand_camera": numpy(raw["sensor_data"]["hand_camera"]["rgb"]),
        "tcp_pose": numpy(raw["extra"]["tcp_pose"]),  # gripper xyz + quaternion (wxyz)
        "qpos": numpy(raw["agent"]["qpos"]),  # 7 arm joints + 2 fingers
    }

def request_vla(server, obs, prompt, reset):
    server.send(pack(**get_obs_compact(obs), prompt=prompt, reset=reset))
    return unpack(server.recv())["actions"]

def camera_frame(obs):
    cam1 = numpy(obs["sensor_data"]["base_camera"]["rgb"])
    cam2 = numpy(obs["sensor_data"]["hand_camera"]["rgb"])
    return np.hstack((cam1, cam2))

def run_sim_client(args, env, server, seed, episode):
    obs, _ = env.reset(seed=seed + episode)  
    grasped, lifted, steps = False, False, 0
    record = episode == args.videos
    frames = [camera_frame(obs) if record else None] 

    while steps < args.max_steps:
        
        actions = request_vla(server, obs, args.prompt, reset=steps == 0)
        for action in actions[: args.actions_per_chunk]:
            obs , _, _, _, info = env.step(action)
            steps += 1
            cube_z = env.cube.pose.p[0, 2].item()
            is_grasped = bool(obs["extra"]["is_grasped"].item())
            grasped = grasped or is_grasped  
            lifted = lifted or (is_grasped and cube_z > 0.07)  # held 5 cm above the table

            if record:
                frames.append(camera_frame(obs))

            if lifted or steps >= args.max_steps:
                break
        if lifted:
            break
        
    if record:
        video_path = args.vid_dir.expanduser() / f"episode_{seed}_{episode + 1}.mp4"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(video_path, frames, fps=env.unwrapped.control_freq)
        print(f"Saved {video_path.resolve()}")

    
    return grasped, lifted, steps

def run_sim(args, env, seed):
    obs, _ = env.reset(seed=seed)
    success, grasped, steps = False, False, 0

    if args.render:
        env.render()

    while not success and steps < args.max_steps:
        
        actions = np.random.uniform(-1.0, 1.0, size=(args.actions_per_chunk, 7)).astype(np.float32)

        for action in actions[: args.actions_per_chunk]:
            obs , _, _, _, info = env.step(action)
            steps += 1
            success = bool(info.get("success", False).item())
            grasped = bool(obs["extra"]["is_grasped"].item())

            if success or steps >= args.max_steps:
                break

            if args.render:
                env.render()
    
    return success, grasped, steps

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="PickCube-v1")
    parser.add_argument("--prompt", default="pick up the red cube")
    parser.add_argument("--sim-mode", choices=["normal", "vla"], default="normal", help="Normal mode: use keyboard controls. VLA mode: use VLA policy.")
    parser.add_argument("--control-mode", choices=["pd_ee_delta_pose", "pd_joint_pos"], default="pd_ee_delta_pose", help="pd_joint_pos for the model from train.py (VLA mode)")
    parser.add_argument("--camera-size", type=int, default=256, help="480 for the model from train.py")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, nargs="+", default=[0, 42, 123], help="three seed tests for strong benchmarking")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--actions-per-chunk", type=int, default=10)
    parser.add_argument("--videos", type=int, default=5, help="save the first N episodes")
    parser.add_argument("--vid-dir", type=Path, default=Path("results/videos"))
    parser.add_argument("--render", action="store_true", help="open the 3D viewer (VLA mode)")
    args = parser.parse_args()

    env = gym.make(
        args.env_id,
        robot_uids="panda_wristcam",  # Panda with a wrist camera
        obs_mode="rgb",
        control_mode=args.control_mode,  # ee: [dx, dy, dz, drx, dry, drz, gripper], joint: [7 joints, gripper]
        render_mode="human" if args.render else "rgb_array",
        reward_mode="normalized_dense",
        sensor_configs={"width": args.camera_size, "height": args.camera_size},
    ).unwrapped      # no time-limit wrapper: the loops below decide when to stop

    try:
        if args.sim_mode == "vla":
            success = 0
            total = len(args.seed) * args.episodes
            with connect("ws://localhost:8765", max_size=None) as server:
                for seed in args.seed:
                    for episode in range(args.episodes):
                        grasped, lifted, steps = run_sim_client(args, env, server, seed, episode)
                        success += int(lifted)

                        print(f"episode {episode + 1}/{args.episodes} (seed {seed + args.episodes}): after "f"{steps} steps, grasped cube: {grasped}, lifted cube: {lifted}")        
                print(f"success rate:  {success}/{total} ({success / total:.0%})")
            
        else:
            print("Running in sim view(normal) mode...")
            run_sim(args, env, seed = 0)
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    main()
