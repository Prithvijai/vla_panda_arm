"""VLA server: gets an observation over a websocket, answers with a chunk of actions.

pms-vla-server  # SmolVLA (LIBERO) on ws://localhost:8765
pms-vla-server --checkpoint outputs/train/smolvla_pickcube/best  # model from train.py
"""
import io
import math
import argparse
from time import perf_counter
import numpy as np
from websockets.sync.server import serve # Every message is a .npz file sent as bytes.

import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from .websocket import pack, unpack  # from websockets.py
from .sim_transfer import libero_to_maniskill_actions, maniskill_to_libero_state

METRICS_INTERVAL_SECONDS = 5.0

# ManiSkill TCP pose -> LIBERO world frame: (position offset, yaw in degrees), per scene.
# Must match the sim's --scene.
STATE_OFFSET = {
    "maniskill": ((-0.043, 0.038, 0.601), 90.0),  # fitted to the checkpoint's state mean
    "libero": ((-0.045, 0.0, 0.912), 0.0),  # LIBERO's robot base sits 0.912 m up
}

class SmolVLA:
    def __init__(self,
                 checkpoint,
                 device="cuda",
                 scene="maniskill"):
        
        self.scene = scene
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()

        self.preprocess, self.postprocess = make_pre_post_processors(self.policy.config,
            pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        # 8 actions = train.py model (7 joints + gripper), 7 actions = LIBERO model
        self.joint_actions = self.policy.config.output_features["action"].shape[0] == 8

        # e.g. observation.images.image (base camera), observation.images.image2 (wrist)
        self.image_keys = []
        for k in self.policy.config.input_features:
            if "images" in k:
                self.image_keys.append(k)

    def reset(self):
        self.policy.reset()

    def __call__(self, obs):

        if self.joint_actions:
            state = obs["qpos"].astype(np.float32)
        else:
            state = maniskill_to_libero_state(obs["tcp_pose"], obs["qpos"], STATE_OFFSET[self.scene])

        batch = {"observation.state": torch.from_numpy(state), "task": str(obs["prompt"])}

        cameras = [obs["base_camera"], obs["hand_camera"]]

        for key, image in zip(self.image_keys, cameras, strict=False):
            batch[key] = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0  # normalize image
        
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.preprocess(batch))

        chunk = self.postprocess(chunk)
        chunk = chunk.reshape(-1, chunk.shape[-1]).float().cpu().numpy()

        if self.joint_actions:
            return chunk
        return libero_to_maniskill_actions(chunk[:, :7])

def _print_timing_summary(timings):
    inference_avg, response_avg = np.mean(timings, axis=0)
    (inference_p50, response_p50), (inference_p95, response_p95) = np.percentile(
        timings, [50, 95], axis=0
    )
    print(
        f"Chunks: {len(timings)} | "
        f"Inference (ms/chunk) avg {inference_avg:.1f}, p50 {inference_p50:.1f}, p95 {inference_p95:.1f} | "
        f"Server response (ms) avg {response_avg:.1f}, p50 {response_p50:.1f}, p95 {response_p95:.1f}",
        flush=True,
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="HuggingFaceVLA/smolvla_libero")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--scene", choices=STATE_OFFSET, default="maniskill", help="must match the sim's --scene")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    print(f"Loading {args.checkpoint}...")
    vla = SmolVLA(args.checkpoint, args.device, args.scene)

    def handle(websocket):
        timings = []
        window_start = None
        try:
            for message in websocket:
                response_start = perf_counter()
                if window_start is None:
                    window_start = response_start
                obs = unpack(message)
                if obs["reset"]:
                    vla.reset()

                inference_start = perf_counter()
                actions = vla(obs)
                inference_ms = (perf_counter() - inference_start) * 1000

                websocket.send(pack(actions=actions))
                response_end = perf_counter()
                response_ms = (response_end - response_start) * 1000
                timings.append((inference_ms, response_ms))

                if response_end - window_start >= METRICS_INTERVAL_SECONDS:
                    _print_timing_summary(timings)
                    timings.clear()
                    window_start = None
        finally:
            if timings:
                _print_timing_summary(timings)

    with serve(handle, "localhost", args.port, max_size=None) as server: # for real robot communication use gRPC
        print(f"VLA server ready on ws://localhost:{args.port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
