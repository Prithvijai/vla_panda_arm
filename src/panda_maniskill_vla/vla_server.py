"""VLA server: gets an observation over a websocket, answers with a chunk of actions.

pms-vla-server  # SmolVLA (LIBERO) on ws://localhost:8765
"""
import io
import math
import argparse
import numpy as np
from websockets.sync.server import serve # Every message is a .npz file sent as bytes.

import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from .websocket import pack, unpack  # from websockets.py
from .sim_transfer import libero_to_maniskill_actions, maniskill_to_libero_state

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
        # e.g. observation.images.image (base camera), observation.images.image2 (wrist)
        self.image_keys = []
        for k in self.policy.config.input_features:
            if "images" in k:
                self.image_keys.append(k)

    def reset(self):
        self.policy.reset()

    def __call__(self, obs):

        state = maniskill_to_libero_state(obs["tcp_pose"], obs["qpos"], STATE_OFFSET[self.scene])
        batch = {"observation.state": torch.from_numpy(state), "task": str(obs["prompt"])}

        cameras = [obs["base_camera"], obs["hand_camera"]]

        for key, image in zip(self.image_keys, cameras, strict=False):
            batch[key] = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0  # normalize image
        
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.preprocess(batch))

        chunk = self.postprocess(chunk)
        chunk = chunk.reshape(-1, chunk.shape[-1])[:, :7].float().cpu().numpy()

        # return chunk
        return libero_to_maniskill_actions(chunk)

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
        for message in websocket:
            obs = unpack(message)
            if obs["reset"]:
                vla.reset()
            websocket.send(pack(actions=vla(obs)))

    with serve(handle, "localhost", args.port, max_size=None) as server: # for real robot communication use gRPC
        print(f"VLA server ready on ws://localhost:{args.port}")
        server.serve_forever()


if __name__ == "__main__":
    main()
