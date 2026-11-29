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

# End-effector motion per step for an action of 1.0 (measured, not the nominal limits).
LIBERO_POS, LIBERO_ROT = 0.0105, 0.115  # m, rad
# ManiSkill rotates the opposite way: a +x rotation action turns the gripper about world -x.
MANISKILL_POS, MANISKILL_ROT = 0.039, -0.038  # m, rad

# ManiSkill TCP pose -> LIBERO world frame: (position offset, yaw in degrees), per scene.
# Must match the sim's --scene.
STATE_OFFSET = {
    "maniskill": ((-0.043, 0.038, 0.601), 90.0),  # fitted to the checkpoint's state mean
    "libero": ((-0.045, 0.0, 0.912), 0.0),  # LIBERO's robot base sits 0.912 m up
}


def quat_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_to_axis_angle(q):
    """Quaternion (w, x, y, z) -> axis-angle vector."""
    q = np.asarray(q, np.float64) / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    sin_half = math.sqrt(max(0.0, 1.0 - q[0] ** 2))
    if sin_half < 1e-8:
        return np.zeros(3, np.float32)
    return (q[1:] / sin_half * 2.0 * math.acos(min(1.0, q[0]))).astype(np.float32)


def maniskill_to_libero_state(tcp_pose, qpos, scene="maniskill"):
    """-> LIBERO's 8-D state: gripper xyz, gripper axis-angle, two finger joints."""
    offset, yaw_deg = STATE_OFFSET[scene]
    position = np.asarray(tcp_pose[:3]) + offset
    half = math.radians(yaw_deg) / 2
    yaw = [math.cos(half), 0.0, 0.0, math.sin(half)]
    rotation = quat_to_axis_angle(quat_multiply(tcp_pose[3:7], yaw))
    fingers = [qpos[7], -qpos[8]]  # LIBERO's second finger joint is negative when open
    return np.concatenate([position, rotation, fingers]).astype(np.float32)


def libero_to_maniskill_actions(actions):
    """LIBERO actions (T x 7) -> ManiSkill actions (T x 7), all in [-1, 1]."""
    actions = np.asarray(actions, np.float32)
    out = np.empty_like(actions)
    out[:, :3] = actions[:, :3] * (LIBERO_POS / MANISKILL_POS)
    out[:, 3:6] = actions[:, 3:6] * (LIBERO_ROT / MANISKILL_ROT)
    out[:, 6] = -np.sign(actions[:, 6])  # LIBERO: -1 open, ManiSkill: +1 open
    return np.clip(out, -1.0, 1.0)


# ---------------------------------------------------------------------------- model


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

        state = maniskill_to_libero_state(obs["tcp_pose"], obs["qpos"], self.scene)
        # state = np.concatenate([obs["tcp_pose"], obs["qpos"]]).astype(np.float32)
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


def pack(**arrays) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()

def unpack(message: bytes) -> dict:
    with np.load(io.BytesIO(message), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}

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
