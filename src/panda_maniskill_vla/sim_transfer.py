import numpy as np
import math


# End-effector motion per step for an action of 1.0 (measured, not the nominal limits).
LIBERO_POS, LIBERO_ROT = 0.0105, 0.115  # m, rad
# ManiSkill rotates the opposite way: a +x rotation action turns the gripper about world -x.
MANISKILL_POS, MANISKILL_ROT = 0.039, -0.038  # m, rad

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

    if q[0] < 0: q = -q

    sin_half = math.sqrt(max(0.0, 1.0 - q[0] ** 2))

    if sin_half < 1e-8:return np.zeros(3, np.float32)
    
    return (q[1:] / sin_half * 2.0 * math.acos(min(1.0, q[0]))).astype(np.float32)


def maniskill_to_libero_state(tcp_pose, qpos, state_offset):
    """-> LIBERO's 8-D state: gripper xyz, gripper axis-angle, two finger joints."""

    offset, yaw_deg = state_offset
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