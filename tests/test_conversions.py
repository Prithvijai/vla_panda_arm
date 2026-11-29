import numpy as np
import pytest

from panda_maniskill_vla.sim_client import keyboard_action
from panda_maniskill_vla.vla_server import (
    libero_to_maniskill_actions,
    maniskill_to_libero_state,
    pack,
    unpack,
)

FINGERS_OPEN = [0.0] * 7 + [0.04, 0.04]


def test_libero_actions_are_rescaled_and_gripper_flipped():
    actions = libero_to_maniskill_actions([[1.0, -0.5, 0.2, 0.1, 0.0, -0.1, 1.0]])

    pos = 0.0105 / 0.039  # m per action: LIBERO / ManiSkill
    rot = 0.115 / -0.038  # ManiSkill rotates the other way
    expected = [pos, -0.5 * pos, 0.2 * pos, 0.1 * rot, 0.0, -0.1 * rot, -1.0]
    np.testing.assert_allclose(actions[0], expected, atol=1e-6)


def test_actions_are_clipped_to_the_action_space():
    actions = libero_to_maniskill_actions([[0, 0, 0, 0.9, 0, 0, -1]])
    assert actions[0, 3] == -1.0 and actions[0, 6] == 1.0  # LIBERO open -> ManiSkill open


def test_maniskill_start_pose_points_down_in_libero_frame():
    tcp_pose = [-0.004, -0.004, 0.164, 0.007, 0.711, 0.703, 0.003]

    state = maniskill_to_libero_state(tcp_pose, FINGERS_OPEN, scene="maniskill")

    np.testing.assert_allclose(state[:3], [-0.047, 0.034, 0.765], atol=1e-3)
    assert abs(state[3]) == pytest.approx(np.pi, abs=0.05)  # pi about x: gripper down
    np.testing.assert_allclose(state[6:], [0.04, -0.04])


def test_libero_scene_start_matches_a_real_libero_episode():
    tcp_pose = [-0.153, 0.012, 0.274, 0.002, 1.0, 0.01, -0.016]  # sim --scene libero, seed 1000

    state = maniskill_to_libero_state(tcp_pose, FINGERS_OPEN, scene="libero")

    # HuggingFaceVLA/libero episode 2 starts at [-0.198, -0.014, 1.177, 3.140, -0.001, -0.092]
    np.testing.assert_allclose(state[:3], [-0.198, -0.014, 1.177], atol=0.03)
    np.testing.assert_allclose(state[3:6], [3.140, -0.001, -0.092], atol=0.06)


def test_message_round_trip():
    image = np.random.default_rng(0).integers(0, 255, (4, 5, 3), dtype=np.uint8)

    message = unpack(pack(base_camera=image, prompt="pick up the red cube", reset=True))

    np.testing.assert_array_equal(message["base_camera"], image)
    assert str(message["prompt"]) == "pick up the red cube" and message["reset"]


def test_keyboard_moves_at_constant_speed():
    np.testing.assert_allclose(keyboard_action({"w"}, gripper=1.0), [0.1, 0, 0, 0, 0, 0, 1])
    assert np.linalg.norm(keyboard_action({"w", "a", "q"}, -1.0)[:3]) == pytest.approx(0.1)
    np.testing.assert_array_equal(keyboard_action({"w", "s"}, -1.0)[:3], 0.0)
