"""Gate 3 Test 2: Exact GAE(lambda) math verification for terminated vs truncated episodes."""
from __future__ import annotations

import numpy as np

from oc2_rl.algo.buffer import compute_gae_numpy


def test_gae_terminated_zeros_bootstrap():
    # Single env, 3 steps, gamma=0.9, lam=1.0 (Monte Carlo), terminated at t=2
    rewards = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    values = np.array([[0.5], [0.5], [0.5]], dtype=np.float32)
    last_v = np.array([100.0], dtype=np.float32)  # MUST be ignored because t=2 is terminated!
    terminated = np.array([[False], [False], [True]], dtype=bool)
    truncated = np.array([[False], [False], [False]], dtype=bool)
    final_v = np.array([[0.0], [0.0], [999.0]], dtype=np.float32)

    adv, ret = compute_gae_numpy(rewards, values, last_v, terminated, truncated, final_v, gamma=0.9, gae_lambda=1.0)
    expected_ret = np.array([[1.0 + 0.9 * (2.0 + 0.9 * 3.0)], [2.0 + 0.9 * 3.0], [3.0]], dtype=np.float32)
    assert np.allclose(ret, expected_ret, atol=1e-5), f"Got {ret}, expected {expected_ret}"
    assert np.allclose(adv, expected_ret - values, atol=1e-5)


def test_gae_truncated_bootstraps_final_value_and_breaks_chain():
    # Env truncated at t=1 (with V(s_final)=10.0), then new episode starts at t=2 (reward=5.0, last_v=2.0)
    rewards = np.array([[1.0], [2.0], [5.0]], dtype=np.float32)
    values = np.array([[0.0], [0.0], [0.0]], dtype=np.float32)
    last_v = np.array([2.0], dtype=np.float32)
    terminated = np.array([[False], [False], [False]], dtype=bool)
    truncated = np.array([[False], [True], [False]], dtype=bool)
    final_v = np.array([[0.0], [10.0], [0.0]], dtype=np.float32)

    adv, ret = compute_gae_numpy(rewards, values, last_v, terminated, truncated, final_v, gamma=0.9, gae_lambda=1.0)
    # Episode 2 at t=2: 5.0 + 0.9 * 2.0 = 6.8
    # Episode 1 at t=1 (truncated): 2.0 + 0.9 * 10.0 = 11.0 (MUST NOT include Episode 2's 6.8!)
    # Episode 1 at t=0: 1.0 + 0.9 * 11.0 = 10.9
    expected_ret = np.array([[10.9], [11.0], [6.8]], dtype=np.float32)
    assert np.allclose(ret, expected_ret, atol=1e-5), f"Got {ret}, expected {expected_ret}"
