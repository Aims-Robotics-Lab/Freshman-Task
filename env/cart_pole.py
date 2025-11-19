from __future__ import annotations
import math
from typing import Optional, Tuple, Dict, Any, Union
import numpy as np
from util import CartPoleVisualizer


class CartPoleEnv:

    def __init__(
        self,
        sutton_barto_reward: bool = False,
        max_episode_steps: int = 500,
        render: bool = False,              # True면 내부적으로 CartPoleVisualizer 생성
        tau: float = 0.02,
    ):
        # 보상 스타일
        self._sutton_barto_reward = sutton_barto_reward

        # 물리 파라미터 (Gym과 동일)
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5                 # half-length (힌지→COM)
        self.polemass_length = self.masspole * self.length
        self.tau = float(tau)             
        self.kinematics_integrator = "euler"

        # 종료 임계값 (Gym과 동일)
        self.theta_threshold_radians = 12 * 2 * math.pi / 360
        self.x_threshold = 120

        # 에피소드 관리
        self.max_episode_steps = int(max_episode_steps)
        self._rng: np.random.Generator = np.random.default_rng()
        self.state: Optional[np.ndarray] = None
        self._steps = 0
        self._steps_beyond_terminated = None

        # 시각화 (matplotlib)
        self._render_enabled = bool(render)
        self._viz: Optional[CartPoleVisualizer] = CartPoleVisualizer() if self._render_enabled else None
        self._timestep_for_viz = 0

    # ---------------- API ----------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        low, high = _maybe_parse_reset_bounds(options, -0.2, 0.2)
        self.state = self._rng.uniform(low=low, high=high, size=(4,))
        self._steps = 0
        self._steps_beyond_terminated = None
        self._timestep_for_viz = 0
        return self.state.astype(np.float32), {}

    def step(
        self,
        action: Union[int, float]
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.state is not None, "Call reset() before step()."
        x, x_dot, theta, theta_dot = self.state

        force = float(action)

        costheta = np.cos(theta)
        sintheta = np.sin(theta)

        # 동역학 (Gym과 동일)
        temp = (force + self.polemass_length * (theta_dot**2) * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0/3.0 - self.masspole * (costheta**2) / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass

        # 적분
        if self.kinematics_integrator == "euler":
            x        = x        + self.tau * x_dot
            x_dot    = x_dot    + self.tau * xacc
            theta    = theta    + self.tau * theta_dot
            theta_dot= theta_dot+ self.tau * thetaacc
        else:  # semi-implicit euler
            x_dot    = x_dot    + self.tau * xacc
            x        = x        + self.tau * x_dot
            theta_dot= theta_dot+ self.tau * thetaacc
            theta    = theta    + self.tau * theta_dot

        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float64)
        self._steps += 1
        self._timestep_for_viz += 1

        # 종료/시간초과
        terminated = bool(
            x < -self.x_threshold
            or x > self.x_threshold
            or theta < -self.theta_threshold_radians
            or theta > self.theta_threshold_radians
        )
        truncated = bool(self._steps >= self.max_episode_steps)

        # 보상
        if self._sutton_barto_reward:
            if not terminated:
                reward = 0.0
            elif self._steps_beyond_terminated is None:
                self._steps_beyond_terminated = 0
                reward = -1.0
            else:
                self._steps_beyond_terminated += 1
                reward = -1.0
        else:
            if not terminated:
                reward = 1.0
            elif self._steps_beyond_terminated is None:
                self._steps_beyond_terminated = 0
                reward = 1.0
            else:
                self._steps_beyond_terminated += 1
                reward = 0.0

        return self.state.astype(np.float32), float(reward), terminated, truncated, {}

    def render(self):
        full_pole_len = 2.0 * self.length
        self._viz.render(tuple(self.state), full_pole_len, self._timestep_for_viz)

    def close(self):
        if self._viz is not None:
            self._viz.close()
        self._viz = None


# ------- helper -------
def _maybe_parse_reset_bounds(options: Optional[Dict[str, Any]], default_low: float, default_high: float):
    if not options:
        return default_low, default_high
    low = options.get("low", default_low)
    high = options.get("high", default_high)
    return low, high


# ------- quick self-test -------
if __name__ == "__main__":
    env = CartPoleEnv(render=True)
    obs, info = env.reset(seed=0)
    ret = 0.0
    while True:
        a = np.random.randint(0, 2)   # random {0,1}
        obs, r, term, trunc, _ = env.step(a)
        env.render()
        ret += r
        if term or trunc:
            break
    print("return:", ret)
    env.close()
