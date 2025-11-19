# driver_pid.py
import numpy as np
from env.cart_pole import CartPoleEnv
from controller.continuousPidPole_controller import PolePIDController

from util import GIFRecorder

def wrap_pi(a: float) -> float:
    return (a + np.pi) % (2*np.pi) - np.pi

def unpack_reset(ret):
    # Supports: obs  OR  (obs, info)
    if isinstance(ret, tuple) and len(ret) == 2:
        return ret[0], ret[1]
    return ret, {}

def unpack_step(ret):

    if isinstance(ret, tuple) and len(ret) == 5:
        obs, reward, terminated, truncated, info = ret
        return obs, reward, bool(terminated or truncated), info
    if isinstance(ret, tuple) and len(ret) == 4:
        obs, reward, done, info = ret
        return obs, reward, bool(done), info
    raise ValueError(f"Unexpected step() return format: {ret}")

def main():

    env = CartPoleEnv(
        max_episode_steps=5000,
        tau=0.02,
        render=True,
    )
 
    pid = PolePIDController()

    print("Running Cart-Pole with PID controller...")
    ret = env.reset()
    obs, _ = unpack_reset(ret)
    #pid.reset()
    total_reward = 0.0
    dt = getattr(env, "tau", 0.02)
    fps = max(1, int(round(1.0 / dt)))
    recorder = GIFRecorder("cartpole_pid.gif", fps=fps)

    for t in range(500):
        x, x_dot, theta, theta_dot = obs

        force = pid.compute(theta=obs[2], dt=dt)

        step_out = env.step(force)
        obs, reward, done, _ = unpack_step(step_out)
        total_reward += float(reward)

        # 렌더 + 프레임 저장
        env.render()
        if getattr(env, "_viz", None) is not None:
            recorder.add_figure(env._viz.fig)

        
        if done:
            print(f"Finished at step {t+1} | return={total_reward:.1f}")
            break
    else:
        print(f"Reached step limit | return={total_reward:.1f}")

    recorder.close()
    env.close()

if __name__ == "__main__":
    main()
