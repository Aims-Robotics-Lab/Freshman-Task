import numpy as np

def wrap_pi(angle: float) -> float:
    return (angle + np.pi) % (2*np.pi) - np.pi

class PolePIDController:

    def __init__(self,
                 kp_pole: float = 2.0*10,
                 ki_pole: float = 1.0*10,
                 kd_pole: float = 1.0*10):
        
        self.kp_th = float(kp_pole)
        self.ki_th = float(ki_pole)
        self.kd_th = float(kd_pole)


        self._prev_alpha = 0.0
        self._int_alpha = 0.0
        self._init = False

    def reset(self):
        self._prev_alpha = 0.0
        self._int_alpha = 0.0
        self._init = False

    def compute(self,
                theta: float,
                dt: float) -> float:
        
        if dt is None or dt <= 0.0:
            return 0.0

        # angle error (alpha = 0 when upright)
        alpha = wrap_pi(theta)

        if not self._init:
            alpha_dot = 0.0
        else:
            alpha_dot = (alpha - self._prev_alpha) / dt

        # integral term with simple clamping (optional)
        self._int_alpha += alpha * dt

        # PID control law (note the minus sign for stabilizing feedback)
        u =  (self.kp_th * alpha + self.ki_th * self._int_alpha + self.kd_th * alpha_dot)

        # update state
        self._prev_alpha = alpha
        self._init = True


        return float(u)