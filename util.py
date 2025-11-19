# util.py
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio

def fig_to_rgb_array(fig) -> np.ndarray:
    """Matplotlib Figure → RGB ndarray(HxWx3, uint8). Backend-agnostic."""
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()

    try:
        buf = fig.canvas.tostring_rgb()
        return np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
    except AttributeError:
        pass
    
    
    try:
        renderer = fig.canvas.get_renderer()
        buf = renderer.buffer_rgba()  # RGBA bytes
        rgba = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
        rgb = rgba[..., :3].copy()
        return rgb
    except Exception:
        
        buf = fig.canvas.tostring_argb()
        argb = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
        
        rgb = argb[..., 1:4].copy()
        return rgb

class GIFRecorder:
    def __init__(self, path: str, fps: int = 50):
        self.path = path
        self._writer = imageio.get_writer(path, mode='I', duration=1.0/float(fps))
        self._closed = False

    def add_figure(self, fig) -> None:
        frame = fig_to_rgb_array(fig)
        self._writer.append_data(frame)

    def add_frame(self, frame: np.ndarray) -> None:
        self._writer.append_data(frame)

    def close(self) -> None:
        if not self._closed:
            self._writer.close()
            self._closed = True

class GIFRecorder:
    """
    Matplotlib figure 프레임을 받아 GIF로 저장.
    예)
        rec = GIFRecorder("cartpole.gif", fps=50)
        rec.add_figure(fig)
        ...
        rec.close()
    """
    def __init__(self, path: str, fps: int = 50):
        self.path = path
        # duration=1/fps: 프레임 간 간격(sec); mode='I'는 다중 프레임
        self._writer = imageio.get_writer(path, mode='I', duration=1.0/float(fps))
        self._closed = False

    def add_figure(self, fig) -> None:
        frame = fig_to_rgb_array(fig)
        self._writer.append_data(frame)

    def add_frame(self, frame: np.ndarray) -> None:
        
        self._writer.append_data(frame)

    def close(self) -> None:
        if not self._closed:
            self._writer.close()
            self._closed = True

class CartPoleVisualizer:
    def __init__(self, world_width=4.8):
        
        self.fig, self.ax = plt.subplots()
        self.world_width = world_width
        self.ax.set_xlim(-self.world_width / 2, self.world_width / 2)
        self.ax.set_ylim(-1.0, 2.0)  # 고정 높이
        self.ax.set_aspect('equal')
        self.ax.grid(True)
        plt.ion()   # 인터랙티브 모드
        plt.show(block=False)

        # 업데이트될 그래픽 요소
        (self.cart_line,) = self.ax.plot([], [], 'ks-', lw=2, markersize=15)  # 카트(선+마커)
        (self.pole_line,) = self.ax.plot([], [], 'r-', lw=4)                  # 폴
        (self.track_line,) = self.ax.plot(
            [-self.world_width/2, self.world_width/2], [0.0, 0.0], 'k-'
        )  # 트랙
        self.info_text = self.ax.text(
            0.95, 0.95, '', transform=self.ax.transAxes,
            ha='right', va='top', fontsize=10
        )

    def render(self, state, pole_length, timestep):
        """
        state: (x, x_dot, theta, theta_dot)
        pole_length: 폴의 전체 길이 (full length)
        timestep: 현재 스텝
        """
        x, x_dot, theta, theta_dot = state

        # 정보 텍스트 (x_dot 오타 수정)
        info_str = (
            f"Timestep: {timestep}\n"
            f"x: {x:.3f}\n"
            f"x_dot: {x_dot:.3f}\n"
            f"theta: {np.rad2deg(theta):.3f}°\n"
            f"theta_dot: {np.rad2deg(theta_dot):.3f}°/s"
        )
        self.info_text.set_text(info_str)

        # 카메라(뷰포트)가 카트를 따라가도록
        self.ax.set_xlim(x - self.world_width / 2, x + self.world_width / 2)
        self.track_line.set_data([x - self.world_width / 2, x + self.world_width / 2], [0.0, 0.0])

        cart_y = 0.0
        cart_width = 0.5
        # 카트는 선분으로 간단히 표현
        cart_x_left = x - cart_width / 2
        cart_x_right = x + cart_width / 2
        self.cart_line.set_data([cart_x_left, cart_x_right], [cart_y, cart_y])

        # 폴(θ=0이 직립, 위쪽)
        L = pole_length
        pole_x_end = x + L * np.sin(theta)
        pole_y_end = cart_y + L * np.cos(theta)
        self.pole_line.set_data([x, pole_x_end], [cart_y, pole_y_end])

        # 리드로잉
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def close(self):
        plt.ioff()
        try:
            plt.close(self.fig)
        except Exception:
            pass

    