"""MP4 videos of a MujocoTaskEnv (off-screen; set MUJOCO_GL=egl without a display).

``capture(t)`` is called once per policy step with the simulated time; a frame is written whenever ``speed / fps``
seconds of simulated time have passed, so ``speed=1.5`` plays 1.5x faster than real time at a steady ``fps``.
"""

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


class Recorder:
    def __init__(self, env, path, camera: dict, title: str = "", speed: float = 1.0, fps: int = 30,
                 size: tuple[int, int] = (1280, 720), track: bool = False):
        """camera: lookat (3,), distance, azimuth, elevation (MuJoCo free camera). track: the camera's lookat follows
        the robot's base in x and y."""
        self.env, self.title, self.step_s, self.track = env, title, speed / fps, track
        self.renderer = mujoco.Renderer(env.model, height=size[1], width=size[0])
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = camera["lookat"]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = camera["distance"], camera["azimuth"], camera["elevation"]
        self.writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8)
        try:
            self.font = ImageFont.truetype(FONT, size[1] // 26)
        except OSError:
            self.font = ImageFont.load_default()
        self.next_t = None

    def capture(self, t: float) -> None:
        if self.next_t is not None and t < self.next_t - 1e-9:
            return
        self.next_t = (t if self.next_t is None else self.next_t) + self.step_s
        if self.track:
            self.cam.lookat[:2] = self.env.data.qpos[self.env.rq:self.env.rq + 2]
        self.renderer.update_scene(self.env.data, self.cam)
        frame = self.renderer.render()
        if self.title:
            img = Image.fromarray(frame)
            ImageDraw.Draw(img).text((24, 18), self.title, fill=(30, 30, 30), font=self.font)
            frame = np.asarray(img)
        self.writer.append_data(frame)

    def close(self) -> None:
        self.writer.close()
        self.renderer.close()
