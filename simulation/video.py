"""Export a synchronized overview, wrist camera and current prediction."""

import av
import cv2
import mujoco
import numpy as np


class Views:
    def __init__(self, model, data, target, side):
        self.data, self.side = data, side
        self.wrist = mujoco.Renderer(model, 360, 640)
        self.overview = mujoco.Renderer(model, 480, 720)
        self.target = model.geom(target + "_visual").id
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0.29, 0.045, -0.28]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 1.25, 135, -25

    def wrist_images(self, segmentation):
        self.wrist.update_scene(self.data, camera=self.side + "_wrist")
        rgb = self.wrist.render()
        rgb = cv2.resize(
            cv2.resize(rgb, (392, 220), interpolation=cv2.INTER_AREA),
            (392, 224),
            interpolation=cv2.INTER_CUBIC,
        )
        mask = None
        if segmentation:
            self.wrist.enable_segmentation_rendering()
            try:
                ids = self.wrist.render()
            finally:
                self.wrist.disable_segmentation_rendering()
            visible = (ids[:, :, 0] == self.target) & (ids[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM)
            mask = cv2.resize(
                visible.astype(np.uint8), (392, 224), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        return rgb, mask

    def draw(self, palm, path, wrist, mask, title, detail):
        self.overview.update_scene(self.data, camera=self.camera)
        scene = self.overview.scene
        markers = [(palm, [0.20, 0.88, 0.91, 1], 0.009)]
        if path is not None:
            markers += [
                (xyz, [1, 0.78, 0.21, 1] if i == 0 else [1, 0.40, 0.13, 1], 0.010 if i == 0 else 0.004)
                for i, xyz in enumerate(path)
            ]
        for pos, color, size in markers:
            if scene.ngeom >= scene.maxgeom:
                break
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([size] * 3),
                np.asarray(pos),
                np.eye(3).ravel(),
                np.array(color, np.float32),
            )
            scene.ngeom += 1
        canvas = np.full((512, 1024, 3), [21, 28, 34], dtype=np.uint8)
        canvas[32:, :720] = self.overview.render()
        inset = wrist.copy()
        if mask is not None:
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(inset, contours, -1, (77, 255, 191), 2)
        canvas[66:242, 720:] = cv2.resize(inset, (304, 176))

        def label(text, pos, scale=0.52, color=(219, 229, 232)):
            cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

        label("KATA  /  MuJoCo", (15, 23), 0.65)
        label(title, (230, 23), 0.56)
        label(self.side.upper() + " WRIST", (734, 56))
        for i, line in enumerate(detail):
            label(line, (734, 278 + 27 * i), 0.45)
        label("Measured palm", (735, 463), 0.46, (81, 225, 231))
        label("Prediction / first command", (735, 488), 0.46, (255, 174, 60))
        return canvas

    def close(self):
        self.wrist.close()
        self.overview.close()


class Movie:
    def __init__(self, path, fps):
        self.file = av.open(str(path), "w", options={"movflags": "+faststart"})
        self.stream = self.file.add_stream("libx264", rate=fps)
        self.stream.width, self.stream.height, self.stream.pix_fmt = 1024, 512, "yuv420p"
        self.stream.options = {"crf": "20", "preset": "veryfast"}

    def frame(self, image):
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
        for packet in self.stream.encode(frame):
            self.file.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.file.mux(packet)
        self.file.close()
