"""Gaussian rendering client for z-up XYZ and Euler poses."""

from __future__ import annotations

import base64
import io
from typing import Optional, Sequence

import numpy as np

from gaussian_scene.gs_client import CameraSpec, GSRenderClient, _to_image

class XYZEulerClient(GSRenderClient):
    """:class:`~gaussian_scene.gs_client.GSRenderClient` speaking the z-up euler route."""

    def __init__(self, url: str, timeout: float = 300.0,
                 camera: Optional[CameraSpec] = None):
        super().__init__(url=url, timeout=timeout, camera=camera)

    def render_one(self, scene_id: str, position: Sequence[float], yaw: float,
                   pitch: float = 0.0, want_depth: bool = False,
                   render_scale: Optional[float] = None):
        """``position`` is world ``(x, y, z)``; ``yaw``/``pitch`` radians.

        Same return contract as the base class: ``(rgb, depth)``.
        """
        payload = {
            "scene_id": scene_id,
            "x": float(position[0]), "y": float(position[1]), "z": float(position[2]),
            "roll": 0.0, "pitch": float(pitch), "yaw": float(yaw),
            "degree_flag": False,
            "cam_intrinsics": self.camera.intrinsics_txt(),
        }
        if render_scale is not None:
            payload["render_scale"] = float(render_scale)
        if want_depth:
            payload["return_depth_npz"] = True
        r = self._session.post(self.url + "/render_gs_xyz_euler", json=payload,
                               timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError("render failed %d: %s" % (r.status_code, r.text[:400]))
        if not want_depth:
            return _to_image(r.content), None
        data = r.json()
        depth = None
        if "depth_npz" in data:
            with np.load(io.BytesIO(base64.b64decode(data["depth_npz"]))) as z:
                depth = z["depth"]
        return _to_image(base64.b64decode(data["image"])), depth
