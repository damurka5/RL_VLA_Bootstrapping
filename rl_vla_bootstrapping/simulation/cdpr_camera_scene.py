"""Compile and render the calibrated CDPR camera variant."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def configure_camera_scene(
    mujoco: Any, spec: Any, width: int, height: int
) -> dict[str, np.ndarray]:
    """Apply the MJCF lens profile and return output-to-render sampling grids.

    Both renderers first draw a wider pinhole image. The grid reverses OpenCV's
    Brown mapping at each output pixel and samples the wider image, so the
    policy receives the original distorted field of view without empty borders.
    """
    names = ("overview", "ee_camera")
    lenses = [spec.numeric(f"cdpr_lens_{name}") for name in names]
    if all(lens is None for lens in lenses):
        return {}
    if any(lens is None for lens in lenses):
        raise ValueError("The CDPR camera scene requires both lens profiles.")
    if min(width, height) < 4:
        raise ValueError("The CDPR lens remap needs at least four pixels per axis.")

    # The dark rails are decorative capsules over the white finger surfaces.
    for geom in spec.geoms:
        if geom.name.startswith(("finger_l_", "finger_r_")) and "_edge_" in geom.name:
            spec.delete(geom)

    spec.body("ee_platform").add_geom(
        name="gripper_white_cylinder",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.030, 0.027, 0.0],
        pos=[0.0, 0.0, 0.027],
        rgba=[0.97, 0.97, 0.97, 1.0],
        material="gripper_surface_material",
        group=1,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    spec.geom("floor").rgba = [0.10, 0.105, 0.105, 1.0]
    # Two checker cells per texture repeat. The finite desk plane's uniform
    # UVs have a scale of 0.5 per metre, giving 24 cells per metre here.
    spec.material("mjwarp_desk_mat_1").texrepeat = [24.0, 24.0]

    # The lab scene takes its desk colors and microtexture from the wrist frame.
    # Materials and the rear screen are visual only.
    if spec.texture("cdpr_lab_checker") is not None:
        rgb_role = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        desk = spec.material("mjwarp_desk_mat_1")
        desk.textures[rgb_role] = "cdpr_lab_checker"
        mat = spec.geom("mjwarp_desk_surface_visual")
        mat.material = desk.name
        mat.pos = [0.0, -0.11, 0.1502]
        mat.size = [0.55, 0.60, 0.001]
        plate = spec.material("robocasa_plate_material")
        plate.textures[rgb_role] = ""
        plate.rgba = [0.28, 0.35, 0.39, 1.0]
        plate.specular = 0.28
        plate.shininess = 0.32
        # Match the visible apple width to the existing collision diameter.
        spec.mesh("robocasa_apple_visual_mesh").scale = [0.08, 0.08, 0.07]
        # The lab wrist sees a shallow front edge below the fingers. The old
        # visual palm mesh projects its bracket over the apple from this mount.
        palm = spec.geom("palm")
        palm.meshname = ""
        palm.type = mujoco.mjtGeom.mjGEOM_BOX
        palm.pos = [0.0, -0.008, -0.033]
        palm.size = [0.055, 0.013, 0.012]
        spec.site("ee_camera_marker").rgba = [0.0, 0.0, 0.0, 0.0]
        # Represent the taller printed body above the palm without changing
        # its inertial or contact geometry.
        housing = spec.body("ee_platform")
        for suffix, radius, half_height, center_z in (
            ("body", 0.034, 0.037, 0.088),
            ("rim", 0.043, 0.004, 0.122),
            ("cap", 0.036, 0.014, 0.137),
        ):
            housing.add_geom(
                name=f"lab_gripper_{suffix}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[radius, half_height, 0.0], pos=[0.0, 0.0, center_z],
                material="gripper_surface_material", group=1,
                contype=0, conaffinity=0, mass=0.0,
            )

    grids = {}
    for name, lens in zip(names, lenses):
        values = list(lens.data)
        pose_override = spec.numeric(f"cdpr_lab_lens_{name}")
        if pose_override is not None:
            if len(pose_override.data) != 7:
                raise ValueError(f"Expected a position and quaternion for {name}.")
            values[:7] = pose_override.data
        fx, fy, cx, cy, k1, k2, p1, p2, k3 = values[7:]
        camera = spec.camera(name)
        camera.pos = values[:3]
        camera.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT
        camera.quat = values[3:7]

        # Sample in the original 640x480 coordinate system at pixel centers.
        u, v = np.meshgrid(
            (np.arange(width) + 0.5) * (640.0 / width) - 0.5,
            (np.arange(height) + 0.5) * (480.0 / height) - 0.5,
        )
        distorted_x, distorted_y = (u - cx) / fx, (v - cy) / fy
        x, y = distorted_x.copy(), distorted_y.copy()
        for _ in range(20):
            r2 = x * x + y * y
            radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            x, y = (distorted_x - dx) / radial, (distorted_y - dy) / radial

        # Leave one source pixel for interpolation at the extreme rays.
        focal = min(
            (width / 2 - 1) / np.abs(x).max(),
            (height / 2 - 1) / np.abs(y).max(),
        )
        camera.fovy = math.degrees(2.0 * math.atan(height / (2.0 * focal)))
        grids[name] = np.stack(
            (x * (2.0 * focal / width), y * (2.0 * focal / height)), axis=-1
        ).astype(np.float32)
    return grids


def distort_rgb(batch: Any, grid: Any) -> Any:
    """Sample normalized BCHW RGB using a rank-local grid."""
    from torch.nn.functional import grid_sample

    return grid_sample(
        batch, grid.expand(batch.shape[0], -1, -1, -1),
        mode="bilinear", padding_mode="border", align_corners=False,
    )
