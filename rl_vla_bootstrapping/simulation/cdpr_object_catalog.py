from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable


# Which robot the object catalog is sized for. Read once, at import, because
# every consumer -- the collector's rest-height and fitted-opening tables, the
# composition-scene radii, the backend's per-world collider tables -- snapshots
# OBJECT_VARIANTS into module constants when it is first imported. An
# environment variable is the one switch that reaches all of them, torchrun
# workers and the SIL tools included, before any of them has taken that
# snapshot. The backend refuses a scene whose robot does not match it.
EMBODIMENT_ENV = "RLVLA_EMBODIMENT"
SUPPORTED_EMBODIMENTS: tuple[str, ...] = ("cdpr", "widowx200")


def active_embodiment() -> str:
    value = os.environ.get(EMBODIMENT_ENV, "cdpr").strip().lower() or "cdpr"
    if value not in SUPPORTED_EMBODIMENTS:
        raise ValueError(
            f"{EMBODIMENT_ENV}={value!r} is not one of {SUPPORTED_EMBODIMENTS}."
        )
    return value


ACTIVE_EMBODIMENT = active_embodiment()


PRIMITIVE_NAMES: tuple[str, ...] = (
    "sphere_0",
    "sphere_1",
    "sphere_2",
    "cylinder_0",
    "cylinder_1",
    "cylinder_2",
    "box_0",
    "box_1",
    "box_2",
    "box_3",
    "capsule_0",
)
VISUAL_MESH_SLOT = "visual"
COLLISION_GEOM_SLOT_NAMES: tuple[str, ...] = PRIMITIVE_NAMES
GEOM_SLOT_NAMES: tuple[str, ...] = (
    VISUAL_MESH_SLOT,
    *COLLISION_GEOM_SLOT_NAMES,
)

ACTIVE_CDPR_CATALOGS: tuple[str, ...] = (
    "robocasa_apple",
    "robocasa_banana",
    "robocasa_carrot",
    "robocasa_bell_pepper",
    "robocasa_tomato",
    "robocasa_orange",
    "robocasa_potato",
    "robocasa_mug",
    "robocasa_plate",
    "robocasa_bowl",
)
GRASPABLE_CDPR_CATALOGS: tuple[str, ...] = ACTIVE_CDPR_CATALOGS[:8]
PLATE_CATALOG = "robocasa_plate"
BOWL_CATALOG = "robocasa_bowl"
CATALOG_TO_ID = {name: index for index, name in enumerate(ACTIVE_CDPR_CATALOGS)}
ID_TO_CATALOG = {index: name for name, index in CATALOG_TO_ID.items()}
INACTIVE_CATALOG_ID = -1


# How far inside first contact a caught-object start closes the fingers. The
# companion to `ObjectVariant.fitted_gripper_opening`: that value is the opening
# at which the pads first touch, and this is the squeeze that turns a touch into
# a grip.
#
# 0.04, not the 0.001/0.03 = 0.0333 that was inlined in five places. Measured
# 2026-08-10: at 0.0333 the object is carried fine over the ~3 cm traverse the
# old curriculum rung produced, and falls out mid-traverse once the rung is a
# real distance -- all eight M0 episodes took the wrong-drop penalty, most with
# the object still 0.08-0.14 m from the receptacle. Reseating at 0.04 stops the
# dropping outright and the failures become horizon failures instead. The
# difference is 6.7e-3 of opening, ~1.3 mm of pad travel, and it was invisible
# until the carry got long enough to expose it.
#
# It is measured against contact, so it moves with `fitted_gripper_opening`:
# re-measure both together if the gripper or the meshes change.
CAUGHT_START_GRIP_SQUEEZE = 0.04


@dataclass(frozen=True)
class PrimitiveSpec:
    primitive: str
    size: tuple[float, float, float]
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class ObjectVariant:
    name: str
    label: str
    asset_directory: str
    asset_files: tuple[str, ...]
    mass: float
    inertia: tuple[float, float, float]
    rest_height: float
    # The gripper opening at which the pads FIRST make bilateral contact with
    # this object, measured on MJWarp by closing on a pad-centred body until the
    # physics reports contact (2026-08-10; see
    # docs/reports/campaign/CDPR_PLACEMENT_PHASE2_PREFLIGHT_REPORT.md). It is not a mesh-bounds
    # number, and the earlier values -- which were -- overstated it by 0.15-0.33
    # on every catalog. Two things derive from it and both broke: the
    # caught-object reset seats the fingers at `fitted - 0.033`, which held
    # nothing, and the reward's release test is `max(0.55, fitted + 0.04)`,
    # which for the orange sat 0.37 above the opening where the object actually
    # leaves the pads -- more than the ~0.30 the gripper can travel before the
    # object settles, so a placement 1.2 mm from the bowl centre scored as a
    # wrong drop. Re-measure with
    # `render_cdpr_task_reference_episodes.py --reseat-held-object` if the
    # gripper or the meshes change; do not derive it from geometry.
    fitted_gripper_opening: float
    primitives: tuple[PrimitiveSpec, ...]
    # Multiplier on the visual mesh's XML scale, applied at compile time. 1.0
    # on the CDPR; the WidowX catalog shrinks the graspable objects to its
    # gripper (see `widowx200_object_variants`).
    visual_mesh_scale: float = 1.0

    @property
    def visual_mesh_name(self) -> str:
        return f"{self.name}_visual_mesh"

    @property
    def material_name(self) -> str:
        return f"{self.name}_material"


# Visuals are a deliberately small, manually screened RoboCasa Objaverse
# subset. The variants below avoid photographic backgrounds and branding while
# keeping the complete ten-object visual set below 20k triangles. Each has one
# visual OBJ, so per-world mesh switching remains compatible with MJWarp's
# fixed topology. Contact stays on native primitives: RoboCasa's large convex
# decompositions are intentionally not placed in the hot path.
OBJECT_VARIANTS: dict[str, ObjectVariant] = {
    "robocasa_apple": ObjectVariant(
        name="robocasa_apple",
        label="apple",
        asset_directory="objects/objaverse/apple/apple_20",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.jpeg",
            "visual/image0.png",
        ),
        mass=0.12,
        inertia=(0.0000874, 0.0000900, 0.0000794),
        rest_height=0.03456,
        fitted_gripper_opening=0.632,
        primitives=(PrimitiveSpec("sphere_0", (0.0345, 0.0, 0.0)),),
    ),
    "robocasa_banana": ObjectVariant(
        name="robocasa_banana",
        label="banana",
        asset_directory="objects/objaverse/banana/banana_19",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.png",
            "visual/image0.png",
        ),
        mass=0.12,
        inertia=(0.000090, 0.000368, 0.000370),
        rest_height=0.03908,
        fitted_gripper_opening=0.315,
        primitives=(
            PrimitiveSpec(
                "box_0",
                (0.045, 0.014, 0.030),
                (-0.035, 0.0, 0.004),
                (0.9978589, 0.0, -0.0654031, 0.0),
            ),
            PrimitiveSpec(
                "box_1",
                (0.045, 0.014, 0.030),
                (0.035, 0.0, -0.004),
                (0.9978589, 0.0, 0.0654031, 0.0),
            ),
        ),
    ),
    "robocasa_carrot": ObjectVariant(
        name="robocasa_carrot",
        label="carrot",
        asset_directory="objects/objaverse/carrot/carrot_1",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.png",
            "visual/image0.png",
        ),
        mass=0.10,
        inertia=(0.000297, 0.0000171, 0.000297),
        rest_height=0.01593,
        fitted_gripper_opening=0.20,
        primitives=(
            PrimitiveSpec(
                "capsule_0",
                (0.014, 0.065, 0.0),
                quat=(0.7071068, 0.7071068, 0.0, 0.0),
            ),
            PrimitiveSpec("sphere_0", (0.012, 0.0, 0.0), (0.0, 0.070, 0.0)),
        ),
    ),
    "robocasa_bell_pepper": ObjectVariant(
        name="robocasa_bell_pepper",
        label="bell pepper",
        asset_directory="objects/objaverse/bell_pepper/bell_pepper_0",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.png",
            "visual/image0.png",
        ),
        mass=0.12,
        inertia=(0.000169, 0.000116, 0.000181),
        rest_height=0.03610,
        fitted_gripper_opening=0.868,
        primitives=(
            PrimitiveSpec("sphere_0", (0.037, 0.0, 0.0), (0.0, -0.012, 0.0)),
            PrimitiveSpec("sphere_1", (0.037, 0.0, 0.0), (0.0, 0.012, 0.0)),
        ),
    ),
    "robocasa_tomato": ObjectVariant(
        name="robocasa_tomato",
        label="tomato",
        asset_directory="objects/objaverse/tomato/tomato_8",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.png",
            "visual/image0.png",
        ),
        mass=0.10,
        inertia=(0.000040, 0.000040, 0.000040),
        rest_height=0.02814,
        fitted_gripper_opening=0.432,
        primitives=(PrimitiveSpec("sphere_0", (0.029, 0.0, 0.0)),),
    ),
    "robocasa_orange": ObjectVariant(
        name="robocasa_orange",
        label="orange",
        asset_directory="objects/objaverse/orange/orange_4",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.jpeg",
            "visual/image0.png",
        ),
        mass=0.13,
        inertia=(0.000050, 0.000050, 0.000050),
        rest_height=0.02783,
        fitted_gripper_opening=0.435,
        primitives=(PrimitiveSpec("sphere_0", (0.029, 0.0, 0.0)),),
    ),
    "robocasa_potato": ObjectVariant(
        name="robocasa_potato",
        label="potato",
        asset_directory="objects/objaverse/potato/potato_3",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.jpeg",
            "visual/image0.png",
        ),
        mass=0.15,
        inertia=(0.000197, 0.0000962, 0.000191),
        rest_height=0.03208,
        fitted_gripper_opening=0.449,
        primitives=(
            PrimitiveSpec(
                "capsule_0",
                (0.029, 0.025, 0.0),
                quat=(0.7071068, 0.7071068, 0.0, 0.0),
            ),
        ),
    ),
    "robocasa_mug": ObjectVariant(
        name="robocasa_mug",
        label="mug",
        asset_directory="objects/objaverse/mug/mug_1",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.png",
            "visual/image0.png",
        ),
        mass=0.22,
        inertia=(0.000343, 0.000269, 0.000471),
        rest_height=0.04520,
        fitted_gripper_opening=0.747,
        primitives=(
            PrimitiveSpec("cylinder_0", (0.038, 0.045, 0.0)),
            PrimitiveSpec("capsule_0", (0.006, 0.018, 0.0), (0.047, 0.0, 0.0)),
        ),
    ),
    "robocasa_plate": ObjectVariant(
        name="robocasa_plate",
        label="plate",
        asset_directory="objects/objaverse/plate/plate_12",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.jpeg",
            "visual/image0.png",
        ),
        mass=0.22,
        inertia=(0.000622, 0.000622, 0.001215),
        rest_height=0.0100,
        fitted_gripper_opening=0.0,
        primitives=(PrimitiveSpec("cylinder_0", (0.091, 0.010, 0.0)),),
    ),
    "robocasa_bowl": ObjectVariant(
        name="robocasa_bowl",
        label="bowl",
        asset_directory="objects/objaverse/bowl/bowl_1",
        asset_files=(
            "model.xml",
            "visual/model_normalized_0.obj",
            "visual/material.mtl",
            "visual/material_0.jpeg",
            "visual/image0.png",
        ),
        mass=0.20,
        inertia=(0.000296, 0.000296, 0.000546),
        rest_height=0.02630,
        fitted_gripper_opening=0.0,
        primitives=(
            PrimitiveSpec("cylinder_0", (0.057, 0.010, 0.0), (0.0, 0.0, -0.016)),
            PrimitiveSpec("box_0", (0.005, 0.052, 0.019), (0.055, 0.0, -0.003)),
            PrimitiveSpec("box_1", (0.005, 0.052, 0.019), (-0.055, 0.0, -0.003)),
            PrimitiveSpec("box_2", (0.052, 0.005, 0.019), (0.0, 0.055, -0.003)),
            PrimitiveSpec("box_3", (0.052, 0.005, 0.019), (0.0, -0.055, -0.003)),
        ),
    ),
}


# ---------------------------------------------------------------------------
# WidowX-200 catalog
# ---------------------------------------------------------------------------
#
# The WidowX gripper spans 8-52 mm between its pads (0.0 -> 1.0 normalized),
# against the CDPR's 35-95 mm, and nothing in the CDPR catalog fits it (see
# robots/widowx200/README.md). The graspable objects are therefore shrunk
# UNIFORMLY to a ~42 mm minor width across the pads (collider width; apple
# 0.61, bell pepper 0.57, tomato/orange/potato 0.72). The first cut was ~35 mm
# -- the bottom of the measured 30-56 mm graspable band, for ~8.5 mm of lateral
# tolerance per side -- but at that size every object rendered as a speck next
# to the arm: 120-340 px in the overview against a 0.55 m robot. 42 mm keeps
# ~5 mm per side at the 52 mm full opening, grows the overview footprint
# 30-50% (tools/audit/widowx200_scene_coverage.py), and still clears the
# gripper body by 14 mm when centred. These are miniature props sized for this
# simulated gripper; payload alone does not determine whether a full-size fruit
# is appropriate. Collider fit does not guarantee a visually matching grip or
# sustained holding: tools/audit/audit_widowx200_object_scale.py checks those
# separately from the short lift measurement.
#
# The mug stays at 0.46 (35 mm across the body). It is never a grasp target,
# and at 0.55 its 50 mm height meets the gripper before the pads close, so its
# opening could not be measured.
#
# Banana and carrot are long and thin: scaling their 28 mm minor width up to
# the band makes them 20 cm long, longer than the 18 cm lattice spacing. They
# keep their CDPR size and the WidowX configs leave them out of every pool.
#
# The receptacles shrink a little (plate 0.8, bowl 0.85) so a plate and a bowl
# fit side by side in the arm's annular workspace with room for the carry.
WIDOWX200_OBJECT_SCALE: dict[str, float] = {
    "robocasa_apple": 0.61,
    "robocasa_banana": 1.0,
    "robocasa_carrot": 1.0,
    "robocasa_bell_pepper": 0.57,
    "robocasa_tomato": 0.72,
    "robocasa_orange": 0.72,
    "robocasa_potato": 0.72,
    "robocasa_mug": 0.46,
    "robocasa_plate": 0.80,
    "robocasa_bowl": 0.85,
}

# First bilateral pad contact on the WidowX gripper, MEASURED with
# tools/audit/measure_widowx200_fitted_openings.py on the compiled scene (the
# same "close until the physics reports contact" protocol as the CDPR values),
# not derived from widths. Receptacles are never grasped and stay 0.0; banana
# and carrot are out of the WidowX pools and are not measured.
WIDOWX200_FITTED_GRIPPER_OPENING: dict[str, float] = {
    "robocasa_apple": 0.809,
    "robocasa_banana": 0.0,
    "robocasa_carrot": 0.0,
    "robocasa_bell_pepper": 0.822,
    "robocasa_tomato": 0.807,
    "robocasa_orange": 0.811,
    "robocasa_potato": 0.797,
    "robocasa_mug": 0.627,
    "robocasa_plate": 0.0,
    "robocasa_bowl": 0.0,
}

# The squeeze past first contact that seats a caught-object start, in this
# gripper's normalized units. Measured with the same tool, by seating, lifting
# 5 cm through the normalized action, and checking the object came along:
#
#   squeeze   0.03-0.08   0.12          0.20+
#   holds     none-some   all but mug   all six, 8-9 cm lift
#
# Not the CDPR's 0.04. "First contact" is read at MJWarp's 2 mm contact
# tolerance, so on this 44 mm span the reported opening sits ~0.08 above the
# geometric surface; 0.04 below it the pads are still not touching, and the
# kp=200 finger servo needs a few millimetres of overlap to make a grip.
WIDOWX200_CAUGHT_START_GRIP_SQUEEZE = 0.20

# Objects lighter than this rattle in a grip; uniform scaling would take the
# mug to 21 g.
_WIDOWX200_MIN_MASS = 0.04


def _scaled_primitive(primitive: PrimitiveSpec, scale: float) -> PrimitiveSpec:
    return replace(
        primitive,
        size=tuple(float(value) * scale for value in primitive.size),
        pos=tuple(float(value) * scale for value in primitive.pos),
    )


def widowx200_object_variants(
    variants: dict[str, ObjectVariant],
) -> dict[str, ObjectVariant]:
    """The CDPR catalog, uniformly rescaled for the WidowX-200 gripper.

    Uniform scaling about the body origin keeps every derived quantity exact:
    collider sizes and offsets and the rest height scale by ``s``; mass by
    ``s**3`` (floored), and inertia by the mass ratio times ``s**2``.
    """

    scaled: dict[str, ObjectVariant] = {}
    for name, variant in variants.items():
        factor = float(WIDOWX200_OBJECT_SCALE[name])
        mass = max(_WIDOWX200_MIN_MASS, float(variant.mass) * factor**3)
        if factor == 1.0:
            mass = float(variant.mass)
        inertia_ratio = (mass / float(variant.mass)) * factor**2
        scaled[name] = replace(
            variant,
            mass=mass,
            inertia=tuple(float(value) * inertia_ratio for value in variant.inertia),
            rest_height=float(variant.rest_height) * factor,
            fitted_gripper_opening=float(WIDOWX200_FITTED_GRIPPER_OPENING[name]),
            primitives=tuple(
                _scaled_primitive(primitive, factor)
                for primitive in variant.primitives
            ),
            visual_mesh_scale=factor,
        )
    return scaled


CDPR_OBJECT_VARIANTS: dict[str, ObjectVariant] = OBJECT_VARIANTS
if ACTIVE_EMBODIMENT == "widowx200":
    OBJECT_VARIANTS = widowx200_object_variants(CDPR_OBJECT_VARIANTS)
    CAUGHT_START_GRIP_SQUEEZE = WIDOWX200_CAUGHT_START_GRIP_SQUEEZE


def slot_geom_name(slot: int, geom_slot: str) -> str:
    if slot < 0 or slot >= 4:
        raise IndexError(slot)
    if geom_slot not in GEOM_SLOT_NAMES:
        raise KeyError(geom_slot)
    return f"mjwarp_slot_{slot}_{geom_slot}"


def catalog_id(name: str | None) -> int:
    if name is None or not str(name).strip():
        return INACTIVE_CATALOG_ID
    normalized = str(name).strip().lower()
    aliases: dict[str, str] = {}
    for catalog, variant in OBJECT_VARIANTS.items():
        aliases[variant.label] = catalog
        aliases[variant.label.replace(" ", "_")] = catalog
    normalized = aliases.get(normalized, normalized)
    if normalized not in CATALOG_TO_ID:
        raise KeyError(
            f"Unsupported MJWarp object catalog {name!r}; supported values are "
            f"{', '.join(ACTIVE_CDPR_CATALOGS)}."
        )
    return CATALOG_TO_ID[normalized]


def catalog_ids(names: Iterable[str | None]) -> list[int]:
    return [catalog_id(name) for name in names]


def robocasa_asset_root(xml_path: Path) -> Path:
    """Return the repository-staged RoboCasa root for the fixed MJCF."""

    xml = Path(xml_path).expanduser().resolve()
    repo_root = xml.parents[3]
    return repo_root / "assets" / "externals" / "robocasa"


def required_asset_paths(xml_path: Path) -> tuple[Path, ...]:
    """Return only visual assets; collision topology is native MJCF geometry."""

    root = robocasa_asset_root(xml_path)
    paths: list[Path] = []
    for catalog in ACTIVE_CDPR_CATALOGS:
        variant = OBJECT_VARIANTS[catalog]
        directory = root / variant.asset_directory
        paths.extend(directory / relative for relative in variant.asset_files)
    return tuple(paths)


def validate_object_assets(xml_path: Path) -> tuple[Path, ...]:
    """Fail early when the curated RoboCasa visual subset is not staged."""

    paths = required_asset_paths(xml_path)
    missing = tuple(path for path in paths if not path.is_file())
    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:12])
        suffix = (
            f"\n  ... and {len(missing) - 12} more"
            if len(missing) > 12
            else ""
        )
        raise FileNotFoundError(
            "The real-object MJWarp scene requires the curated RoboCasa "
            "visual subset. Run `python scripts/stage_cdpr_robocasa_assets.py` "
            f"before starting MJ-Lab. Missing files:\n{preview}{suffix}"
        )
    return paths


def object_assets_sha256(xml_path: Path) -> str:
    """Content fingerprint for the active visual meshes and textures."""

    hasher = hashlib.sha256()
    root = robocasa_asset_root(xml_path)
    for path in validate_object_assets(xml_path):
        relative = path.relative_to(root).as_posix()
        hasher.update(relative.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def _spec_body(spec: object, name: str) -> object:
    """Look up a body across the old and current MuJoCo MjSpec APIs."""

    named_access = getattr(spec, "body", None)
    if callable(named_access):
        body = named_access(name)
        if body is not None:
            return body

    legacy_access = getattr(spec, "find_body", None)
    if callable(legacy_access):
        body = legacy_access(name)
        if body is not None:
            return body

    for body in getattr(spec, "bodies", ()):
        if getattr(body, "name", None) == name:
            return body
    raise KeyError(f"MjSpec body {name!r} was not found.")


def _spec_mesh(spec: object, name: str) -> object:
    named_access = getattr(spec, "mesh", None)
    if callable(named_access):
        mesh = named_access(name)
        if mesh is not None:
            return mesh
    for mesh in getattr(spec, "meshes", ()):
        if getattr(mesh, "name", None) == name:
            return mesh
    raise KeyError(f"MjSpec mesh {name!r} was not found.")


def _scale_catalog_meshes(spec: object) -> None:
    """Apply every variant's ``visual_mesh_scale`` to its mesh asset.

    ALL catalog meshes, in every compiled variant, not only the one that variant
    shows: MJWarp shares mesh vertex data across worlds and takes it from ONE
    host model, while per-world switching only swaps ``geom_dataid``. A mesh
    left unscaled in that host model would render at the CDPR size in every
    world that selects it.
    """

    for variant in OBJECT_VARIANTS.values():
        factor = float(variant.visual_mesh_scale)
        if factor == 1.0:
            continue
        mesh = _spec_mesh(spec, variant.visual_mesh_name)
        mesh.scale = tuple(float(value) * factor for value in mesh.scale)


def _configure_variant_spec(spec: object, variant: ObjectVariant) -> None:
    _scale_catalog_meshes(spec)
    primitive_by_name = {
        primitive.primitive: primitive for primitive in variant.primitives
    }
    for slot in range(4):
        visual = next(
            geom
            for geom in spec.geoms
            if geom.name == slot_geom_name(slot, VISUAL_MESH_SLOT)
        )
        visual.meshname = variant.visual_mesh_name
        visual.material = variant.material_name
        for primitive_name in COLLISION_GEOM_SLOT_NAMES:
            geom = next(
                item
                for item in spec.geoms
                if item.name == slot_geom_name(slot, primitive_name)
            )
            primitive = primitive_by_name.get(primitive_name)
            if primitive is None:
                geom.size = (1.0e-4, 1.0e-4, 1.0e-4)
                # A plane is a half-space: parking below it creates a deep
                # penetration and launches the body. Above the workspace is
                # contact-free while preserving fixed topology.
                geom.pos = (0.0, 0.0, 10.0)
                geom.quat = (1.0, 0.0, 0.0, 0.0)
            else:
                geom.size = primitive.size
                geom.pos = primitive.pos
                geom.quat = primitive.quat
        body = _spec_body(spec, f"mjwarp_object_slot_{slot}")
        body.mass = variant.mass
        body.inertia = variant.inertia
        body.explicitinertial = True


def compile_catalog_variant_models(
    mujoco: object, xml_path: Path, *, base_spec: object | None = None
) -> dict[str, object]:
    """Compile fixed-topology models for every visual/collider variant.

    Per-world switching copies one visual mesh reference plus primitive size
    and transform fields. No collision mesh is loaded or selected at runtime.
    """

    validate_object_assets(xml_path)
    if base_spec is None:
        base_spec = mujoco.MjSpec.from_file(str(Path(xml_path).resolve()))
    compiled: dict[str, object] = {}
    for catalog in ACTIVE_CDPR_CATALOGS:
        spec = base_spec.copy()
        _configure_variant_spec(spec, OBJECT_VARIANTS[catalog])
        compiled[catalog] = spec.compile()
    return compiled
