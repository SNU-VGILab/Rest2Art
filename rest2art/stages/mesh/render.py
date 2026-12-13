from __future__ import annotations

import numpy as np
import trimesh

from rest2art.data.observations import CameraView

# canonical frame: up +Z, front -Y
CANONICAL_UP = np.array([0.0, 0.0, 1.0])
CANONICAL_FRONT = np.array([0.0, -1.0, 0.0])

_AXES = {
    "x": [1.0, 0.0, 0.0], "-x": [-1.0, 0.0, 0.0],
    "y": [0.0, 1.0, 0.0], "-y": [0.0, -1.0, 0.0],
    "z": [0.0, 0.0, 1.0], "-z": [0.0, 0.0, -1.0],
}


def _axis(name: str) -> np.ndarray:
    if name not in _AXES:
        raise ValueError(f"axis must be one of {sorted(_AXES)}, got {name!r}")
    return np.array(_AXES[name])


# per-bin face cap
_MAX_FACES_PER_BIN = 50000

# adaptive background thresholds
_BG_DARK_MEDIAN = 0.45
_BG_DARK_PIXEL = 0.30
_BG_DARK_FRACTION = 0.20

_FALLBACK_GREY = 0.7


def to_canonical_frame(mesh: trimesh.Trimesh, up_axis: str, front_axis: str) -> trimesh.Trimesh:
    """Rotate a mesh from its own (up, front) axes into the pipeline's frame."""
    up_in, front_in = _axis(up_axis), _axis(front_axis)
    if abs(float(np.dot(up_in, front_in))) > 1e-6:
        raise ValueError(f"up_axis {up_axis!r} and front_axis {front_axis!r} must be perpendicular")

    src = np.column_stack([front_in, up_in, np.cross(front_in, up_in)])
    tgt = np.column_stack([CANONICAL_FRONT, CANONICAL_UP,
                           np.cross(CANONICAL_FRONT, CANONICAL_UP)])
    R = tgt @ src.T
    if np.allclose(R, np.eye(3)):
        return mesh
    T = np.eye(4)
    T[:3, :3] = R
    mesh = mesh.copy()
    mesh.apply_transform(T)
    return mesh


def yaw(mesh: trimesh.Trimesh, yaw_deg: float) -> trimesh.Trimesh:
    """Spin the (already Z-up) mesh about the vertical axis by ``yaw_deg``."""
    if not yaw_deg:
        return mesh
    mesh = mesh.copy()
    mesh.apply_transform(
        trimesh.transformations.rotation_matrix(np.radians(yaw_deg), [0, 0, 1]))
    return mesh


def normalize_mesh(mesh: trimesh.Trimesh, target_extent: float = 1.2) -> trimesh.Trimesh:
    mesh = mesh.copy()
    center = mesh.bounds.mean(axis=0)
    mesh.apply_translation(-center)
    max_extent = float((mesh.bounds[1] - mesh.bounds[0]).max())
    if max_extent > 1e-8:
        mesh.apply_scale(target_extent / max_extent)
    return mesh


def _adaptive_background(mesh: trimesh.Trimesh) -> tuple[float, float, float]:
    colors = _vertex_colors(mesh)
    median_brightness = float(np.median(colors))
    dark_fraction = float((colors < _BG_DARK_PIXEL).mean())
    is_dark = median_brightness < _BG_DARK_MEDIAN or dark_fraction > _BG_DARK_FRACTION
    return (1.0, 1.0, 1.0) if is_dark else (0.0, 0.0, 0.0)


def render_mesh_views(
    mesh: trimesh.Trimesh,
    cameras: list[CameraView],
    device: str,
    background: tuple[float, float, float] | None = None,
) -> list[np.ndarray]:
    import torch
    from pytorch3d.renderer import (
        AmbientLights,
        BlendParams,
        HardPhongShader,
        MeshRasterizer,
        MeshRenderer,
        RasterizationSettings,
    )
    from pytorch3d.utils import cameras_from_opencv_projection

    p3d_mesh = _to_pytorch3d(mesh, device)
    lights = AmbientLights(device=device, ambient_color=((1.0, 1.0, 1.0),))
    bg = background if background is not None else _adaptive_background(mesh)

    images: list[np.ndarray] = []
    for cam in cameras:
        h, w = int(cam.height), int(cam.width)
        extr = np.asarray(cam.extrinsics, dtype=np.float32)
        p3d_cam = cameras_from_opencv_projection(
            R=torch.as_tensor(extr[None, :3, :3], device=device),
            tvec=torch.as_tensor(extr[None, :3, 3], device=device),
            camera_matrix=torch.as_tensor(
                np.asarray(cam.intrinsics, dtype=np.float32)[None], device=device),
            image_size=torch.tensor([[h, w]], dtype=torch.float32, device=device),
        ).to(device)

        renderer = MeshRenderer(
            rasterizer=MeshRasterizer(
                cameras=p3d_cam,
                raster_settings=RasterizationSettings(
                    image_size=(h, w), blur_radius=0.0, faces_per_pixel=1,
                    max_faces_per_bin=_MAX_FACES_PER_BIN),
            ),
            shader=HardPhongShader(
                device=device, cameras=p3d_cam, lights=lights,
                blend_params=BlendParams(background_color=bg)),
        )
        with torch.no_grad():
            out = renderer(p3d_mesh)[0]              # (H, W, 4), bg composited
        images.append((out[..., :3].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy())
    return images


def _to_pytorch3d(mesh: trimesh.Trimesh, device: str):
    import torch
    from pytorch3d.renderer import TexturesUV, TexturesVertex
    from pytorch3d.structures import Meshes

    verts = torch.as_tensor(mesh.vertices, dtype=torch.float32, device=device)
    faces = torch.as_tensor(mesh.faces, dtype=torch.int64, device=device)
    visual = getattr(mesh, "visual", None)

    textures = None
    if getattr(visual, "uv", None) is not None and getattr(visual, "material", None) is not None:
        image = getattr(visual.material, "image", None) or getattr(
            visual.material, "baseColorTexture", None)
        if image is not None:
            maps = torch.as_tensor(np.asarray(image)[..., :3] / 255.0,
                                   dtype=torch.float32, device=device)[None]
            verts_uvs = torch.as_tensor(np.asarray(visual.uv), dtype=torch.float32,
                                        device=device)[None]
            textures = TexturesUV(maps=maps, faces_uvs=faces[None], verts_uvs=verts_uvs)

    if textures is None:
        colors = _vertex_colors(mesh)
        textures = TexturesVertex(verts_features=torch.as_tensor(
            colors, dtype=torch.float32, device=device)[None])

    return Meshes(verts=[verts], faces=[faces], textures=textures)


def _vertex_colors(mesh: trimesh.Trimesh) -> np.ndarray:
    """(V, 3) vertex colours in [0, 1]; a neutral grey when the mesh has none."""
    visual = getattr(mesh, "visual", None)
    try:
        vc = visual.to_color().vertex_colors if visual is not None else None
    except Exception:                                          # noqa: BLE001
        vc = getattr(visual, "vertex_colors", None)
    if vc is not None and len(vc) == len(mesh.vertices):
        return np.asarray(vc, dtype=np.float32)[:, :3] / 255.0
    return np.full((len(mesh.vertices), 3), _FALLBACK_GREY, dtype=np.float32)
