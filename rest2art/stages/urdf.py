from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from rest2art.data.scene_state import PartNode, SceneState
from rest2art.stages.base import RunContext, Stage
from rest2art.utils.fingerprint import slug


class UrdfExportStage(Stage):
    """Writes ``<scene>.urdf`` and records it on ``state.urdf_path``."""

    def run(self, state: SceneState, ctx: RunContext) -> SceneState:
        if not state.graph:
            raise ValueError("UrdfExportStage needs state.graph")
        if not state.completed_meshes:
            raise ValueError("UrdfExportStage needs state.completed_meshes (run completion first)")
        if not state.joints:
            self.log.warning("no joints on the state; every part will be fixed to the base")

        urdf_dir = ctx.work_dir
        xml = build_urdf(
            scene_name=state.scene_id,
            parts=state.graph,
            joints=state.joints,
            mesh_paths=self._relative_meshes(state, urdf_dir),
        )
        path = urdf_dir / f"{_slug(state.scene_id)}.urdf"
        path.write_text(xml, encoding="utf-8")
        state.urdf_path = path

        n_rev = sum(j.get("type") == "revolute" for j in state.joints.values())
        n_pri = sum(j.get("type") == "prismatic" for j in state.joints.values())
        self.log.info("wrote %s (%d links, %d revolute, %d prismatic)",
                      path.name, len(state.graph), n_rev, n_pri)
        return state

    def _relative_meshes(self, state: SceneState, urdf_dir: Path) -> dict[int, str]:
        """Mesh paths relative to the URDF, preferring the OBJ a viewer wants."""
        out = {}
        for part_id, ply in state.completed_meshes.items():
            mesh = ply.with_suffix(".obj") if ply.with_suffix(".obj").exists() else ply
            try:
                out[part_id] = str(mesh.resolve().relative_to(urdf_dir.resolve()))
            except ValueError:
                out[part_id] = str(mesh.resolve())     # outside the work dir; use absolute
        return out


def build_urdf(
    scene_name: str,
    parts: list[PartNode],
    joints: dict[int, dict[str, Any]],
    mesh_paths: dict[int, str],
) -> str:
    """Assemble the URDF XML from the part hierarchy, joints and meshes."""
    # only parts with a mesh become links; a part merged into its parent has none
    linked = [p for p in parts if p.part_id in mesh_paths]
    by_id = {p.part_id: p for p in linked}
    base_id = next((p.part_id for p in linked if p.is_base), None)
    if base_id is None and linked:
        base_id = linked[0].part_id            # no explicit base; anchor the first link

    x = ['<?xml version="1.0"?>', f'<robot name="{_attr(scene_name)}">', '\t<link name="world"/>']

    for part in linked:
        link = _link_name(part)
        joint = joints.get(part.part_id, {})
        origin = joint.get("axis", {}).get("origin", [0.0, 0.0, 0.0])
        direction = joint.get("axis", {}).get("direction", [0.0, 0.0, 1.0])
        is_base = part.part_id == base_id

        x += _link_block(link, mesh_paths[part.part_id], origin, is_base)

        # missing/pruned parent -> reparent to base so the tree stays rooted
        parent_id = part.parent if part.parent in by_id else base_id
        if is_base or parent_id is None or parent_id == part.part_id:
            x += _fixed_to_world(link)
        else:
            parent_origin = ([0.0, 0.0, 0.0] if parent_id == base_id else
                             joints.get(parent_id, {}).get("axis", {}).get("origin",
                                                                           [0.0, 0.0, 0.0]))
            rel_origin = [origin[i] - parent_origin[i] for i in range(3)]
            x += _articulated_joint(link, _link_name(by_id[parent_id]), joint,
                                    rel_origin, direction)

    x.append("</robot>")
    return "\n".join(x) + "\n"


def _link_block(link: str, mesh: str | None, origin, is_base: bool) -> list[str]:
    lines = [f'\t<link name="{link}">']
    if mesh is not None:
        # meshes are in world coords; shift by -origin so the joint frame is the link origin
        off = [0.0, 0.0, 0.0] if is_base else [-origin[0], -origin[1], -origin[2]]
        for tag in ("visual", "collision"):
            lines += [
                f"\t\t<{tag}>",
                f'\t\t\t<origin xyz="{_xyz(off)}" rpy="0 0 0"/>',
                "\t\t\t<geometry>",
                f'\t\t\t\t<mesh filename="{_attr(mesh)}"/>',
                "\t\t\t</geometry>",
                f"\t\t</{tag}>",
            ]
    lines += [
        "\t\t<inertial>",
        '\t\t\t<mass value="1.0"/>',
        '\t\t\t<origin xyz="0 0 0"/>',
        '\t\t\t<inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>',
        "\t\t</inertial>",
        "\t</link>",
    ]
    return lines


def _fixed_to_world(link: str) -> list[str]:
    return [
        f'\t<joint name="world_to_{link}" type="fixed">',
        '\t\t<origin xyz="0 0 0" rpy="0 0 0"/>',
        '\t\t<parent link="world"/>',
        f'\t\t<child link="{link}"/>',
        "\t</joint>",
    ]


# joint kinds URDF understands; anything else becomes a fixed joint
_URDF_JOINT_TYPES = {"revolute", "prismatic", "continuous"}


def _articulated_joint(link, parent_link, joint, origin, direction) -> list[str]:
    kind = joint.get("type", "fixed")
    if kind not in _URDF_JOINT_TYPES:
        kind = "fixed"
    lo, hi = joint.get("range", [0.0, 0.0])
    if kind == "revolute":
        lo, hi = math.radians(lo), math.radians(hi)      # URDF wants radians

    lines = [
        f'\t<joint name="{link}_joint" type="{kind}">',
        f'\t\t<origin xyz="{_xyz(origin)}" rpy="0 0 0"/>',
    ]
    if kind in ("revolute", "prismatic", "continuous"):
        lines.append(f'\t\t<axis xyz="{_xyz(direction)}"/>')
    if kind in ("revolute", "prismatic"):      # continuous has no lower/upper bound
        lines.append(f'\t\t<limit lower="{lo}" upper="{hi}" effort="100" velocity="1.0"/>')
    lines += [f'\t\t<parent link="{parent_link}"/>', f'\t\t<child link="{link}"/>', "\t</joint>"]
    return lines


def _link_name(part: PartNode) -> str:
    return f"{_slug(part.name)}_{part.part_id}"


def _slug(label: str) -> str:
    return slug(label)


def _xyz(v) -> str:
    return f"{v[0]} {v[1]} {v[2]}"


def _attr(s: str) -> str:
    return str(s).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
