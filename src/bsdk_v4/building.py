"""Six-level hierarchical building representation (L0-L5) for bsdk_v4.

Follows "Building New York City with Agents" (arXiv:2612.07444):
  L0: Site (metric footprint polygon & local frame)
  L1: Massing (vertical volumetric zones)
  L2: Storeys (hollow storey shells with floor slabs & wall segments)
  L3: Facade system (elevation layout, bay rhythms, carved openings)
  L4: Element families (add_* functions placing repeated structures)
  L5: Shapes (shape_* factories producing individual solid geometry)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Sequence

import numpy as np
import shapely.geometry as sg
import trimesh

from bsdk_v4.kernel import geometry as gm
from bsdk_v4.materials import Material, SG_MATERIALS, infer_semantic_class
from bsdk_v4.spec import BuildingSpec, MassZone


class JointType(str, Enum):
    FIXED = "fixed"
    REVOLUTE = "revolute"
    PRISMATIC = "prismatic"


@dataclass
class Joint:
    name: str
    parent: str
    child: str
    joint_type: JointType = JointType.FIXED
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower: float = 0.0
    upper: float = 0.0

    @property
    def is_movable(self) -> bool:
        return self.joint_type in (JointType.REVOLUTE, JointType.PRISMATIC)


@dataclass
class Part:
    name: str
    mesh: trimesh.Trimesh
    material: Material
    level: int = 4
    semantic_class: str = "other"
    parent: str = "site_base"
    joint: Joint | None = None
    storey_index: int | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class WallEdge:
    index: int
    start: tuple[float, float]
    end: tuple[float, float]
    length: float
    tangent: tuple[float, float]
    normal: tuple[float, float]  # outward unit normal in XY
    side: str  # front | right | back | left


@dataclass
class Opening:
    edge_index: int
    u_center: float  # 0..1 along edge
    sill_z_rel: float  # meters above storey floor_z
    width: float
    height: float
    arch: bool = False


@dataclass(frozen=True)
class Slot:
    """Local oriented frame on a facade or roof where an L5 shape factory places geometry.

    Local frame convention inside a shape(slot) factory:
      +X: tangent along the facade (width spans [-width/2, +width/2])
      +Y: outward normal from the wall (positive = projects outward, negative = recessed)
      +Z: vertical up (height spans [0, height])
    """

    center: tuple[float, float, float]
    tangent: tuple[float, float, float]
    normal: tuple[float, float, float]
    up: tuple[float, float, float]
    width: float
    height: float
    depth: float
    side: str
    storey_index: int
    role: str = "element"

    def transform_matrix(self) -> np.ndarray:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, 0] = self.tangent
        mat[:3, 1] = self.normal
        mat[:3, 2] = self.up
        mat[:3, 3] = self.center
        return mat


def _classify_edge_side(normal_xy: tuple[float, float]) -> str:
    nx, ny = normal_xy
    # Front faces -Y (south), Right faces +X (east), Back faces +Y (north), Left faces -X (west)
    dots = {
        "front": -ny,
        "right": nx,
        "back": ny,
        "left": -nx,
    }
    return max(dots, key=lambda k: dots[k])


def _extract_edges(poly: sg.Polygon) -> list[WallEdge]:
    poly = sg.polygon.orient(poly, sign=1.0)
    coords = list(poly.exterior.coords)
    edges: list[WallEdge] = []
    for i in range(len(coords) - 1):
        x0, y0 = float(coords[i][0]), float(coords[i][1])
        x1, y1 = float(coords[i + 1][0]), float(coords[i + 1][1])
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 0.05:
            continue
        tx, ty = dx / length, dy / length
        # For CCW polygon, outward normal is (+ty, -tx)
        nx, ny = ty, -tx
        side = _classify_edge_side((nx, ny))
        edges.append(
            WallEdge(
                index=len(edges),
                start=(x0, y0),
                end=(x1, y1),
                length=length,
                tangent=(tx, ty),
                normal=(nx, ny),
                side=side,
            )
        )
    return edges


class Storey:
    """L2 storey shell belonging to a Building."""

    def __init__(
        self,
        building: Building,
        index: int,
        role: str,
        zone_name: str,
        floor_z: float,
        height: float,
        polygon: sg.Polygon,
        wall_thickness: float = 0.28,
        wall_material: Material | None = None,
    ) -> None:
        self.b = building
        self.index = index
        self.role = role
        self.zone_name = zone_name
        self.floor_z = float(floor_z)
        self.height = float(height)
        self.polygon = sg.polygon.orient(polygon, sign=1.0)
        self.wall_thickness = float(wall_thickness)
        self.wall_material = wall_material or SG_MATERIALS["hdb_concrete"]
        self.slab_material = SG_MATERIALS["hdb_concrete"]
        self.edges: list[WallEdge] = _extract_edges(self.polygon)
        self.openings: list[Opening] = []
        self.has_walls: bool = role != "void_deck"
        self.wall_sides_enabled: set[str] = {"front", "right", "back", "left"}

    @property
    def ceiling_z(self) -> float:
        return self.floor_z + self.height

    def set_wall_material(self, material: Material) -> None:
        self.wall_material = material

    def set_slab_material(self, material: Material) -> None:
        self.slab_material = material

    def set_open_void_deck(self, open_deck: bool = True) -> None:
        self.has_walls = not open_deck

    def edges_for_side(self, side: str | int) -> list[WallEdge]:
        if isinstance(side, int):
            return [e for e in self.edges if e.index == side]
        if side == "all":
            return list(self.edges)
        matched = [e for e in self.edges if e.side == side]
        if not matched and self.edges:
            # Fallback to longest edge closest to requested direction
            dirs = {"front": (0, -1), "right": (1, 0), "back": (0, 1), "left": (-1, 0)}
            dx, dy = dirs.get(side, (0, -1))
            best = max(self.edges, key=lambda e: e.normal[0] * dx + e.normal[1] * dy)
            return [best]
        return matched

    def primary_edge(self, side: str | int) -> WallEdge:
        candidates = self.edges_for_side(side)
        if not candidates:
            raise ValueError(f"Storey {self.index} has no edge matching side={side!r}")
        return max(candidates, key=lambda e: e.length)

    def carve_opening(
        self,
        side: str | int,
        u: float,
        sill_z_rel: float,
        width: float,
        height: float,
        *,
        arch: bool = False,
        edge: WallEdge | None = None,
    ) -> Opening:
        target = edge or self.primary_edge(side)
        op = Opening(
            edge_index=target.index,
            u_center=float(u),
            sill_z_rel=float(sill_z_rel),
            width=float(width),
            height=float(height),
            arch=bool(arch),
        )
        self.openings.append(op)
        return op


class Building:
    """Complete articulated 3D building constructed across L0-L5."""

    def __init__(self, spec: BuildingSpec) -> None:
        self.spec = spec
        self.storeys: list[Storey] = []
        self.parts: dict[str, Part] = {}
        self.joints: list[Joint] = []
        self.root_part: str = "site_base"
        self._shells_built: bool = False
        self._declared_facts: dict[str, object] = {}
        self._name_counters: dict[str, int] = {}

    def unique_name(self, base: str) -> str:
        clean = "".join(c if (c.isalnum() or c == "_") else "_" for c in base).strip("_") or "part"
        if clean not in self.parts:
            return clean
        count = self._name_counters.get(clean, 1)
        while f"{clean}_{count}" in self.parts:
            count += 1
        self._name_counters[clean] = count + 1
        return f"{clean}_{count}"

    def storeys_by_role(self, role: str) -> list[Storey]:
        return [s for s in self.storeys if s.role == role]

    def storeys_by_zone(self, zone: str) -> list[Storey]:
        return [s for s in self.storeys if s.zone_name == zone]

    @property
    def total_height(self) -> float:
        if self.storeys:
            return max(s.ceiling_z for s in self.storeys)
        return self.spec.total_height

    def attach(
        self,
        name: str,
        mesh: trimesh.Trimesh,
        material: Material,
        *,
        level: int = 4,
        semantic_class: str | None = None,
        parent: str | None = None,
        storey_index: int | None = None,
        metadata: dict[str, object] | None = None,
    ) -> Part:
        if mesh is None or len(mesh.faces) == 0:
            raise ValueError(f"Cannot attach empty mesh for part '{name}'")
        part_name = self.unique_name(name)
        parent_name = parent or self.root_part
        sem = infer_semantic_class(part_name, semantic_class)
        joint = None
        if part_name != self.root_part:
            joint = Joint(
                name=f"j_{part_name}",
                parent=parent_name,
                child=part_name,
                joint_type=JointType.FIXED,
                origin=(0.0, 0.0, 0.0),
                axis=(0.0, 0.0, 1.0),
                lower=0.0,
                upper=0.0,
            )
            self.joints.append(joint)
        part = Part(
            name=part_name,
            mesh=mesh.copy(),
            material=material,
            level=level,
            semantic_class=sem,
            parent=parent_name,
            joint=joint,
            storey_index=storey_index,
            metadata=dict(metadata or {}),
        )
        self.parts[part_name] = part
        return part

    def attach_movable(
        self,
        name: str,
        mesh: trimesh.Trimesh,
        material: Material,
        *,
        joint_type: JointType,
        origin: Sequence[float],
        axis: Sequence[float],
        lower: float,
        upper: float,
        level: int = 4,
        semantic_class: str | None = None,
        parent: str | None = None,
        storey_index: int | None = None,
    ) -> Part:
        if mesh is None or len(mesh.faces) == 0:
            raise ValueError(f"Cannot attach empty movable mesh for part '{name}'")
        if joint_type == JointType.FIXED:
            raise ValueError("attach_movable requires REVOLUTE or PRISMATIC joint_type")
        ax = np.asarray(axis, dtype=np.float64)
        ax_n = float(np.linalg.norm(ax))
        if ax_n < 1e-8:
            raise ValueError(f"Zero joint axis for '{name}'")
        ax = ax / ax_n
        part_name = self.unique_name(name)
        parent_name = parent or self.root_part
        sem = infer_semantic_class(part_name, semantic_class)
        joint = Joint(
            name=f"j_{part_name}",
            parent=parent_name,
            child=part_name,
            joint_type=joint_type,
            origin=(float(origin[0]), float(origin[1]), float(origin[2])),
            axis=(float(ax[0]), float(ax[1]), float(ax[2])),
            lower=float(lower),
            upper=float(upper),
        )
        self.joints.append(joint)
        part = Part(
            name=part_name,
            mesh=mesh.copy(),
            material=material,
            level=level,
            semantic_class=sem,
            parent=parent_name,
            joint=joint,
            storey_index=storey_index,
        )
        self.parts[part_name] = part
        return part

    def build_shells(self, *, force: bool = False) -> None:
        """Compile L2 hollow storey shells (slabs + walls with carved openings)."""
        if self._shells_built and not force:
            return
        slab_thick = 0.22
        for st in self.storeys:
            # Floor slab (L2)
            floor_mesh = gm.extrude(st.polygon, slab_thick, center=False)
            floor_mesh = gm.translate(floor_mesh, (0.0, 0.0, st.floor_z))
            self.attach(
                f"slab_floor_s{st.index}",
                floor_mesh,
                st.slab_material,
                level=2,
                semantic_class="slab",
                storey_index=st.index,
            )

            # Top roof/ceiling slab on highest storey of each zone
            same_zone = [o for o in self.storeys if o.zone_name == st.zone_name]
            if st is same_zone[-1]:
                ceil_mesh = gm.extrude(st.polygon, slab_thick, center=False)
                ceil_mesh = gm.translate(ceil_mesh, (0.0, 0.0, st.ceiling_z - slab_thick))
                self.attach(
                    f"slab_roof_s{st.index}",
                    ceil_mesh,
                    st.slab_material,
                    level=2,
                    semantic_class="slab",
                    storey_index=st.index,
                )

            if not st.has_walls:
                continue

            # Walls per edge, carving any recorded openings cleanly via 2D polygon holes
            wall_h = max(0.3, st.height - slab_thick)
            for edge in st.edges:
                if edge.side not in st.wall_sides_enabled:
                    continue
                edge_ops = [op for op in st.openings if op.edge_index == edge.index]
                wall_mesh = _build_wall_segment_with_openings(
                    edge=edge,
                    z_bottom=st.floor_z + slab_thick,
                    height=wall_h,
                    thickness=st.wall_thickness,
                    openings=edge_ops,
                )
                if wall_mesh is not None and len(wall_mesh.faces) > 0:
                    self.attach(
                        f"wall_s{st.index}_e{edge.index}_{edge.side}",
                        wall_mesh,
                        st.wall_material,
                        level=3 if edge_ops else 2,
                        semantic_class="wall",
                        storey_index=st.index,
                    )
        self._shells_built = True

    def add_elevator(
        self,
        *,
        xy: tuple[float, float] = (0.0, 0.0),
        width: float = 2.0,
        depth: float = 2.0,
        material_shaft: Material | None = None,
        material_cab: Material | None = None,
    ) -> list[Part]:
        """Add an interior elevator shaft and prismatic-jointed elevator cab spanning all storeys."""
        if not self.storeys:
            return []
        z0 = min(s.floor_z for s in self.storeys)
        z1 = max(s.ceiling_z for s in self.storeys)
        shaft_h = max(3.0, z1 - z0)
        mat_s = material_shaft or SG_MATERIALS["brutalist_concrete"]
        mat_c = material_cab or SG_MATERIALS["aluminum_silver"]
        outer = sg.box(xy[0] - width * 0.5, xy[1] - depth * 0.5, xy[0] + width * 0.5, xy[1] + depth * 0.5)
        inner = outer.buffer(-0.18)
        shaft_poly = outer.difference(inner)
        shaft_mesh = gm.translate(gm.extrude(shaft_poly, shaft_h, center=False), (0.0, 0.0, z0))
        p_shaft = self.attach(
            "elevator_shaft",
            shaft_mesh,
            mat_s,
            level=2,
            semantic_class="wall",
        )
        cab_h = min(2.4, max(1.8, shaft_h * 0.5))
        cab_mesh = gm.box(width - 0.5, depth - 0.5, cab_h, center=True)
        cab_mesh = gm.translate(cab_mesh, (xy[0], xy[1], z0 + cab_h * 0.5 + 0.25))
        travel = max(0.5, shaft_h - cab_h - 0.6)
        p_cab = self.attach_movable(
            "elevator_cab",
            cab_mesh,
            mat_c,
            joint_type=JointType.PRISMATIC,
            origin=(xy[0], xy[1], z0 + cab_h * 0.5 + 0.25),
            axis=(0.0, 0.0, 1.0),
            lower=0.0,
            upper=travel,
            level=4,
            semantic_class="door",
            parent=p_shaft.name,
        )
        return [p_shaft, p_cab]

    def add_stairs(
        self,
        *,
        xy: tuple[float, float] = (2.5, 0.0),
        width: float = 1.4,
        run_length: float = 3.2,
        material: Material | None = None,
    ) -> list[Part]:
        """Add interior stair flights connecting consecutive storeys."""
        mat = material or SG_MATERIALS["hdb_concrete"]
        created: list[Part] = []
        for idx in range(len(self.storeys) - 1):
            st = self.storeys[idx]
            steps = 8
            step_h = st.height / steps
            step_d = run_length / steps
            step_meshes = []
            direction = 1.0 if idx % 2 == 0 else -1.0
            for k in range(steps):
                b = gm.box(width, step_d * 1.05, step_h, center=True)
                y_off = xy[1] + direction * (-run_length * 0.5 + (k + 0.5) * step_d)
                z_off = st.floor_z + (k + 0.5) * step_h
                step_meshes.append(gm.translate(b, (xy[0], y_off, z_off)))
            flight = gm.merge(*step_meshes)
            created.append(
                self.attach(
                    f"stair_flight_s{st.index}",
                    flight,
                    mat,
                    level=2,
                    semantic_class="slab",
                    storey_index=st.index,
                )
            )
        return created

    def movable_joints(self) -> list[Joint]:
        return [j for j in self.joints if j.is_movable]

    def total_triangles(self) -> int:
        return sum(len(p.mesh.faces) for p in self.parts.values())


def _build_wall_segment_with_openings(
    edge: WallEdge,
    z_bottom: float,
    height: float,
    thickness: float,
    openings: Sequence[Opening],
) -> trimesh.Trimesh | None:
    """Build a single wall segment in the vertical plane of `edge`, carving clean openings."""
    L = edge.length
    if L < 0.05 or height < 0.1:
        return None
    wall_2d = sg.box(0.0, 0.0, L, height)
    cut_polys: list[sg.Polygon] = []
    for op in openings:
        cx = op.u_center * L
        x0 = max(0.08, cx - op.width * 0.5)
        x1 = min(L - 0.08, cx + op.width * 0.5)
        y0 = max(0.02, op.sill_z_rel)
        y1 = min(height - 0.08, op.sill_z_rel + op.height)
        if x1 - x0 < 0.12 or y1 - y0 < 0.12:
            continue
        if op.arch and (x1 - x0) > 0.25:
            r = (x1 - x0) * 0.5
            spring = max(y0 + 0.1, y1 - r)
            pts: list[tuple[float, float]] = [(x0, y0), (x1, y0), (x1, spring)]
            for k in range(1, 9):
                ang = math.pi * k / 9.0
                pts.append((0.5 * (x0 + x1) + r * math.cos(ang), spring + r * math.sin(ang)))
            pts.append((x0, spring))
            cut_polys.append(sg.Polygon(pts))
        else:
            cut_polys.append(sg.box(x0, y0, x1, y1))

    if cut_polys:
        union_cut = cut_polys[0]
        for cp in cut_polys[1:]:
            union_cut = union_cut.union(cp)
        rem = wall_2d.difference(union_cut)
    else:
        rem = wall_2d

    if rem.is_empty:
        return None

    # Extrude in local (u, v, w) where u=along wall, v=height, w=inward thickness [0..thickness]
    # Then map to world: p(u, v, w) = edge.start + u * tangent - w * normal + (z_bottom + v) * Z
    geoms = list(rem.geoms) if isinstance(rem, sg.MultiPolygon) else [rem]
    meshes: list[trimesh.Trimesh] = []
    for g in geoms:
        if not isinstance(g, sg.Polygon) or g.area < 1e-4:
            continue
        m = gm.extrude(g, thickness, center=False)
        # m has x=u, y=v (vertical), z=w (inward thickness)
        v_local = m.vertices.copy()
        u_arr = v_local[:, 0]
        v_arr = v_local[:, 1]
        w_arr = v_local[:, 2]
        wx = edge.start[0] + u_arr * edge.tangent[0] - w_arr * edge.normal[0]
        wy = edge.start[1] + u_arr * edge.tangent[1] - w_arr * edge.normal[1]
        wz = z_bottom + v_arr
        m.vertices = np.column_stack([wx, wy, wz])
        trimesh.repair.fix_normals(m)
        meshes.append(m)
    if not meshes:
        return None
    return gm.merge(*meshes)


# ---------------------------------------------------------------------------
# Slot helpers (matching Sec. E code examples)
# ---------------------------------------------------------------------------


def wall_slot(
    storey: Storey,
    side: str | int,
    u: float,
    z: float,
    width: float,
    height: float,
    role: str = "element",
    *,
    depth: float = 0.25,
    edge: WallEdge | None = None,
) -> Slot:
    """Create an oriented facade Slot at normalized horizontal position `u` (0..1) and world `z`."""
    e = edge or storey.primary_edge(side)
    cx = e.start[0] + (e.end[0] - e.start[0]) * float(u)
    cy = e.start[1] + (e.end[1] - e.start[1]) * float(u)
    return Slot(
        center=(cx, cy, float(z)),
        tangent=(e.tangent[0], e.tangent[1], 0.0),
        normal=(e.normal[0], e.normal[1], 0.0),
        up=(0.0, 0.0, 1.0),
        width=float(width),
        height=float(height),
        depth=float(depth),
        side=e.side,
        storey_index=storey.index,
        role=role,
    )


def face_slot(
    storey: Storey,
    side: str | int,
    *,
    u: float = 0.5,
    z: float | None = None,
    width: float | None = None,
    height: float | None = None,
    depth: float = 0.3,
    role: str = "facade",
    edge: WallEdge | None = None,
) -> Slot:
    e = edge or storey.primary_edge(side)
    return wall_slot(
        storey,
        side,
        u=u,
        z=storey.floor_z if z is None else z,
        width=e.length if width is None else width,
        height=storey.height if height is None else height,
        role=role,
        depth=depth,
        edge=e,
    )


def roof_slot(building: Building, *, zone_name: str | None = None, role: str = "roof") -> Slot:
    if zone_name:
        matches = [z for z in building.spec.zones if z.name == zone_name]
        zone = matches[0] if matches else building.spec.zones[0]
    else:
        zone = max(building.spec.zones, key=lambda z: z.z_max)
    poly = zone.shapely_polygon()
    minx, miny, maxx, maxy = poly.bounds
    cx, cy = (minx + maxx) * 0.5, (miny + maxy) * 0.5
    return Slot(
        center=(cx, cy, float(zone.z_max)),
        tangent=(1.0, 0.0, 0.0),
        normal=(0.0, -1.0, 0.0),
        up=(0.0, 0.0, 1.0),
        width=float(maxx - minx),
        height=float(maxy - miny),
        depth=float(zone.roof_height or 2.0),
        side="roof",
        storey_index=max((s.index for s in building.storeys), default=0),
        role=role,
    )


def place_into(slot: Slot, local_mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Transform a solid produced in slot-local coordinates into world building coordinates."""
    return gm.transform(local_mesh, slot.transform_matrix())


def add_slots(
    building: Building,
    *,
    name: str,
    slots: Sequence[Slot],
    element_shape: Callable[[Slot], trimesh.Trimesh],
    material: Material,
    level: int = 4,
    semantic_class: str | None = None,
    merge_all: bool = False,
) -> list[Part]:
    """Instantiate an L5 shape factory across a sequence of facade slots."""
    created: list[Part] = []
    if merge_all:
        meshes = [place_into(sl, element_shape(sl)) for sl in slots]
        if meshes:
            created.append(
                building.attach(
                    name,
                    gm.merge(*meshes),
                    material,
                    level=level,
                    semantic_class=semantic_class,
                    storey_index=slots[0].storey_index if slots else None,
                )
            )
        return created
    for idx, sl in enumerate(slots):
        mesh = place_into(sl, element_shape(sl))
        created.append(
            building.attach(
                f"{name}_{idx}",
                mesh,
                material,
                level=level,
                semantic_class=semantic_class,
                storey_index=sl.storey_index,
            )
        )
    return created


# ---------------------------------------------------------------------------
# L0-L2 Assembler
# ---------------------------------------------------------------------------


def assemble(spec: BuildingSpec) -> Building:
    """Assemble L0 site, L1 massing zones, and L2 storey shells from spec.json.

    Returns a Building whose storeys are initialized and ready for L3-L5 authoring.
    Call building.build_shells() (automatically invoked by the compiler/exporter if not called)
    after carving L3 openings so walls are generated with exact carved cutouts.
    """
    b = Building(spec)
    site_poly = spec.site.polygon()
    # L0 site ground plinth (extends slightly under ground z=-0.3..0.0)
    plinth_poly = site_poly.buffer(0.35, join_style=2)
    plinth_mesh = gm.translate(gm.extrude(plinth_poly, 0.30, center=False), (0.0, 0.0, -0.30))
    b.attach(
        "site_base",
        plinth_mesh,
        SG_MATERIALS["sidewalk"],
        level=0,
        semantic_class="slab",
        parent="site_base",
    )

    zone_map: dict[str, MassZone] = {z.name: z for z in spec.zones}
    zone_cursors: dict[str, float] = {z.name: float(z.z_min) for z in spec.zones}
    storey_idx = 0
    for band in spec.bands:
        zone = zone_map[band.zone]
        poly = zone.shapely_polygon()
        cursor = float(band.z_start) if band.z_start is not None else zone_cursors[band.zone]
        for _ in range(band.count):
            st = Storey(
                building=b,
                index=storey_idx,
                role=band.role,
                zone_name=band.zone,
                floor_z=cursor,
                height=band.height,
                polygon=poly,
                wall_thickness=band.wall_thickness,
            )
            b.storeys.append(st)
            cursor += band.height
            storey_idx += 1
        zone_cursors[band.zone] = cursor
    return b
