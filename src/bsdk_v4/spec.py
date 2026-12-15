"""Coarse building specification (L0 Site, L1 Massing, L2 Storeys) for bsdk_v4.

Corresponds to spec.json in "Building New York City with Agents" (Sec. 3.1 & A.2).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import shapely.geometry as sg


@dataclass
class SiteSpec:
    """L0: metric footprint polygon and local coordinate frame."""

    building_id: str
    name: str
    district: str
    address: str
    lat: float
    lon: float
    footprint: list[list[float]]  # CCW polygon in meters centered near (0, 0)
    osm_id: str = ""
    building_type: str = "yes"
    front_edge: int = 0
    rotation_deg: float = 0.0
    tags: dict[str, str] = field(default_factory=dict)

    def polygon(self) -> sg.Polygon:
        poly = sg.Polygon(self.footprint)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly

    @property
    def area(self) -> float:
        return float(self.polygon().area)


@dataclass
class MassZone:
    """L1: vertical volumetric zone with explicit base and roof heights."""

    name: str
    polygon: list[list[float]]
    z_min: float
    z_max: float
    role: str = "main"  # main | podium | tower | setback | wing | bulkhead | skybridge
    roof_shape: str = "flat"  # flat | gabled | hipped | dome | pyramidal | curved
    roof_height: float = 0.0
    surveyed: bool = True

    def shapely_polygon(self) -> sg.Polygon:
        poly = sg.Polygon(self.polygon)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly


@dataclass
class StoreyBand:
    """L2: vertical band of floors with explicit height and repetition count."""

    role: str  # void_deck | base | podium | shaft | skybridge | crown | attic
    count: int
    height: float
    zone: str = "main"
    z_start: float | None = None
    wall_thickness: float = 0.28


@dataclass
class BuildingSpec:
    """Full L0-L2 coarse specification (spec.json)."""

    site: SiteSpec
    zones: list[MassZone]
    bands: list[StoreyBand]
    evidence_summary: str = ""
    appearance_notes: str = ""
    source: str = "osm+onemap"
    revision_notes: list[str] = field(default_factory=list)

    @property
    def total_height(self) -> float:
        if not self.zones:
            return sum(b.count * b.height for b in self.bands)
        return max(z.z_max + z.roof_height for z in self.zones)

    @property
    def total_storeys(self) -> int:
        return sum(b.count for b in self.bands)

    def check(self) -> list[str]:
        """Validate internal consistency of L0-L2 spec and return list of issues (empty = valid)."""
        issues: list[str] = []
        site_poly = self.site.polygon()
        if site_poly.is_empty or site_poly.area < 4.0:
            issues.append(f"L0 site footprint area too small ({site_poly.area:.2f} m^2)")
        if not self.zones:
            issues.append("L1 massing has no zones")
        zone_names = set()
        for z in self.zones:
            if z.name in zone_names:
                issues.append(f"L1 duplicate zone name '{z.name}'")
            zone_names.add(z.name)
            if z.z_max <= z.z_min:
                issues.append(f"L1 zone '{z.name}' has non-positive height ({z.z_min}..{z.z_max})")
            zp = z.shapely_polygon()
            if zp.is_empty or zp.area < 1.0:
                issues.append(f"L1 zone '{z.name}' polygon is degenerate")
        if not self.bands:
            issues.append("L2 storey table has no bands")
        for idx, b in enumerate(self.bands):
            if b.count < 1:
                issues.append(f"L2 band {idx} ({b.role}) has count < 1")
            if not (2.0 <= b.height <= 18.0):
                issues.append(f"L2 band {idx} ({b.role}) storey height {b.height}m outside [2.0, 18.0]m")
            if b.zone not in zone_names:
                issues.append(f"L2 band {idx} references unknown zone '{b.zone}'")
        # Check band stack vs zone heights
        by_zone: dict[str, list[StoreyBand]] = {}
        for b in self.bands:
            by_zone.setdefault(b.zone, []).append(b)
        zone_map = {z.name: z for z in self.zones}
        for zname, zbands in by_zone.items():
            z = zone_map.get(zname)
            if z is None:
                continue
            cursor = z.z_min
            for b in zbands:
                if b.z_start is not None:
                    cursor = b.z_start
                cursor += b.count * b.height
            if abs(cursor - z.z_max) > max(2.0, 0.25 * (z.z_max - z.z_min)):
                issues.append(
                    f"L2 bands in zone '{zname}' reach {cursor:.2f}m vs zone z_max {z.z_max:.2f}m"
                )
        return issues

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BuildingSpec:
        return cls(
            site=SiteSpec(**data["site"]),
            zones=[MassZone(**z) for z in data["zones"]],
            bands=[StoreyBand(**b) for b in data["bands"]],
            evidence_summary=data.get("evidence_summary", ""),
            appearance_notes=data.get("appearance_notes", ""),
            source=data.get("source", "osm+onemap"),
            revision_notes=list(data.get("revision_notes", [])),
        )


def load_spec(path: str | Path) -> BuildingSpec:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return BuildingSpec.from_dict(data)


def save_spec(spec: BuildingSpec, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(spec.to_dict(), indent=2) + "\n", encoding="utf-8")


def normalize_footprint_lonlat(
    lonlat_ring: list[tuple[float, float]],
    origin_lat: float | None = None,
    origin_lon: float | None = None,
) -> tuple[list[list[float]], float, float]:
    """Convert WGS84 (lon, lat) polygon ring into local tangent-plane meters centered at centroid."""
    pts = list(lonlat_ring)
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    lat0 = origin_lat if origin_lat is not None else sum(p[1] for p in pts) / len(pts)
    lon0 = origin_lon if origin_lon is not None else sum(p[0] for p in pts) / len(pts)
    m_per_deg_lat = 111_132.92 - 559.82 * math.cos(2.0 * math.radians(lat0))
    m_per_deg_lon = 111_412.84 * math.cos(math.radians(lat0))
    xy = [[round((lon - lon0) * m_per_deg_lon, 3), round((lat - lat0) * m_per_deg_lat, 3)] for lon, lat in pts]
    poly = sg.Polygon(xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, sg.MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)
    # Orient CCW
    poly = sg.polygon.orient(poly, sign=1.0)
    # Simplify tiny vertices (< 0.15m)
    poly = poly.simplify(0.15, preserve_topology=True)
    coords = [[round(float(x), 3), round(float(y), 3)] for x, y in list(poly.exterior.coords)[:-1]]
    return coords, lat0, lon0
