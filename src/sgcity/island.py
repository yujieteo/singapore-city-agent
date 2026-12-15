"""Full-island Singapore OSM -> 3D spatial tile pyramid compiler (sgcity.island).

Starts directly from raw `Singapore.osm.pbf` via C++ libosmium to compile:
  1. Deduplicated Singapore buildings (~130k footprints) — suppresses redundant parent
     `building` shells when surveyed `building:part` children cover the footprint, preventing
     coplanar z-fighting on Marina Bay Sands, Esplanade, National Gallery, Jewel, etc.
  2. Stratified Singapore greenery ("City in a Garden"):
     - All OSM green polygons (including multipolygon relations for Central Catchment,
       Bukit Timah, Botanic Gardens, Gardens by the Bay, East Coast Park, Pulau Ubin,
       Sungei Buloh, Southern Ridges) in 3 botanical strata:
         0 = rainforest / wood / nature_reserve (deep tropical emerald)
         1 = park / garden / golf / wetland (lush mid green)
         2 = grass / meadow / pitch / lawn (sunlit turf)
     - All 5,500+ mapped `natural=tree` nodes, 929 `natural=tree_row` avenues, PLUS
       deterministic canopy tree seeding inside rainforests/parks and along primary
       arterial boulevards (~40,000+ instanced 3D tropical rain trees & palms!).
  3. Exact 12-island Singapore coastline, inland reservoirs & Singapore River, expressways,
     arterial/local roads, MRT lines, and 13,800+ mapped street furniture nodes.
  4. Compact gzipped outputs:
     - `island/overview.json.gz` (land, 3-stratum greenery, water, roads, MRT, instanced
       overview buildings with tile grid coords, overview trees, tile index)
     - `island/tiles/t_<gx>_<gz>.json.gz` (2 km x 2 km detailed polygonal buildings,
       detailed local green patches, local roads, local 3D trees, street furniture)
     - `island/search.json.gz` (75k+ named buildings, parks & HDB blocks)
"""

from __future__ import annotations

import gzip
import json
import math
import re
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import osmium
import shapely.geometry as sg
import shapely.ops as sops
import shapely.prepared as sprep

SG_ORIGIN_LAT = 1.3521
SG_ORIGIN_LON = 103.8198
M_PER_DEG_LAT = 111_132.92 - 559.82 * math.cos(2.0 * math.radians(SG_ORIGIN_LAT))
M_PER_DEG_LON = 111_412.84 * math.cos(math.radians(SG_ORIGIN_LAT))

TILE_SIZE_M = 2000.0

TYPOLOGY_NAMES: tuple[str, ...] = (
    "hdb",
    "shophouse",
    "cbd_tower",
    "colonial",
    "mosque",
    "temple",
    "industrial",
    "landed",
    "civic_school",
    "commercial",
    "transport",
    "other",
)

SKILL_FIVE_FOOT_WAY = 1 << 0
SKILL_LOUVERED_SHUTTERS = 1 << 1
SKILL_HDB_VOID_DECK = 1 << 2
SKILL_HDB_CORRIDOR = 1 << 3
SKILL_TROPICAL_SUNSHADE = 1 << 4
SKILL_AC_LEDGE = 1 << 5
SKILL_CURTAIN_WALL = 1 << 6
SKILL_TERRACOTTA_ROOF = 1 << 7
SKILL_BRACKETED_CORNICE = 1 << 8
SKILL_ROOFTOP_TANK_PV = 1 << 9
SKILL_HERO_URDF = 1 << 10

# Exact GPS locations & heights (m) of the 18 iconic Gardens by the Bay Supertrees (species = 3)
SUPERTREES_LLH: list[tuple[float, float, float, float]] = [
    # Supertree Grove (12 trees, 25-50 m)
    (103.86395, 1.28195, 50.0, 14.5),
    (103.86355, 1.28215, 42.0, 12.5),
    (103.86435, 1.28175, 42.0, 12.5),
    (103.86375, 1.28155, 35.0, 11.0),
    (103.86420, 1.28225, 35.0, 11.0),
    (103.86330, 1.28185, 30.0, 10.0),
    (103.86455, 1.28210, 30.0, 10.0),
    (103.86350, 1.28135, 28.0, 9.5),
    (103.86405, 1.28135, 28.0, 9.5),
    (103.86450, 1.28145, 26.0, 9.0),
    (103.86320, 1.28235, 26.0, 9.0),
    (103.86385, 1.28245, 25.0, 8.8),
    # Golden Garden (3 trees near main arrival)
    (103.86200, 1.28045, 32.0, 10.5),
    (103.86235, 1.28025, 28.0, 9.5),
    (103.86175, 1.28015, 26.0, 9.0),
    # Silver Garden (3 trees overlooking Marina Bay)
    (103.86215, 1.28285, 32.0, 10.5),
    (103.86185, 1.28315, 28.0, 9.5),
    (103.86245, 1.28310, 26.0, 9.0),
]


def _inset_ring_fast(ring: list[tuple[float, float]], inset_m: float = 0.04) -> list[tuple[float, float]]:
    """Fast O(n) inward architectural expansion joint (-4 cm) so adjacent party walls never z-fight."""
    n = len(ring)
    if n < 3:
        return ring
    area2 = 0.0
    for i in range(n):
        x0, z0 = ring[i]
        x1, z1 = ring[(i + 1) % n]
        area2 += x0 * z1 - x1 * z0
    if abs(area2) < 30.0:
        return ring
    # For area2 > 0 (CCW in (x,z)), edge (dx,dz) has inward normal (-dz, +dx)
    sign = 1.0 if area2 > 0.0 else -1.0
    out: list[tuple[float, float]] = []
    for i in range(n):
        px, pz = ring[(i - 1) % n]
        cx, cz = ring[i]
        nx, nz = ring[(i + 1) % n]
        e1x, e1z = cx - px, cz - pz
        e2x, e2z = nx - cx, nz - cz
        l1 = math.hypot(e1x, e1z) or 1.0
        l2 = math.hypot(e2x, e2z) or 1.0
        n1x, n1z = -sign * e1z / l1, sign * e1x / l1
        n2x, n2z = -sign * e2z / l2, sign * e2x / l2
        bx, bz = n1x + n2x, n1z + n2z
        bl = math.hypot(bx, bz)
        if bl < 0.25:
            out.append((cx, cz))
        else:
            scale = min(inset_m * 1.4, inset_m / max(0.35, 0.5 * bl))
            out.append((cx + (bx / bl) * scale, cz + (bz / bl) * scale))
    return out

ROOF_IDS = {"flat": 0, "gabled": 1, "hipped": 2, "dome": 3, "pyramidal": 4}

SG_REGIONS: list[dict[str, Any]] = [
    {"id": "all_sg", "name": "All Singapore", "lat": 1.348, "lon": 103.822, "dist": 35500, "pitch": 0.92},
    {"id": "marina_bay", "name": "Marina Bay & CBD", "lat": 1.2840, "lon": 103.8545, "dist": 1650, "pitch": 0.52},
    {"id": "gardens_bay", "name": "Gardens by the Bay", "lat": 1.2816, "lon": 103.8636, "dist": 1100, "pitch": 0.48},
    {"id": "chinatown", "name": "Chinatown & Duxton", "lat": 1.2815, "lon": 103.8435, "dist": 920, "pitch": 0.50},
    {"id": "civic", "name": "Civic District", "lat": 1.2905, "lon": 103.8520, "dist": 1150, "pitch": 0.50},
    {"id": "botanic", "name": "Botanic Gardens & Orchard", "lat": 1.3105, "lon": 103.8220, "dist": 1750, "pitch": 0.50},
    {"id": "bukit_timah", "name": "Bukit Timah & MacRitchie", "lat": 1.3445, "lon": 103.8165, "dist": 2900, "pitch": 0.54},
    {"id": "tampines", "name": "Tampines Heartland", "lat": 1.3532, "lon": 103.9465, "dist": 1450, "pitch": 0.52},
    {"id": "joo_chiat", "name": "Joo Chiat / Katong", "lat": 1.3105, "lon": 103.9020, "dist": 980, "pitch": 0.52},
    {"id": "punggol", "name": "Punggol Waterfront", "lat": 1.4045, "lon": 103.9025, "dist": 1550, "pitch": 0.52},
    {"id": "jurong_east", "name": "Jurong Lake Gardens", "lat": 1.3355, "lon": 103.7320, "dist": 1750, "pitch": 0.52},
    {"id": "woodlands", "name": "Woodlands", "lat": 1.4365, "lon": 103.7865, "dist": 1650, "pitch": 0.52},
    {"id": "changi", "name": "Changi Airport", "lat": 1.3592, "lon": 103.9894, "dist": 2300, "pitch": 0.55},
    {"id": "sentosa", "name": "Sentosa", "lat": 1.2515, "lon": 103.8285, "dist": 2200, "pitch": 0.54},
]

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_HDB_BLK_RE = re.compile(r"^(?:blk\s*|block\s*)?\d+[a-z]?$", re.IGNORECASE)

_CBD_X, _CBD_Z = (103.852 - SG_ORIGIN_LON) * M_PER_DEG_LON, -(1.284 - SG_ORIGIN_LAT) * M_PER_DEG_LAT
_SH_CORES = (
    ((103.844 - SG_ORIGIN_LON) * M_PER_DEG_LON, -(1.283 - SG_ORIGIN_LAT) * M_PER_DEG_LAT),
    ((103.859 - SG_ORIGIN_LON) * M_PER_DEG_LON, -(1.302 - SG_ORIGIN_LAT) * M_PER_DEG_LAT),
    ((103.852 - SG_ORIGIN_LON) * M_PER_DEG_LON, -(1.307 - SG_ORIGIN_LAT) * M_PER_DEG_LAT),
    ((103.902 - SG_ORIGIN_LON) * M_PER_DEG_LON, -(1.311 - SG_ORIGIN_LAT) * M_PER_DEG_LAT),
)


def lonlat_to_xz(lon: float, lat: float) -> tuple[float, float]:
    return (lon - SG_ORIGIN_LON) * M_PER_DEG_LON, -(lat - SG_ORIGIN_LAT) * M_PER_DEG_LAT


def _parse_num(raw: str | None) -> float | None:
    if not raw:
        return None
    m = _NUM_RE.search(raw)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _green_stratum(tags: Any) -> int | None:
    """Classify OSM greenery tags into 0=rainforest/wood, 1=park/garden/golf, 2=grass/lawn."""
    nat = (tags.get("natural") or "").lower()
    lei = (tags.get("leisure") or "").lower()
    lu = (tags.get("landuse") or "").lower()
    if nat in ("wood", "scrub", "wetland") or lu == "forest" or lei == "nature_reserve":
        return 0
    if lei in ("park", "garden", "golf_course", "recreation_ground") or lu in ("recreation_ground", "orchard", "cemetery", "village_green"):
        return 1
    if lu in ("grass", "meadow") or nat in ("grassland", "heath") or lei == "pitch":
        return 2
    return None


def _det_hash_unit(seed_a: int, seed_b: int) -> float:
    h = ((seed_a * 73856093) ^ (seed_b * 19349663)) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def _extract_sg_boundary(pbf_path: Path) -> sg.base.BaseGeometry:
    """Extract Singapore's exact national boundary from OSM relation 536780."""
    outer_way_ids: set[int] = set()
    for obj in osmium.FileProcessor(str(pbf_path)).with_filter(osmium.filter.EntityFilter(osmium.osm.RELATION)):
        if obj.id == 536780:
            for m in obj.members:
                if m.type == "w" and m.role in ("outer", ""):
                    outer_way_ids.add(m.ref)
            break

    lines: list[sg.LineString] = []
    if outer_way_ids:
        for obj in (
            osmium.FileProcessor(str(pbf_path))
            .with_locations()
            .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
            .with_filter(osmium.filter.IdFilter(outer_way_ids))
        ):
            pts = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
            if len(pts) >= 2:
                lines.append(sg.LineString(pts))
        polys = list(sops.polygonize(sops.unary_union(lines)))
        if polys:
            return sops.unary_union(polys).buffer(0.001)

    return sg.Polygon(
        [
            (103.600, 1.155), (104.095, 1.155), (104.095, 1.415), (104.000, 1.445),
            (103.900, 1.430), (103.820, 1.472), (103.755, 1.455), (103.670, 1.435),
            (103.625, 1.345), (103.600, 1.240),
        ]
    )


def _decompose_courtyard_polygon(poly: sg.Polygon, depth: int = 0) -> list[sg.Polygon]:
    """Bisect a courtyard building polygon (with inner holes) into clean, hole-free simple wings.

    Preserves the REAL open-air interior courtyard of Singapore hospitals, schools, malls, and
    university complexes with zero false roof covering the courtyard!
    """
    if not isinstance(poly, sg.Polygon) or poly.is_empty or poly.area < 12.0:
        return []
    if len(poly.interiors) == 0 or depth >= 3:
        return [poly]
    hole = max(poly.interiors, key=lambda r: abs(sg.Polygon(r).area))
    hc = sg.Polygon(hole).centroid
    minx, minz, maxx, maxz = poly.bounds
    span_x = maxx - minx
    span_z = maxz - minz
    # Cut perpendicular to the longer axis through the courtyard centroid with a 4 cm joint
    if span_x >= span_z:
        blade = sg.LineString([(hc.x, minz - 5.0), (hc.x, maxz + 5.0)]).buffer(0.02)
    else:
        blade = sg.LineString([(minx - 5.0, hc.y), (maxx + 5.0, hc.y)]).buffer(0.02)
    cut = poly.difference(blade)
    parts = list(cut.geoms) if isinstance(cut, sg.MultiPolygon) else ([cut] if isinstance(cut, sg.Polygon) else [])
    if len(parts) <= 1:
        # Try orthogonal axis if first cut missed
        if span_x >= span_z:
            blade = sg.LineString([(minx - 5.0, hc.y), (maxx + 5.0, hc.y)]).buffer(0.02)
        else:
            blade = sg.LineString([(hc.x, minz - 5.0), (hc.x, maxz + 5.0)]).buffer(0.02)
        cut = poly.difference(blade)
        parts = list(cut.geoms) if isinstance(cut, sg.MultiPolygon) else ([cut] if isinstance(cut, sg.Polygon) else [])
    if len(parts) <= 1:
        return [sg.Polygon(poly.exterior)]
    out: list[sg.Polygon] = []
    for p in parts:
        if isinstance(p, sg.Polygon) and p.area >= 12.0:
            out.extend(_decompose_courtyard_polygon(p, depth + 1))
    return out


def _extract_all_multipolygons(
    pbf_path: Path, sg_prep: Any
) -> tuple[
    list[tuple[int, sg.Polygon, str]],
    list[tuple[sg.Polygon, str]],
    list[tuple[int, dict[str, str], list[sg.Polygon]]],
    dict[int, str],
]:
    """Extract OSM multipolygon nature reserves, reservoirs/rivers, 1,654 courtyard buildings & 168 type=building relation names!"""
    green_outers: dict[int, tuple[int, str, list[int]]] = {}
    water_outers: dict[int, tuple[str, list[int]]] = {}
    bldg_rels: dict[int, tuple[dict[str, str], list[int], list[int]]] = {}
    part_name_by_way: dict[int, str] = {}
    needed_ways: set[int] = set()
    for obj in osmium.FileProcessor(str(pbf_path)).with_filter(osmium.filter.EntityFilter(osmium.osm.RELATION)):
        rtype = obj.tags.get("type")
        if rtype == "building":
            rname = (obj.tags.get("name") or obj.tags.get("name:en") or "").strip()
            if rname:
                for m in obj.members:
                    if m.type == "w" and m.role in ("part", "outline", "outer", ""):
                        part_name_by_way.setdefault(m.ref, rname)
            continue
        if rtype != "multipolygon":
            continue
        is_b = "building" in obj.tags or "building:part" in obj.tags
        if is_b:
            outers = [m.ref for m in obj.members if m.type == "w" and m.role in ("outer", "")]
            inners = [m.ref for m in obj.members if m.type == "w" and m.role == "inner"]
            if outers:
                bldg_rels[obj.id] = (dict(obj.tags), outers, inners)
                needed_ways.update(outers)
                needed_ways.update(inners)
            continue
        nat = (obj.tags.get("natural") or "").lower()
        ww = (obj.tags.get("waterway") or "").lower()
        lu = (obj.tags.get("landuse") or "").lower()
        is_water = nat in ("water", "bay") or ww == "riverbank" or lu == "reservoir"
        strat = None if is_water else _green_stratum(obj.tags)
        if not is_water and strat is None:
            continue
        ways = [m.ref for m in obj.members if m.type == "w" and m.role in ("outer", "")]
        if not ways:
            continue
        name = obj.tags.get("name") or ""
        if is_water:
            water_outers[obj.id] = (name, ways)
        elif strat is not None:
            green_outers[obj.id] = (strat, name, ways)
        needed_ways.update(ways)

    if not needed_ways:
        return [], [], [], part_name_by_way

    way_geoms: dict[int, sg.LineString] = {}
    for obj in (
        osmium.FileProcessor(str(pbf_path))
        .with_locations()
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
        .with_filter(osmium.filter.IdFilter(needed_ways))
    ):
        pts = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
        if len(pts) >= 2:
            way_geoms[obj.id] = sg.LineString(pts)

    out_green: list[tuple[int, sg.Polygon, str]] = []
    for _, (strat, name, wids) in green_outers.items():
        lns = [way_geoms[wid] for wid in wids if wid in way_geoms]
        if not lns:
            continue
        for poly in sops.polygonize(sops.unary_union(lns)):
            if not isinstance(poly, sg.Polygon) or poly.area < 1e-6:
                continue
            if not sg_prep.contains(poly.representative_point()):
                continue
            out_green.append((strat, poly, name))

    out_water: list[tuple[sg.Polygon, str]] = []
    for _, (name, wids) in water_outers.items():
        lns = [way_geoms[wid] for wid in wids if wid in way_geoms]
        if not lns:
            continue
        for poly in sops.polygonize(sops.unary_union(lns)):
            if not isinstance(poly, sg.Polygon) or poly.area < 5e-7:
                continue
            if not sg_prep.contains(poly.representative_point()):
                continue
            out_water.append((poly, name))

    out_bldgs: list[tuple[int, dict[str, str], list[sg.Polygon]]] = []
    for rid, (tags, outers, inners) in bldg_rels.items():
        o_lns = [way_geoms[wid] for wid in outers if wid in way_geoms]
        if not o_lns:
            continue
        outer_polys = [p for p in sops.polygonize(sops.unary_union(o_lns)) if isinstance(p, sg.Polygon) and p.area >= 8e-10]
        if not outer_polys:
            continue
        # Filter to Singapore national boundary
        sg_outers = [p for p in outer_polys if sg_prep.contains(p.representative_point())]
        if not sg_outers:
            continue
        i_lns = [way_geoms[wid] for wid in inners if wid in way_geoms]
        inner_union = None
        if i_lns:
            ipolys = [p for p in sops.polygonize(sops.unary_union(i_lns)) if isinstance(p, sg.Polygon) and p.area >= 4e-10]
            if ipolys:
                inner_union = sops.unary_union(ipolys)
        wings_xz: list[sg.Polygon] = []
        for op in sg_outers:
            ext_xz = [lonlat_to_xz(lon, lat) for lon, lat in list(op.exterior.coords)[:-1]]
            if len(ext_xz) < 3:
                continue
            p_xz = sg.Polygon(ext_xz).buffer(0)
            if inner_union is not None:
                # Project inner holes intersecting this outer ring to XZ and subtract them cleanly
                ip_list = list(inner_union.geoms) if hasattr(inner_union, "geoms") else [inner_union]
                holes_xz: list[sg.Polygon] = []
                for hp in ip_list:
                    if isinstance(hp, sg.Polygon) and op.intersects(hp):
                        h_pts = [lonlat_to_xz(lon, lat) for lon, lat in list(hp.exterior.coords)[:-1]]
                        if len(h_pts) >= 3:
                            holes_xz.append(sg.Polygon(h_pts).buffer(0))
                if holes_xz:
                    p_xz = p_xz.difference(sops.unary_union(holes_xz))
            p_geoms = list(p_xz.geoms) if isinstance(p_xz, sg.MultiPolygon) else ([p_xz] if isinstance(p_xz, sg.Polygon) else [])
            for pg in p_geoms:
                if isinstance(pg, sg.Polygon) and 10.0 <= pg.area <= 350_000.0:
                    wings_xz.extend(_decompose_courtyard_polygon(pg))
        if wings_xz:
            out_bldgs.append((rid, tags, wings_xz))

    return out_green, out_water, out_bldgs, part_name_by_way


def _synthesize_compound_buildings(
    poly_xz: sg.Polygon,
    kind: str,
    name: str,
    addr: str,
    hn: str,
    religion: str,
    base_id: int,
) -> list[dict[str, Any]]:
    """Synthesize street-aligned, compound-clipped Strong+Refinement Singapore architecture on empty OSM sites.

    Used ONLY when a mapped named Singapore built compound (e.g. Tampines Primary School,
    Tampines Secondary School, Dunman High, Tampines Meridian JC, hospitals, temples, malls)
    has ZERO surveyed OSM building footprints inside its real compound boundary.
    """
    if not isinstance(poly_xz, sg.Polygon) or poly_xz.is_empty or poly_xz.area < 320.0:
        return []
    pts_ext = [(float(x), float(z)) for x, z in list(poly_xz.exterior.coords)[:-1]]
    if len(pts_ext) < 3:
        return []
    _, cx, cz, span_u, span_v, ang = _fast_ring_stats(pts_ext)
    if span_u < 16.0 or span_v < 14.0:
        return []

    inset = 5.5 if min(span_u, span_v) >= 42.0 else 2.5
    safe = poly_xz.buffer(-inset)
    if isinstance(safe, sg.MultiPolygon):
        safe = max(safe.geoms, key=lambda g: g.area)
    if not isinstance(safe, sg.Polygon) or safe.is_empty or safe.area < 140.0:
        safe = poly_xz.buffer(-1.0)
        if isinstance(safe, sg.MultiPolygon):
            safe = max(safe.geoms, key=lambda g: g.area)
        if not isinstance(safe, sg.Polygon) or safe.is_empty or safe.area < 100.0:
            return []

    # Compute local (u, v) bounds of safe polygon aligned to the compound's street-fronting angle `ang`
    c_m, s_m = math.cos(-ang), math.sin(-ang)
    c_p, s_p = math.cos(ang), math.sin(ang)
    us: list[float] = []
    vs: list[float] = []
    for x, z in list(safe.exterior.coords)[:-1]:
        rx, rz = x - cx, z - cz
        us.append(rx * c_m - rz * s_m)
        vs.append(rx * s_m + rz * c_m)
    u0, u1 = min(us), max(us)
    v0, v1 = min(vs), max(vs)
    su, sv = u1 - u0, v1 - v0
    if su < 12.0 or sv < 10.0:
        return []

    def rot_rect(uc: float, vc: float, du: float, dv: float) -> sg.Polygon:
        hu, hv = du * 0.5, dv * 0.5
        corners = [
            (uc - hu, vc - hv),
            (uc + hu, vc - hv),
            (uc + hu, vc + hv),
            (uc - hu, vc + hv),
        ]
        return sg.Polygon([(cx + u * c_p - v * s_p, cz + u * s_p + v * c_p) for u, v in corners])

    specs: list[tuple[sg.Polygon, int, float, int, int, int, str]] = []
    lname = name.lower()
    is_edu = kind in ("school", "college", "university", "kindergarten", "childcare", "education")
    if is_edu:
        # Classic Singapore MOE Tropical Courtyard School Campus (4-storey L/U academic wings + MPH hall!)
        acad_skills = SKILL_TROPICAL_SUNSHADE | SKILL_CURTAIN_WALL | SKILL_ROOFTOP_TANK_PV | SKILL_TERRACOTTA_ROOF
        h_main = 15.8 if kind in ("school", "college", "university") else 10.5
        lvls_main = 4 if kind in ("school", "college", "university") else 3
        d_wing = min(14.5, max(10.0, sv * 0.16))
        # 1. Main Academic & Administration Block along front street edge (carries exact school name!)
        specs.append((rot_rect(0.5 * (u0 + u1), v0 + d_wing * 0.55, su * 0.84, d_wing), 8, h_main, lvls_main, 1, acad_skills, name))
        # 2. Perpendicular Classroom / Science Lab Wing forming classic MOE L/U courtyard
        if sv >= 44.0:
            w_side = min(13.5, max(10.0, su * 0.15))
            specs.append((rot_rect(u0 + w_side * 0.55, v0 + sv * 0.44, w_side, sv * 0.62), 8, h_main, lvls_main, 1, acad_skills, ""))
        # 3. Multi-Purpose School Hall / Indoor Sports Hall on opposite flank
        if su >= 58.0 and sv >= 48.0:
            w_hall = min(22.0, su * 0.24)
            d_hall = min(30.0, sv * 0.34)
            specs.append((rot_rect(u1 - w_hall * 0.55, v0 + d_wing + d_hall * 0.52, w_hall, d_hall), 8, 11.6, 2, 2, acad_skills, ""))
        # 4. Rear Classroom / Canteen Wing on large Secondary / JC / University campuses
        if sv >= 88.0 and poly_xz.area >= 16_000.0:
            specs.append((rot_rect(0.5 * (u0 + u1), v1 - d_wing * 0.60, su * 0.56, d_wing * 0.92), 8, 12.2, 3, 1, acad_skills, ""))
    elif kind == "place_of_worship":
        if religion == "muslim" or "mosque" in lname or "masjid" in lname:
            typ, h, lvls, roof, sk = 4, 14.5, 2, 3, SKILL_ROOFTOP_TANK_PV
        elif religion in ("hindu", "buddhist", "taoist") or "temple" in lname:
            typ, h, lvls, roof, sk = 5, 13.0, 2, 4, SKILL_TERRACOTTA_ROOF
        else:
            typ, h, lvls, roof, sk = 3, 13.5, 2, 2, SKILL_TERRACOTTA_ROOF | SKILL_BRACKETED_CORNICE
        specs.append((rot_rect(0.5 * (u0 + u1), 0.5 * (v0 + v1), min(42.0, su * 0.66), min(32.0, sv * 0.60)), typ, h, lvls, roof, sk, name))
    elif kind in ("hospital", "community_centre", "library", "police", "fire_station", "sports_centre", "stadium", "social_facility", "theatre", "arts_centre", "townhall", "courthouse", "institutional"):
        sk = SKILL_TROPICAL_SUNSHADE | SKILL_CURTAIN_WALL | SKILL_ROOFTOP_TANK_PV
        h_c = 24.0 if kind == "hospital" else (16.5 if kind in ("community_centre", "library", "sports_centre", "stadium", "theatre", "arts_centre") else 13.0)
        lvls_c = max(2, int(round(h_c / 3.8)))
        roof_c = 2 if kind in ("sports_centre", "stadium", "fire_station") else 0
        specs.append((rot_rect(0.5 * (u0 + u1), 0.5 * (v0 + v1), min(68.0, su * 0.72), min(36.0, sv * 0.52)), 8, h_c, lvls_c, roof_c, sk, name))
        if sv >= 55.0:
            specs.append((rot_rect(u0 + min(14.0, su * 0.22), v0 + sv * 0.24, min(24.0, su * 0.36), min(18.0, sv * 0.28)), 8, h_c * 0.75, max(2, lvls_c - 1), roof_c, sk, ""))
    elif kind in ("mall", "department_store", "marketplace", "hotel", "commercial", "retail"):
        is_hotel = kind == "hotel"
        typ = 2 if is_hotel else 9
        h_m = 36.0 if is_hotel else (18.0 if kind in ("mall", "department_store") else 10.5)
        lvls_m = max(2, int(round(h_m / 3.8)))
        sk = SKILL_CURTAIN_WALL | SKILL_ROOFTOP_TANK_PV | SKILL_TROPICAL_SUNSHADE
        specs.append((rot_rect(0.5 * (u0 + u1), 0.5 * (v0 + v1), min(72.0, su * 0.76), min(44.0, sv * 0.68)), typ, h_m, lvls_m, 0, sk, name))
    elif kind == "residential" and poly_xz.area <= 14_000.0:
        is_small = poly_xz.area < 1_600.0
        typ = 7 if is_small else 0
        h_r = 9.2 if is_small else 26.0
        lvls_r = 2 if is_small else 8
        roof_r = 1 if is_small else 0
        sk = (SKILL_TERRACOTTA_ROOF | SKILL_TROPICAL_SUNSHADE) if is_small else (SKILL_HDB_VOID_DECK | SKILL_HDB_CORRIDOR | SKILL_AC_LEDGE | SKILL_ROOFTOP_TANK_PV)
        specs.append((rot_rect(0.5 * (u0 + u1), 0.5 * (v0 + v1), min(46.0, su * 0.72), min(18.0, sv * 0.44)), typ, h_r, lvls_r, roof_r, sk, name))
    else:
        return []

    out: list[dict[str, Any]] = []
    # Keep synthesized wings strictly non-overlapping by subtracting already-placed wings!
    occupied: sg.base.BaseGeometry | None = None
    for wi, (rect, typ, h, lvls, roof_id, sk, wname) in enumerate(specs):
        clipped = rect.intersection(safe)
        if occupied is not None and not clipped.is_empty:
            clipped = clipped.difference(occupied.buffer(0.15))
        c_polys = list(clipped.geoms) if isinstance(clipped, sg.MultiPolygon) else ([clipped] if isinstance(clipped, sg.Polygon) else [])
        c_polys = [p for p in c_polys if isinstance(p, sg.Polygon) and p.area >= 110.0]
        if not c_polys:
            continue
        wing_poly = max(c_polys, key=lambda p: p.area)
        occupied = wing_poly if occupied is None else occupied.union(wing_poly)
        pts = [(float(x), float(z)) for x, z in list(wing_poly.exterior.coords)[:-1]]
        ring = _simplify_ring_fast(pts, max_pts=16, min_hop=0.4)
        if len(ring) < 3:
            continue
        area, wcx, wcz, wbw, wbd, wang = _fast_ring_stats(ring)
        if area < 90.0:
            continue
        out.append(
            {
                "id": base_id + wi,
                "is_part": False,
                "ring": ring,
                "area": area,
                "cx": wcx,
                "cz": wcz,
                "bw": wbw,
                "bd": wbd,
                "ang": wang,
                "typ": typ,
                "h": h,
                "min_h": 0.0,
                "lvls": lvls,
                "roof_id": roof_id,
                "skills": sk,
                "name": wname if wi == 0 or not out else "",
                "addr": addr if wi == 0 or not out else "",
                "hn": hn if wi == 0 or not out else "",
            }
        )
    return out


def _fast_ring_stats(pts: list[tuple[float, float]]) -> tuple[float, float, float, float, float, float]:
    n = len(pts)
    area2 = 0.0
    cx = 0.0
    cz = 0.0
    best_len2 = -1.0
    best_dx = 1.0
    best_dz = 0.0
    for i in range(n):
        x0, z0 = pts[i]
        x1, z1 = pts[(i + 1) % n]
        area2 += x0 * z1 - x1 * z0
        cx += x0
        cz += z0
        dx, dz = x1 - x0, z1 - z0
        l2 = dx * dx + dz * dz
        if l2 > best_len2:
            best_len2 = l2
            best_dx, best_dz = dx, dz
    area = abs(area2) * 0.5
    cx /= n
    cz /= n
    ang = math.atan2(best_dz, best_dx)
    ca, sa = math.cos(-ang), math.sin(-ang)
    min_u = min_v = 1e18
    max_u = max_v = -1e18
    for x, z in pts:
        rx, rz = x - cx, z - cz
        u = rx * ca - rz * sa
        v = rx * sa + rz * ca
        if u < min_u: min_u = u
        if u > max_u: max_u = u
        if v < min_v: min_v = v
        if v > max_v: max_v = v
    return area, cx, cz, max(2.0, max_u - min_u), max(2.0, max_v - min_v), ang


def _simplify_ring_fast(pts: list[tuple[float, float]], max_pts: int = 24, min_hop: float = 0.4) -> list[tuple[float, float]]:
    if len(pts) >= 2 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) < 3:
        return []
    hop2 = min_hop * min_hop
    out: list[tuple[float, float]] = [pts[0]]
    for p in pts[1:]:
        lx, lz = out[-1]
        if (p[0] - lx) ** 2 + (p[1] - lz) ** 2 >= hop2:
            out.append(p)
    if len(out) >= 3 and (out[0][0] - out[-1][0]) ** 2 + (out[0][1] - out[-1][1]) ** 2 < hop2:
        out.pop()
    if len(out) < 3:
        return []
    if len(out) > max_pts:
        poly = sg.Polygon(out).buffer(0)
        if isinstance(poly, sg.MultiPolygon):
            poly = max(poly.geoms, key=lambda g: g.area)
        if isinstance(poly, sg.Polygon):
            simp = poly.simplify(max(1.2, min_hop * 3.0), preserve_topology=True)
            if isinstance(simp, sg.Polygon):
                out = [(float(x), float(z)) for x, z in list(simp.exterior.coords)[:-1]]
    area2 = sum(out[i][0] * out[(i + 1) % len(out)][1] - out[(i + 1) % len(out)][0] * out[i][1] for i in range(len(out)))
    if area2 < 0:
        out.reverse()
    return out if len(out) >= 3 else []


def _classify_building(tags: Any, area_m2: float, x_m: float, z_m: float) -> tuple[int, float, float, int, int, int]:
    btype = (tags.get("building") or tags.get("building:part") or "yes").lower()
    name = (tags.get("name") or "").lower()
    amenity = (tags.get("amenity") or "").lower()
    religion = (tags.get("religion") or "").lower()
    shop = (tags.get("shop") or "").lower()
    addr_hn = (tags.get("addr:housenumber") or "").strip()

    h_tag = _parse_num(tags.get("height"))
    min_h = _parse_num(tags.get("min_height")) or 0.0
    lvl_tag = _parse_num(tags.get("building:levels"))
    levels = int(round(lvl_tag)) if lvl_tag and 1 <= lvl_tag <= 90 else 0

    dist_cbd = math.hypot(x_m - _CBD_X, z_m - _CBD_Z)
    in_heritage = any(math.hypot(x_m - cx, z_m - cz) < 900.0 for cx, cz in _SH_CORES)

    _CIVIC_TOKS = (
        "school", "university", "college", "polytechnic", "institute", "academy",
        "hospital", "polyclinic", "medical", "library", "community", "tampines hub",
        "sports hub", "stadium", "swimming", "aquatic", "arena", "courthouse",
        "ministry", "town council", "hometeamns", "safra", "civil defence",
    )
    _HERITAGE_TOKS = (
        "museum", "gallery", "theatre", "theater", "concert", "esplanade",
        "raffles hotel", "fullerton", "victoria ", "arts house", "chijmes",
        "cathedral", "church", "chapel", "istana", "parliament", "supreme court",
        "city hall", "peranakan", "armenia",
    )
    _MALL_TOKS = (
        "mall", "plaza", "square", "point", "centre", "center", "complex",
        "market", "hawker", "food centre", "pavilion", "arcade", "galleria",
        "vivocity", "ion orchard", "jewel", "suntec", "westgate", "northpoint",
        "waterway", "century", "tampines 1", "mice", "expo", "convention",
    )

    if religion == "muslim" or "mosque" in name or "masjid" in name or "surau" in name or btype == "mosque":
        typ = 4
    elif religion in ("hindu", "buddhist", "taoist") or "temple" in name or "kuil" in name or "vihara" in name or btype == "temple":
        typ = 5
    elif btype in ("train_station", "transportation") or "mrt" in name or "lrt" in name or "terminal" in name or "interchange" in name:
        typ = 10
    elif btype in ("industrial", "warehouse", "factory", "manufacture", "hangar"):
        typ = 6
    elif btype in ("church", "cathedral", "museum", "theatre") or any(tok in name for tok in _HERITAGE_TOKS):
        typ = 3
    elif (
        btype in ("school", "university", "college", "hospital", "civic", "public", "government", "kindergarten", "stadium", "sports_hall")
        or amenity in ("school", "university", "college", "hospital", "community_centre", "library", "arts_centre", "theatre")
        or any(tok in name for tok in _CIVIC_TOKS)
    ):
        typ = 8
    elif btype in ("house", "detached", "semidetached_house", "bungalow", "villa") or (btype == "terrace" and not in_heritage):
        typ = 7
    elif btype == "shophouse" or (
        in_heritage
        and area_m2 < 420
        and (levels <= 4 or levels == 0)
        and (h_tag is None or h_tag <= 16.5)
        and btype in ("yes", "commercial", "retail", "terrace", "residential", "apartments")
    ):
        typ = 1
    elif btype in ("office", "hotel") or (btype == "commercial" and (levels >= 10 or (h_tag and h_tag >= 35))) or (dist_cbd < 1600 and (levels >= 12 or (h_tag and h_tag >= 42))):
        typ = 2
    elif btype in ("retail", "commercial", "supermarket", "kiosk") or shop != "" or any(tok in name for tok in _MALL_TOKS):
        typ = 9
    elif btype in ("apartments", "residential", "dormitory") or (
        btype == "yes" and (levels >= 5 or (_HDB_BLK_RE.match(addr_hn) and area_m2 >= 320))
    ):
        typ = 0 if (levels >= 4 or area_m2 >= 340 or "blk" in name or "block" in name or _HDB_BLK_RE.match(addr_hn)) else 7
    else:
        typ = 7 if area_m2 < 220 else (0 if (350 <= area_m2 <= 2200 and dist_cbd > 1200) else 11)

    storey_h = 3.8 if typ in (2, 3, 9, 10) else (4.5 if typ == 6 else (3.5 if typ == 1 else 3.05))
    if h_tag is not None and 2.5 <= h_tag <= 320.0:
        height = h_tag
        if levels == 0:
            levels = max(1, int(round(height / storey_h)))
    elif levels > 0:
        height = max(3.0, levels * storey_h + (1.4 if typ == 0 else 0.0))
    else:
        if typ == 0:
            levels = 12 if area_m2 > 600 else 10
            height = levels * 3.05 + 1.4
        elif typ == 1:
            levels, height = 3, 10.6
        elif typ == 2:
            levels = 24 if dist_cbd < 1400 else 12
            height = levels * 3.8
        elif typ == 3:
            levels, height = 3, 13.5
        elif typ in (4, 5):
            levels, height = 2, 11.0
        elif typ == 6:
            levels, height = 2, 10.5
        elif typ == 7:
            levels, height = 2, 7.6
        elif typ == 8:
            levels, height = 4, 15.0
        elif typ == 9:
            levels = 4 if area_m2 > 1200 else 2
            height = levels * 4.0
        elif typ == 10:
            levels, height = 2, 11.5
        else:
            levels = 2 if area_m2 < 450 else 5
            height = levels * 3.3

    height = max(min_h + 2.5, min(300.0, round(height, 1)))
    min_h = max(0.0, min(height - 2.0, round(min_h, 1)))

    r_raw = (tags.get("roof:shape") or "").lower()
    if r_raw in ROOF_IDS:
        roof_id = ROOF_IDS[r_raw]
    elif typ in (1, 7):
        roof_id = ROOF_IDS["gabled"]
    elif typ == 4:
        roof_id = ROOF_IDS["dome"]
    elif typ == 5:
        roof_id = ROOF_IDS["pyramidal"]
    elif typ == 3:
        roof_id = ROOF_IDS["hipped"]
    else:
        roof_id = ROOF_IDS["flat"]

    skills = 0
    if typ == 0:
        skills = SKILL_HDB_VOID_DECK | SKILL_HDB_CORRIDOR | SKILL_TROPICAL_SUNSHADE | SKILL_AC_LEDGE | SKILL_ROOFTOP_TANK_PV
    elif typ == 1:
        skills = SKILL_FIVE_FOOT_WAY | SKILL_LOUVERED_SHUTTERS | SKILL_BRACKETED_CORNICE | SKILL_TERRACOTTA_ROOF
    elif typ == 2:
        skills = SKILL_CURTAIN_WALL | SKILL_ROOFTOP_TANK_PV
    elif typ == 3:
        skills = SKILL_FIVE_FOOT_WAY | SKILL_LOUVERED_SHUTTERS | SKILL_BRACKETED_CORNICE | SKILL_TERRACOTTA_ROOF
    elif typ == 7:
        skills = SKILL_TERRACOTTA_ROOF | SKILL_TROPICAL_SUNSHADE
    elif typ in (8, 9):
        skills = SKILL_TROPICAL_SUNSHADE | SKILL_CURTAIN_WALL | SKILL_ROOFTOP_TANK_PV
    elif typ == 6:
        skills = SKILL_ROOFTOP_TANK_PV

    return typ, height, min_h, levels, roof_id, skills


def _seed_trees_in_polygon(
    poly_xz: sg.Polygon,
    stratum: int,
    tiles_trees: dict[tuple[int, int], list[int]],
    overview_trees: list[int],
    *,
    seed_id: int,
) -> int:
    """Seed realistic tropical canopy trees inside rainforest (0) and park/garden (1) polygons."""
    if stratum not in (0, 1):
        return 0
    area = poly_xz.area
    if area < 450.0:
        return 0
    # Dense equatorial canopy in forests/reserves (~42m spacing), airy parkland groves (~52m)
    step = 42.0 if stratum == 0 else 54.0
    prep = sprep.prep(poly_xz)
    minx, minz, maxx, maxz = poly_xz.bounds
    gx0 = int(math.floor(minx / step))
    gx1 = int(math.ceil(maxx / step))
    gz0 = int(math.floor(minz / step))
    gz1 = int(math.ceil(maxz / step))

    # Cap per huge polygon so Central Catchment stays super fast & balanced (~35k island total)
    cells = max(1, (gx1 - gx0 + 1) * (gz1 - gz0 + 1))
    stride = 1
    if cells > 4500:
        stride = max(2, int(math.sqrt(cells / 3200)))

    added = 0
    for ix in range(gx0, gx1 + 1, stride):
        for iz in range(gz0, gz1 + 1, stride):
            jx = (_det_hash_unit(ix + seed_id, iz) - 0.5) * step * 0.72
            jz = (_det_hash_unit(ix, iz + seed_id * 3) - 0.5) * step * 0.72
            tx = (ix + 0.5) * step + jx
            tz = (iz + 0.5) * step + jz
            if not prep.contains(sg.Point(tx, tz)):
                continue
            r_u = _det_hash_unit(ix * 13 + 7, iz * 29 + 3)
            # Lush broad Dipterocarp canopies in Bukit Timah & Central Catchment reserves
            rad_dm = int(round((8.5 + r_u * 6.0) * 10)) if stratum == 0 else int(round((5.0 + r_u * 4.0) * 10))
            h_dm = int(round((16.0 + r_u * 14.0) * 10)) if stratum == 0 else int(round((8.5 + r_u * 6.5) * 10))
            # 0=Rain Tree/Angsana, 1=Royal/Coconut Palm, 2=Dipterocarp Rainforest Emergent
            species = 2 if stratum == 0 else (1 if r_u > 0.68 else 0)
            gx = int(math.floor(tx / TILE_SIZE_M))
            gz = int(math.floor(tz / TILE_SIZE_M))
            ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
            oz = gz * TILE_SIZE_M + TILE_SIZE_M * 0.5
            tiles_trees[(gx, gz)].extend([int(round((tx - ox) * 10)), int(round((tz - oz) * 10)), rad_dm, h_dm, species])
            # Subsample 1/2 into overview so island-wide tree canopy is lush without bloating overview
            if (ix + iz) % 2 == 0:
                overview_trees.extend([int(round(tx * 0.5)), int(round(tz * 0.5)), rad_dm, h_dm, species])
            added += 1
    return added


def _clamp_i16(v: int) -> int:
    return -32767 if v < -32767 else (32767 if v > 32767 else v)


def _encode_sgt5_tile(
    gx: int,
    gz: int,
    ox: float,
    oz: float,
    bldgs: list[dict[str, Any]],
    roads: list[list[int]],
    greens: list[list[int]],
    furn: list[tuple[int, int, int, int, int, str]],
    trees: list[int],
) -> bytes:
    """Encode one 2 km Singapore tile into 4-byte-aligned little-endian SGT5 binary format.

    SGT5 upgrades Section 5 (street furniture) to 12 bytes/object:
      <hhBBhI = (x_dm, z_dm, cat[0..15], var_len, ang_deg[0..359], name_packed_u32)
    sharing the tile's deduplicated UTF-8 string table for named bus stops, MRT exits,
    ERP gantries, and taxi stands with <1 KB/tile gzip overhead!
    """
    str_buf = bytearray()
    str_cache: dict[str, tuple[int, int]] = {}

    def intern_str(s: str) -> tuple[int, int]:
        if not s:
            return 0, 0
        hit = str_cache.get(s)
        if hit is not None:
            return hit
        b = s.encode("utf-8")[:250]
        off = len(str_buf)
        str_buf.extend(b)
        res = (off, len(b))
        str_cache[s] = res
        return res

    bldg_rows = bytearray()
    poly_coords = bytearray()
    total_poly_pts = 0
    for rec in bldgs:
        p = rec["p"]
        n_pts = min(65535, len(p) // 2)
        n_off, n_len = intern_str(rec.get("n") or "")
        a_off, a_len = intern_str(rec.get("a") or "")
        bldg_rows.extend(
            struct.pack(
                "<iiHHhhBBBBII",
                int(rec["i"]) & 0x7FFFFFFF,
                total_poly_pts,
                n_pts,
                int(rec["s"]) & 0xFFFF,
                _clamp_i16(int(rec["h"])),
                _clamp_i16(int(rec["m"])),
                min(255, max(0, int(rec["l"]))),
                min(255, max(0, int(rec["t"]))),
                min(255, max(0, int(rec["r"]))),
                n_len & 0xFF,
                n_off & 0xFFFFFFFF,
                (a_off & 0x00FFFFFF) | ((a_len & 0xFF) << 24),
            )
        )
        for k in range(n_pts * 2):
            poly_coords.extend(struct.pack("<h", _clamp_i16(int(p[k]))))
        total_poly_pts += n_pts
    while len(poly_coords) & 3:
        poly_coords.append(0)

    road_meta = bytearray()
    road_coords = bytearray()
    total_road_pts = 0
    for seg in roads:
        n_pts = min(65535, (len(seg) - 1) // 2)
        if n_pts < 2:
            continue
        road_meta.extend(struct.pack("<HBB", n_pts, int(seg[0]) & 0xFF, 0))
        for k in range(1, 1 + n_pts * 2):
            road_coords.extend(struct.pack("<h", _clamp_i16(int(seg[k]))))
        total_road_pts += n_pts
    while len(road_coords) & 3:
        road_coords.append(0)

    green_meta = bytearray()
    green_coords = bytearray()
    total_green_pts = 0
    for g in greens:
        n_pts = min(65535, (len(g) - 1) // 2)
        if n_pts < 3:
            continue
        green_meta.extend(struct.pack("<HBB", n_pts, int(g[0]) & 0xFF, 0))
        for k in range(1, 1 + n_pts * 2):
            green_coords.extend(struct.pack("<h", _clamp_i16(int(g[k]))))
        total_green_pts += n_pts
    while len(green_coords) & 3:
        green_coords.append(0)

    furn_buf = bytearray()
    for x_dm, z_dm, cat, var_len, ang_deg, fname in furn:
        f_off, f_len = intern_str(fname)
        packed = (f_off & 0x00FFFFFF) | ((f_len & 0xFF) << 24)
        furn_buf.extend(
            struct.pack(
                "<hhBBhI",
                _clamp_i16(int(x_dm)),
                _clamp_i16(int(z_dm)),
                min(15, max(0, int(cat))),
                min(255, max(0, int(var_len))),
                int(ang_deg) % 360,
                packed,
            )
        )

    tree_buf = bytearray()
    n_trees = len(trees) // 5
    for i in range(n_trees):
        off = i * 5
        tree_buf.extend(
            struct.pack(
                "<hhhhh",
                _clamp_i16(int(trees[off])),
                _clamp_i16(int(trees[off + 1])),
                _clamp_i16(int(trees[off + 2])),
                _clamp_i16(int(trees[off + 3])),
                _clamp_i16(int(trees[off + 4])),
            )
        )
    while len(tree_buf) & 3:
        tree_buf.append(0)

    header = struct.pack(
        "<16i",
        0x35544753,  # "SGT5"
        gx,
        gz,
        int(round(ox)),
        int(round(oz)),
        len(bldgs),
        len(road_meta) // 4,
        len(green_meta) // 4,
        len(furn),
        n_trees,
        total_poly_pts,
        total_road_pts,
        total_green_pts,
        len(str_buf),
        0,
        0,
    )
    return bytes(
        header + bldg_rows + poly_coords + road_meta + road_coords + green_meta + green_coords + furn_buf + tree_buf + str_buf
    )


def build_singapore_island_dataset(pbf_path: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Parse ALL of Singapore from `Singapore.osm.pbf` into deduplicated buildings, greenery, trees & tiles."""
    t0 = time.time()
    pbf = Path(pbf_path)
    out = Path(out_dir)
    tiles_dir = out / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    print("  [1/5] Extracting exact Singapore national boundary, multipolygon reserves, reservoirs & 1,654 courtyard buildings...")
    sg_boundary = _extract_sg_boundary(pbf)
    sg_prep = sprep.prep(sg_boundary)
    b_minlon, b_minlat, b_maxlon, b_maxlat = sg_boundary.bounds
    mp_greens, mp_waters, mp_buildings, part_name_by_way = _extract_all_multipolygons(pbf, sg_prep)
    print(
        f"       Boundary + {len(mp_greens)} green reserves + {len(mp_waters)} reservoirs/rivers + "
        f"{len(mp_buildings)} courtyard building relations + {len(part_name_by_way)} 3D relation parts ready in {time.time() - t0:.1f}s."
    )

    print("  [2/5] Streaming all SG buildings, parts, greenery, trees, coastlines, roads & MRT...")
    # Separate `building` vs `building:part` + collect POI/address nodes & enclosing campus/estate sites for complete labelling!
    raw_buildings: list[dict[str, Any]] = []
    part_centroids_by_cell: dict[tuple[int, int], list[tuple[float, float, float, int]]] = defaultdict(list)
    poi_nodes_by_cell: dict[tuple[int, int], list[tuple[float, float, int, str, str]]] = defaultdict(list)
    major_civic_nodes: list[tuple[int, float, float, str, str, str, str]] = []  # (id, x, z, kind, name, addr, hn)
    site_polys_by_cell: dict[tuple[int, int], list[tuple[float, float, float, float, int, str, str, Any]]] = defaultdict(list)
    built_compound_sites: list[tuple[int, str, str, str, str, str, sg.Polygon]] = []
    overview_labels: list[list[Any]] = []  # [x, z, h, kind, name] (kind: 1=mrt, 2=park/water, 3=landmark/mall/campus)

    # Inject all extracted OSM building & building:part multipolygon relations (courtyard hospitals, schools, malls, condos!)
    rel_building_wings = 0
    for rid, rtags, wings_xz in mp_buildings:
        is_part = "building:part" in rtags
        rname = (
            rtags.get("name")
            or rtags.get("name:en")
            or rtags.get("addr:housename")
            or rtags.get("building:name")
            or rtags.get("operator")
            or ""
        ).strip()
        rhn = (rtags.get("addr:block") or rtags.get("addr:housenumber") or "").strip()
        rst = (rtags.get("addr:street") or "").strip()
        raddr = f"{rhn} {rst}".strip()
        for wi, wing in enumerate(wings_xz):
            pts = [(float(x), float(z)) for x, z in list(wing.exterior.coords)[:-1]]
            ring = _simplify_ring_fast(pts)
            if len(ring) < 3:
                continue
            area, cx, cz, bw, bd, ang = _fast_ring_stats(ring)
            if area < 10.0 or area > 400_000.0:
                continue
            typ, h, min_h, lvls, roof_id, skills = _classify_building(rtags, area, cx, cz)
            b_idx = len(raw_buildings)
            raw_buildings.append(
                {
                    "id": 700_000_000 + (int(rid) % 100_000_000) * 8 + (wi & 7),
                    "is_part": is_part,
                    "ring": ring,
                    "area": area,
                    "cx": cx,
                    "cz": cz,
                    "bw": bw,
                    "bd": bd,
                    "ang": ang,
                    "typ": typ,
                    "h": h,
                    "min_h": min_h,
                    "lvls": lvls,
                    "roof_id": roof_id,
                    "skills": skills,
                    "name": rname if wi == 0 else "",
                    "addr": raddr if wi == 0 else "",
                    "hn": rhn if wi == 0 else "",
                }
            )
            rel_building_wings += 1
            if is_part:
                part_centroids_by_cell[(int(cx // 80), int(cz // 80))].append((cx, cz, area, b_idx))

    tiles_roads: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    tiles_street_objs: dict[tuple[int, int], list[tuple[int, int, int, int, int, str]]] = defaultdict(list)
    raw_street_objs: list[tuple[float, float, int, int, int | None, str]] = []
    road_tangents_by_cell: dict[tuple[int, int], list[tuple[float, float, int, int]]] = defaultdict(list)
    tiles_green: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    tiles_trees: dict[tuple[int, int], list[int]] = defaultdict(list)

    overview_green: list[list[int]] = []   # [stratum, x0, z0, x1, z1, ...]
    overview_trees: list[int] = []         # flat 5-tuples [x_2m, z_2m, rad_dm, h_dm, species]
    overview_roads: list[list[int]] = []
    overview_mrt: list[list[int]] = []
    coast_lines_ll: list[sg.LineString] = []
    water_polys_xz: list[list[int]] = []
    search_index: list[list[Any]] = []

    # Complete 16 Singapore street-object categories (1:1 with sgcity.streets + 4-species roadside Rain Trees!)
    # 0=Bus Stop, 1=ERP Gantry, 2=MRT Exit Totem/Portal, 3=Covered Linkway/Shelter,
    # 4=Traffic Signal, 5=LED Street Lamp, 6=Bloobin Recycling, 7=Public Litter Bin,
    # 8=SCDF Fire Hydrant, 9=HDB/SingPost Letterbox Bank, 10=NParks Bench, 11=Safety Bollard,
    # 12=LTA Road Sign, 13=LTA Taxi Stand, 14=EV Fast Charger, 15=Bicycle Parking / Plaza Planter
    ROAD_CLS_MAP = {
        "motorway": 0, "motorway_link": 0, "trunk": 1, "trunk_link": 1,
        "primary": 2, "secondary": 3, "tertiary": 4, "residential": 5, "unclassified": 5,
    }

    # Add multipolygon reservoirs & rivers (Marina Bay/Reservoir, MacRitchie, Peirce, Seletar, Bedok, Jurong Lake, SG River!)
    for poly_ll, wname in mp_waters:
        s_ll = poly_ll.simplify(0.00025, preserve_topology=True)
        if not isinstance(s_ll, sg.Polygon):
            continue
        pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in list(s_ll.exterior.coords)[:-1]]
        ring = _simplify_ring_fast(pts_xz, max_pts=64, min_hop=4.0)
        if len(ring) >= 3:
            area, wcx, wcz, *_ = _fast_ring_stats(ring)
            if area >= 2_500.0:
                flat_w: list[int] = []
                for px, pz in ring:
                    flat_w.extend([int(round(px)), int(round(pz))])
                water_polys_xz.append(flat_w)
                if wname and area >= 35_000.0:
                    overview_labels.append([int(round(wcx)), int(round(wcz)), 14, 2, wname[:48]])

    # Add multipolygon green reserves first (Central Catchment, Bukit Timah, Botanic Gardens, etc.)
    seeded_tree_count = 0
    for mp_idx, (strat, poly_ll, mp_name) in enumerate(mp_greens):
        s_ll = poly_ll.simplify(0.00045, preserve_topology=True)
        if not isinstance(s_ll, sg.Polygon):
            continue
        pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in list(s_ll.exterior.coords)[:-1]]
        ring = _simplify_ring_fast(pts_xz, max_pts=48, min_hop=6.0)
        if len(ring) < 3:
            continue
        poly_xz = sg.Polygon(ring).buffer(0)
        if isinstance(poly_xz, sg.MultiPolygon):
            poly_xz = max(poly_xz.geoms, key=lambda g: g.area)
        if not isinstance(poly_xz, sg.Polygon) or poly_xz.area < 4000.0:
            continue
        flat_g = [strat]
        for px, pz in ring:
            flat_g.extend([int(round(px)), int(round(pz))])
        overview_green.append(flat_g)
        seeded_tree_count += _seed_trees_in_polygon(poly_xz, strat, tiles_trees, overview_trees, seed_id=mp_idx + 100)
        if mp_name and poly_xz.area > 20_000.0:
            c = poly_xz.centroid
            search_index.append([mp_name[:64], "Nature Reserve / Park", 8, int(round(c.x)), int(round(c.y)), 12.0, mp_idx])
            if poly_xz.area > 45_000.0:
                overview_labels.append([int(round(c.x)), int(round(c.y)), 18, 2, mp_name[:48]])

    fp = (
        osmium.FileProcessor(str(pbf))
        .with_locations()
        .with_filter(
            osmium.filter.KeyFilter(
                "building", "building:part", "highway", "railway",
                "natural", "waterway", "amenity", "emergency", "leisure", "landuse",
                "barrier", "traffic_sign", "covered", "public_transport", "shelter_type",
                "name", "addr:housenumber", "addr:housename", "addr:block",
                "shop", "tourism", "office", "healthcare",
            )
        )
    )

    mapped_trees = 0
    for obj in fp:
        if obj.is_node():
            if not obj.location.valid():
                continue
            lon, lat = obj.location.lon, obj.location.lat
            if not (b_minlon <= lon <= b_maxlon and b_minlat <= lat <= b_maxlat):
                continue
            t = obj.tags
            if t.get("natural") == "tree":
                if not sg_prep.contains(sg.Point(lon, lat)):
                    continue
                x, z = lonlat_to_xz(lon, lat)
                gx = int(math.floor(x / TILE_SIZE_M))
                gz = int(math.floor(z / TILE_SIZE_M))
                ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
                oz = gz * TILE_SIZE_M + TILE_SIZE_M * 0.5
                u = _det_hash_unit(int(obj.id), gx * 31 + gz)
                rad_dm = int(round((4.2 + u * 3.4) * 10))
                h_dm = int(round((7.8 + u * 6.0) * 10))
                sp = 1 if ("palm" in (t.get("leaf_type") or "") or u > 0.78) else 0
                tiles_trees[(gx, gz)].extend([int(round((x - ox) * 10)), int(round((z - oz) * 10)), rad_dm, h_dm, sp])
                overview_trees.extend([int(round(x * 0.5)), int(round(z * 0.5)), rad_dm, h_dm, sp])
                mapped_trees += 1
                continue

            # Collect interior POI & address nodes (MRT stations, malls, schools, hawker centres, HDB block numbers!)
            n_name = (t.get("name") or t.get("name:en") or t.get("addr:housename") or "").strip()
            n_hn = (t.get("addr:block") or t.get("addr:housenumber") or "").strip()
            n_st = (t.get("addr:street") or "").strip()
            n_addr = f"{n_hn} {n_st}".strip()
            rw_n = (t.get("railway") or "").lower()
            am_n = (t.get("amenity") or "").lower()
            sh_n = (t.get("shop") or "").lower()
            to_n = (t.get("tourism") or "").lower()
            of_n = (t.get("office") or "").lower()
            hc_n = (t.get("healthcare") or "").lower()

            if (n_name or n_hn) and sg_prep.contains(sg.Point(lon, lat)):
                x, z = lonlat_to_xz(lon, lat)
                if rw_n in ("station", "halt") and n_name:
                    lbl = n_name if ("mrt" in n_name.lower() or "lrt" in n_name.lower()) else f"{n_name} MRT"
                    overview_labels.append([int(round(x)), int(round(z)), 22, 1, lbl[:48]])
                    search_index.append([lbl[:64], "MRT / LRT Station", 10, int(round(x)), int(round(z)), 24.0, int(obj.id)])
                    poi_nodes_by_cell[(int(x // 35), int(z // 35))].append((x, z, 100, lbl[:60], n_addr[:60]))
                else:
                    prio = 0
                    if sh_n in ("mall", "department_store") or am_n in ("hospital", "university", "college", "place_of_worship", "marketplace", "community_centre", "library", "theatre") or to_n in ("museum", "attraction", "hotel") or hc_n == "hospital":
                        prio = 82
                        if n_name and (sh_n == "mall" or am_n in ("hospital", "university") or to_n in ("museum", "attraction")):
                            overview_labels.append([int(round(x)), int(round(z)), 28, 3, n_name[:48]])
                    elif am_n in ("school", "kindergarten", "clinic", "food_court", "police", "fire_station", "post_office", "townhall") or of_n:
                        prio = 65
                    elif n_name and (sh_n or am_n or to_n):
                        prio = 42
                    elif n_name:
                        prio = 36
                    elif n_hn:
                        prio = 25
                    if prio > 0:
                        poi_nodes_by_cell[(int(x // 35), int(z // 35))].append((x, z, prio, n_name[:60], n_addr[:60]))
                    if n_name and am_n in ("library", "community_centre", "university", "college", "hospital", "fire_station", "police", "place_of_worship"):
                        major_civic_nodes.append((int(obj.id), x, z, am_n, n_name[:60], n_addr[:60], n_hn))

            # Extract ALL 16 Singapore street-object categories from raw OSM nodes (with labels & variants!)
            hw_n = (t.get("highway") or "").lower()
            em_n = (t.get("emergency") or "").lower()
            br_n = (t.get("barrier") or "").lower()
            s_cat: int | None = None
            s_var = int(obj.id) & 0xFF
            s_label = ""
            if hw_n == "bus_stop":
                s_cat = 0
                s_var = int(obj.id) % 3  # 0=green curved, 1=blue pitched, 2=emerald cantilevered
                if n_name:
                    s_label = f"Bus: {n_name}"[:44]
            elif hw_n == "toll_gantry" or br_n == "toll_booth":
                s_cat = 1
                s_var = 46  # 11.5m carriageway span (in 0.25m steps)
                s_label = (n_name if "erp" in n_name.lower() else f"ERP: {n_name}" if n_name else "ERP Gantry")[:44]
            elif rw_n == "subway_entrance":
                s_cat = 2
                col_tag = (t.get("colour") or t.get("ref") or n_name).lower()
                s_var = (
                    1 if ("red" in col_tag or "ns" in col_tag)
                    else 2 if ("blue" in col_tag or "dt" in col_tag)
                    else 3 if ("yellow" in col_tag or "cc" in col_tag)
                    else 4 if ("purple" in col_tag or "ne" in col_tag)
                    else 5 if ("brown" in col_tag or "te" in col_tag)
                    else 0
                )
                ref_s = (t.get("ref") or "").strip()
                if n_name:
                    s_label = n_name[:44]
                elif ref_s:
                    s_label = f"MRT Exit {ref_s}"[:44]
            elif am_n == "shelter":
                s_cat = 3
                s_var = 26  # 6.5m shelter bay
            elif hw_n == "traffic_signals":
                s_cat = 4
            elif hw_n == "street_lamp":
                s_cat = 5
            elif am_n == "recycling":
                s_cat = 6
            elif am_n == "waste_basket":
                s_cat = 7
            elif em_n == "fire_hydrant":
                s_cat = 8
            elif am_n == "post_box":
                s_cat = 9
            elif am_n == "bench":
                s_cat = 10
            elif br_n == "bollard":
                s_cat = 11
            elif "traffic_sign" in t or hw_n in ("stop", "give_way"):
                s_cat = 12
                s_var = 1 if hw_n in ("stop", "give_way") else 0
            elif am_n == "taxi":
                s_cat = 13
                if n_name:
                    s_label = (n_name if "taxi" in n_name.lower() else f"Taxi: {n_name}")[:44]
            elif am_n == "charging_station":
                s_cat = 14
                if n_name:
                    s_label = f"EV: {n_name}"[:44]
            elif am_n in ("bicycle_parking", "fountain", "drinking_water"):
                s_cat = 15
                s_var = 1 if am_n == "fountain" else (2 if am_n == "drinking_water" else 0)

            if s_cat is None or not sg_prep.contains(sg.Point(lon, lat)):
                continue
            x, z = lonlat_to_xz(lon, lat)
            raw_street_objs.append((x, z, s_cat, s_var, None, s_label))
            continue

        if not obj.is_way():
            continue

        t = obj.tags
        nat = t.get("natural")
        is_part = "building:part" in t
        is_bldg = "building" in t or is_part
        hw = t.get("highway")
        rw = t.get("railway")
        ww = t.get("waterway")
        g_strat = None if is_bldg else _green_stratum(t)
        lu = (t.get("landuse") or "").lower()
        am_w = (t.get("amenity") or "").lower()
        sh_w = (t.get("shop") or "").lower()
        to_w = (t.get("tourism") or "").lower()
        lei_w = (t.get("leisure") or "").lower()
        is_named_site = (not is_bldg) and bool(t.get("name")) and (
            lu in ("residential", "commercial", "retail", "industrial", "education", "institutional")
            or am_w in (
                "school", "university", "college", "hospital", "community_centre", "place_of_worship",
                "marketplace", "fire_station", "police", "library", "kindergarten", "childcare",
                "social_facility", "theatre", "arts_centre", "townhall", "courthouse",
            )
            or sh_w in ("mall", "department_store")
            or to_w in ("attraction", "hotel", "museum", "theme_park")
            or lei_w in ("sports_centre", "stadium", "park")
        )

        is_covered_walk = (not is_bldg) and (
            (t.get("covered") == "yes" and hw in ("footway", "path", "pedestrian", "corridor"))
            or am_w in ("shelter", "bicycle_parking")
        )

        if not (is_bldg or is_named_site or is_covered_walk or nat in ("coastline", "water", "tree_row") or g_strat is not None or hw in ROAD_CLS_MAP or rw in ("subway", "light_rail", "rail") or ww == "riverbank"):
            continue

        coords_ll = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
        if len(coords_ll) < 2:
            continue
        mlon, mlat = coords_ll[len(coords_ll) // 2]
        if not (b_minlon <= mlon <= b_maxlon and b_minlat <= mlat <= b_maxlat):
            continue

        if nat == "coastline":
            coast_lines_ll.append(sg.LineString(coords_ll))
            continue

        if not sg_prep.contains(sg.Point(mlon, mlat)):
            continue

        # Tree rows -> instanced boulevard trees every 14 m!
        if nat == "tree_row":
            pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in coords_ll]
            ln = sg.LineString(pts_xz)
            dist_m = 0.0
            k_i = 0
            while dist_m <= ln.length:
                pt = ln.interpolate(dist_m)
                gx = int(math.floor(pt.x / TILE_SIZE_M))
                gz = int(math.floor(pt.y / TILE_SIZE_M))
                ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
                oz = gz * TILE_SIZE_M + TILE_SIZE_M * 0.5
                u = _det_hash_unit(int(obj.id), k_i)
                rad_dm = int(round((4.5 + u * 2.8) * 10))
                h_dm = int(round((8.5 + u * 4.5) * 10))
                tiles_trees[(gx, gz)].extend([int(round((pt.x - ox) * 10)), int(round((pt.y - oz) * 10)), rad_dm, h_dm, 0])
                if k_i % 2 == 0:
                    overview_trees.extend([int(round(pt.x * 0.5)), int(round(pt.y * 0.5)), rad_dm, h_dm, 0])
                mapped_trees += 1
                dist_m += 14.0
                k_i += 1
            continue

        # Green way polygons (parks, forests, woods, gardens, grass, pitches)
        if g_strat is not None and len(coords_ll) >= 4:
            pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in coords_ll]
            ring = _simplify_ring_fast(pts_xz, max_pts=32, min_hop=2.5)
            if len(ring) >= 3:
                area, cx, cz, *_ = _fast_ring_stats(ring)
                if area >= 220.0:
                    if area >= 3500.0:
                        flat_og = [g_strat]
                        for px, pz in ring:
                            flat_og.extend([int(round(px)), int(round(pz))])
                        overview_green.append(flat_og)
                    gx = int(math.floor(cx / TILE_SIZE_M))
                    gz = int(math.floor(cz / TILE_SIZE_M))
                    ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
                    oz = gz * TILE_SIZE_M + TILE_SIZE_M * 0.5
                    flat_tg = [g_strat]
                    for px, pz in ring:
                        flat_tg.extend([int(round((px - ox) * 10.0)), int(round((pz - oz) * 10.0))])
                    tiles_green[(gx, gz)].append(flat_tg)
                    if g_strat in (0, 1) and area >= 1200.0:
                        poly_xz = sg.Polygon(ring).buffer(0)
                        if isinstance(poly_xz, sg.MultiPolygon):
                            poly_xz = max(poly_xz.geoms, key=lambda g: g.area)
                        if isinstance(poly_xz, sg.Polygon):
                            seeded_tree_count += _seed_trees_in_polygon(poly_xz, g_strat, tiles_trees, overview_trees, seed_id=int(obj.id) & 0xFFFF)
                    gname = t.get("name") or ""
                    if gname and area >= 6000.0:
                        search_index.append([gname[:64], "Park / Garden", 8, int(round(cx)), int(round(cz)), 10.0, int(obj.id)])
            continue

        if is_bldg:
            if len(coords_ll) < 4:
                continue
            pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in coords_ll]
            ring = _simplify_ring_fast(pts_xz)
            if len(ring) < 3:
                continue
            area, cx, cz, bw, bd, ang = _fast_ring_stats(ring)
            if area < 8.0 or area > 400_000.0:
                continue
            typ, h, min_h, lvls, roof_id, skills = _classify_building(t, area, cx, cz)
            name = (
                t.get("name")
                or t.get("name:en")
                or t.get("addr:housename")
                or t.get("building:name")
                or t.get("short_name")
                or t.get("alt_name")
                or part_name_by_way.get(int(obj.id))
                or t.get("operator")
                or ""
            ).strip()
            hn = (t.get("addr:block") or t.get("addr:housenumber") or "").strip()
            st_name = (t.get("addr:street") or "").strip()
            addr = f"{hn} {st_name}".strip()
            b_idx = len(raw_buildings)
            raw_buildings.append(
                {
                    "id": int(obj.id),
                    "is_part": is_part,
                    "ring": ring,
                    "area": area,
                    "cx": cx,
                    "cz": cz,
                    "bw": bw,
                    "bd": bd,
                    "ang": ang,
                    "typ": typ,
                    "h": h,
                    "min_h": min_h,
                    "lvls": lvls,
                    "roof_id": roof_id,
                    "skills": skills,
                    "name": name,
                    "addr": addr,
                    "hn": hn,
                }
            )
            if is_part:
                cell = (int(cx // 80), int(cz // 80))
                part_centroids_by_cell[cell].append((cx, cz, area, b_idx))
            continue

        if is_named_site and len(coords_ll) >= 4:
            pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in coords_ll]
            sxs = [p[0] for p in pts_xz]
            szs = [p[1] for p in pts_xz]
            minx, maxx, minz, maxz = min(sxs), max(sxs), min(szs), max(szs)
            s_area = (maxx - minx) * (maxz - minz)
            sname = (t.get("name") or "").strip()
            if sname and 400.0 <= s_area <= 3_500_000.0:
                sprio = 80 if (am_w in ("hospital", "university", "school", "college", "community_centre", "place_of_worship") or sh_w == "mall") else 55
                site_kind = am_w or sh_w or to_w or (lei_w if lei_w in ("sports_centre", "stadium") else "") or lu
                spoly = sg.Polygon(pts_xz).buffer(0)
                if isinstance(spoly, sg.MultiPolygon):
                    spoly = max(spoly.geoms, key=lambda g: g.area)
                sp_prep = sprep.prep(spoly) if isinstance(spoly, sg.Polygon) and not spoly.is_empty else None
                gx0, gx1 = int(minx // 120), int(maxx // 120)
                gz0, gz1 = int(minz // 120), int(maxz // 120)
                if sp_prep is not None and (gx1 - gx0 + 1) * (gz1 - gz0 + 1) <= 120:
                    for gx_c in range(gx0, gx1 + 1):
                        for gz_c in range(gz0, gz1 + 1):
                            site_polys_by_cell[(gx_c, gz_c)].append((minx, maxx, minz, maxz, sprio, sname[:56], site_kind, sp_prep))
                if s_area >= 12_000.0 and sprio >= 80:
                    overview_labels.append([int(round(0.5 * (minx + maxx))), int(round(0.5 * (minz + maxz))), 28, 3, sname[:48]])
                # Record built-compound sites (schools, hospitals, colleges, civic, worship, malls, small residential)
                # so if OSM lacks building footprints inside (e.g. unmapped schools/campuses), we synthesize them!
                if site_kind in (
                    "school", "university", "college", "hospital", "community_centre", "place_of_worship",
                    "marketplace", "fire_station", "police", "library", "kindergarten", "childcare",
                    "social_facility", "theatre", "arts_centre", "townhall", "courthouse",
                    "mall", "department_store", "hotel", "sports_centre", "stadium",
                    "commercial", "retail", "education", "institutional", "residential",
                ):
                    if isinstance(spoly, sg.Polygon) and 350.0 <= spoly.area <= 250_000.0:
                        s_hn = (t.get("addr:block") or t.get("addr:housenumber") or "").strip()
                        s_st = (t.get("addr:street") or "").strip()
                        s_addr = f"{s_hn} {s_st}".strip()
                        built_compound_sites.append((int(obj.id), site_kind, sname[:64], s_addr[:64], s_hn, (t.get("religion") or "").lower(), spoly))
            continue

        # Real Singapore LTA/HDB covered linkways (`covered=yes` walkways & `amenity=shelter`/`bicycle_parking` ways!)
        if is_covered_walk:
            pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in coords_ll]
            if am_w == "bicycle_parking" and len(pts_xz) >= 3:
                _, bcx, bcz, _, _, bang = _fast_ring_stats(pts_xz)
                raw_street_objs.append((bcx, bcz, 15, 0, int(round(math.degrees(bang))) % 360, ""))
            elif am_w == "shelter" and len(pts_xz) >= 3:
                _, scx, scz, sbw, _, sang = _fast_ring_stats(pts_xz)
                bay_len = max(16, min(48, int(round(max(4.5, min(12.0, sbw)) * 4.0))))
                raw_street_objs.append((scx, scz, 3, bay_len, int(round(math.degrees(sang))) % 360, ""))
            elif len(pts_xz) >= 2:
                ln = sg.LineString(pts_xz)
                if ln.length >= 6.0:
                    bay_step = 11.0
                    d_m = min(5.0, ln.length * 0.5)
                    bays = 0
                    while d_m <= ln.length - 1.5 and bays < 8:
                        p0 = ln.interpolate(max(0.0, d_m - 1.5))
                        p1 = ln.interpolate(min(ln.length, d_m + 1.5))
                        pm = ln.interpolate(d_m)
                        dx, dz = p1.x - p0.x, p1.y - p0.y
                        ang_d = int(round(math.degrees(math.atan2(dz, dx)))) % 360
                        seg_l = min(10.5, max(5.0, ln.length if ln.length < 11.0 else 9.5))
                        raw_street_objs.append((pm.x, pm.y, 3, int(round(seg_l * 4.0)), ang_d, ""))
                        d_m += bay_step
                        bays += 1
            continue

        if hw in ROAD_CLS_MAP:
            rcls = ROAD_CLS_MAP[hw]
            pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in coords_ll]
            step = 1 if len(pts_xz) <= 10 else max(1, len(pts_xz) // 10)
            lpts = pts_xz[::step]
            if lpts[-1] != pts_xz[-1]:
                lpts.append(pts_xz[-1])
            # Index road segment tangent headings in 40m spatial grid so ALL street objects align to real SG roads!
            for si in range(len(lpts) - 1):
                x0, z0 = lpts[si]
                x1, z1 = lpts[si + 1]
                sdx, sdz = x1 - x0, z1 - z0
                if sdx * sdx + sdz * sdz < 9.0:
                    continue
                sang = int(round(math.degrees(math.atan2(sdz, sdx)))) % 360
                smx, smz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
                road_tangents_by_cell[(int(smx // 40), int(smz // 40))].append((smx, smz, sang, rcls))
            if rcls <= 2:
                flat_r = [rcls]
                for px, pz in lpts:
                    flat_r.extend([int(round(px)), int(round(pz))])
                overview_roads.append(flat_r)
                # Singapore "City in a Garden" boulevard Rain Trees + arterial LED streetlamps!
                if rcls in (1, 2) and len(lpts) >= 2:
                    ln = sg.LineString(lpts)
                    if ln.length >= 45.0:
                        d_m = 22.0
                        k_b = 0
                        while d_m < ln.length - 18.0:
                            p0 = ln.interpolate(d_m)
                            p1 = ln.interpolate(min(ln.length, d_m + 2.0))
                            dx, dz = p1.x - p0.x, p1.y - p0.y
                            dl = math.hypot(dx, dz) or 1.0
                            nx, nz = -dz / dl, dx / dl
                            side = 1.0 if (k_b % 2 == 0) else -1.0
                            tx = p0.x + nx * side * 11.5
                            tz = p0.y + nz * side * 11.5
                            gx = int(math.floor(tx / TILE_SIZE_M))
                            gz = int(math.floor(tz / TILE_SIZE_M))
                            ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
                            oz = gz * TILE_SIZE_M + TILE_SIZE_M * 0.5
                            tiles_trees[(gx, gz)].extend([int(round((tx - ox) * 10)), int(round((tz - oz) * 10)), 52, 95, 0])
                            seeded_tree_count += 1
                            # Boulevard tapered LED streetlamp on opposite road verge, outreach arm facing carriageway!
                            lx = p0.x - nx * side * 7.2
                            lz = p0.y - nz * side * 7.2
                            lamp_ang = int(round(math.degrees(math.atan2(dz, dx)))) % 360
                            if side < 0:
                                lamp_ang = (lamp_ang + 180) % 360
                            raw_street_objs.append((lx, lz, 5, 1 if rcls == 1 else 0, lamp_ang, ""))
                            d_m += 48.0
                            k_b += 1

            mx, mz = lpts[len(lpts) // 2]
            gx = int(math.floor(mx / TILE_SIZE_M))
            gz = int(math.floor(mz / TILE_SIZE_M))
            ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
            oz = gz * TILE_SIZE_M + TILE_SIZE_M * 0.5
            flat_tr = [rcls]
            for px, pz in lpts:
                flat_tr.extend([int(round((px - ox) * 10.0)), int(round((pz - oz) * 10.0))])
            tiles_roads[(gx, gz)].append(flat_tr)
            continue

        if rw in ("subway", "light_rail", "rail") and t.get("tunnel") != "yes":
            pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in coords_ll]
            step = max(1, len(pts_xz) // 8)
            lpts = pts_xz[::step]
            if lpts[-1] != pts_xz[-1]:
                lpts.append(pts_xz[-1])
            flat_m: list[int] = []
            for px, pz in lpts:
                flat_m.extend([int(round(px)), int(round(pz))])
            if len(flat_m) >= 4:
                overview_mrt.append(flat_m)
            continue

        if (nat == "water" or ww == "riverbank") and len(coords_ll) >= 4:
            pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in coords_ll]
            ring = _simplify_ring_fast(pts_xz, max_pts=48, min_hop=3.0)
            if len(ring) >= 3:
                area, *_ = _fast_ring_stats(ring)
                if area >= 3_000.0:
                    flat_w: list[int] = []
                    for px, pz in ring:
                        flat_w.extend([int(round(px)), int(round(pz))])
                    water_polys_xz.append(flat_w)

    # [3/5] Recover unmapped Singapore built compounds (schools, hospitals, civic, worship, malls) + deduplicate overlaps!
    print("  [3/5] Recovering missing campus buildings, deduplicating coplanar overlaps & indexing 4 km GPU chunks...")
    existing_bldg_cells: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for rec in raw_buildings:
        existing_bldg_cells[(int(rec["cx"] // 40), int(rec["cz"] // 40))].append((rec["cx"], rec["cz"]))

    synthesized_sites = 0
    synthesized_wings = 0
    for sid, skind, sname, saddr, shn, srel, spoly in built_compound_sites:
        minx, minz, maxx, maxz = spoly.bounds
        sp_prep = sprep.prep(spoly)
        has_bldg = False
        for gx_b in range(int(minx // 40) - 1, int(maxx // 40) + 2):
            for gz_b in range(int(minz // 40) - 1, int(maxz // 40) + 2):
                for bx, bz in existing_bldg_cells.get((gx_b, gz_b), ()):
                    if sp_prep.contains(sg.Point(bx, bz)):
                        has_bldg = True
                        break
                if has_bldg:
                    break
            if has_bldg:
                break
        if has_bldg:
            continue
        wings = _synthesize_compound_buildings(spoly, skind, sname, saddr, shn, srel, base_id=800_000_000 + synthesized_sites * 16)
        if not wings:
            continue
        synthesized_sites += 1
        synthesized_wings += len(wings)
        for wrec in wings:
            raw_buildings.append(wrec)
            existing_bldg_cells[(int(wrec["cx"] // 40), int(wrec["cz"] // 40))].append((wrec["cx"], wrec["cz"]))
        # Add manicured green school field / campus lawn under synthesized MOE school compounds!
        if skind in ("school", "college", "university", "kindergarten"):
            s_ring = _simplify_ring_fast([(float(x), float(z)) for x, z in list(spoly.exterior.coords)[:-1]], max_pts=24, min_hop=2.0)
            if len(s_ring) >= 3:
                sc = spoly.centroid
                tgx, tgz = int(math.floor(sc.x / TILE_SIZE_M)), int(math.floor(sc.y / TILE_SIZE_M))
                tox, toz = tgx * TILE_SIZE_M + TILE_SIZE_M * 0.5, tgz * TILE_SIZE_M + TILE_SIZE_M * 0.5
                flat_sg = [2]
                for px, pz in s_ring:
                    flat_sg.extend([int(round((px - tox) * 10.0)), int(round((pz - toz) * 10.0))])
                tiles_green[(tgx, tgz)].append(flat_sg)
                overview_labels.append([int(round(sc.x)), int(round(sc.y)), 24, 3, sname[:48]])
    # Also recover major named Singapore civic/library/CC/college/hospital nodes with ZERO building within 36m!
    recovered_civic_nodes = 0
    for nid, nx, nz, nkind, nname, naddr, nhn in major_civic_nodes:
        gx_n, gz_n = int(nx // 40), int(nz // 40)
        near_b = False
        for ddx in (-1, 0, 1):
            for ddz in (-1, 0, 1):
                for bx, bz in existing_bldg_cells.get((gx_n + ddx, gz_n + ddz), ()):
                    if (bx - nx) ** 2 + (bz - nz) ** 2 <= 36.0 ** 2:
                        near_b = True
                        break
                if near_b:
                    break
            if near_b:
                break
        if near_b:
            continue
        # Align synthesized civic landmark along nearest road tangent!
        rcx, rcz = int(nx // 40), int(nz // 40)
        best_d2 = 1e12
        ang_rad = 0.0
        for ddx in (-1, 0, 1):
            for ddz in (-1, 0, 1):
                for rmx, rmz, rang, _ in road_tangents_by_cell.get((rcx + ddx, rcz + ddz), ()):
                    d2 = (rmx - nx) ** 2 + (rmz - nz) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        ang_rad = math.radians(rang)
        bw_c, bd_c = (28.0, 18.0) if nkind in ("library", "community_centre", "college", "university", "hospital") else (20.0, 15.0)
        ca_c, sa_c = math.cos(ang_rad), math.sin(ang_rad)
        hw_c, hd_c = bw_c * 0.5, bd_c * 0.5
        c_ring = [
            (nx + lx * ca_c - lz * sa_c, nz + lx * sa_c + lz * ca_c)
            for lx, lz in ((-hw_c, -hd_c), (hw_c, -hd_c), (hw_c, hd_c), (-hw_c, hd_c))
        ]
        lname = nname.lower()
        if nkind == "place_of_worship":
            ctyp = 4 if ("mosque" in lname or "masjid" in lname or "surau" in lname) else (5 if "temple" in lname else 3)
            ch_c, clvls, croof = 13.5, 2, (3 if ctyp == 4 else (4 if ctyp == 5 else 2))
        else:
            ctyp, ch_c, clvls, croof = 8, (16.0 if nkind in ("library", "community_centre", "college", "university", "hospital") else 11.5), 4, 2
        raw_buildings.append(
            {
                "id": 850_000_000 + recovered_civic_nodes,
                "is_part": False,
                "ring": c_ring,
                "area": bw_c * bd_c,
                "cx": nx,
                "cz": nz,
                "bw": bw_c,
                "bd": bd_c,
                "ang": ang_rad,
                "typ": ctyp,
                "h": ch_c,
                "min_h": 0.0,
                "lvls": clvls,
                "roof_id": croof,
                "skills": SKILL_TROPICAL_SUNSHADE | SKILL_CURTAIN_WALL | SKILL_ROOFTOP_TANK_PV,
                "name": nname,
                "addr": naddr,
                "hn": nhn,
            }
        )
        existing_bldg_cells[(gx_n, gz_n)].append((nx, nz))
        overview_labels.append([int(round(nx)), int(round(nz)), int(round(ch_c)) + 6, 3, nname[:48]])
        recovered_civic_nodes += 1

    print(
        f"       Recovered +{rel_building_wings:,} courtyard building relation wings, "
        f"+{synthesized_wings:,} campus wings ({synthesized_sites:,} sites) & +{recovered_civic_nodes:,} orphan civic landmarks!"
    )

    from sgcity.catalog_buildings import BUILDING_META

    # Exact oriented bounding boxes (hx, hz, min_lx, max_lx, min_lz, max_lz, cos_y, sin_y) for all 16 Hero URDFs
    # Suppresses ONLY the real-world landmark shells underneath each Hero URDF without touching neighboring buildings!
    hero_obbs: list[tuple[float, float, float, float, float, float, float, float]] = []
    for _hid, hmeta in BUILDING_META.items():
        hx, hz = lonlat_to_xz(float(hmeta["lon"]), float(hmeta["lat"]))
        sc = float(hmeta.get("map_scale_xz", 1.0))
        hw = 0.5 * float(hmeta["w"]) * sc + 6.0
        hd = 0.5 * float(hmeta["d"]) * sc + 6.0
        min_lx, max_lx = -hw, hw
        if _hid == "marina_bay_sands":
            # MBS SkyPark cantilevers farther toward -X while keeping the MICE Building completely clear along -Z
            min_lx = -175.0
            max_lx = 165.0
            hd = 44.0
        elif _hid == "our_tampines_hub":
            min_lx, max_lx = -112.0, 112.0
            hd = 122.0
        elif _hid == "pinnacle_duxton":
            min_lx, max_lx = -95.0, 95.0
            hd = 38.0
        yaw_rad = math.radians(float(hmeta.get("map_yaw_deg", 0.0)))
        hero_obbs.append((hx, hz, min_lx, max_lx, -hd, hd, math.cos(yaw_rad), math.sin(yaw_rad)))

    # Inject 18 real Gardens by the Bay Supertrees (species=3)
    for st_lon, st_lat, st_h, st_rad in SUPERTREES_LLH:
        sx, sz = lonlat_to_xz(st_lon, st_lat)
        sgx = int(math.floor(sx / TILE_SIZE_M))
        sgz = int(math.floor(sz / TILE_SIZE_M))
        sox = sgx * TILE_SIZE_M + TILE_SIZE_M * 0.5
        soz = sgz * TILE_SIZE_M + TILE_SIZE_M * 0.5
        tiles_trees[(sgx, sgz)].extend(
            [int(round((sx - sox) * 10)), int(round((sz - soz) * 10)), int(round(st_rad * 10)), int(round(st_h * 10)), 3]
        )
        overview_trees.extend([int(round(sx * 0.5)), int(round(sz * 0.5)), int(round(st_rad * 10)), int(round(st_h * 10)), 3])

    CHUNK_SIZE_M = 4000.0
    tiles_buildings: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    chunk_bldgs: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    chunk_max_h: dict[tuple[int, int], float] = defaultdict(lambda: 40.0)
    typ_counts: Counter[str] = Counter()
    suppressed_parents = 0
    inherited_parent_labels = 0
    poi_joined_labels = 0
    site_joined_labels = 0
    labelled_total = 0

    # First pass: mark suppressed coplanar parent shells AND inherit their name/addr onto their tallest child part!
    suppressed_idx: set[int] = set()
    for idx, rec in enumerate(raw_buildings):
        if rec["is_part"]:
            continue
        cx, cz, area = rec["cx"], rec["cz"], rec["area"]
        c0x, c0z = int(cx // 80), int(cz // 80)
        covered = 0.0
        child_indices: list[int] = []
        rad_lim = math.sqrt(area) * 0.85 + 10.0
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for px, pz, parea, pidx in part_centroids_by_cell.get((c0x + dx, c0z + dz), ()):
                    if math.hypot(px - cx, pz - cz) <= rad_lim:
                        covered += parea
                        child_indices.append(pidx)
        if len(child_indices) >= 2 and covered >= area * 0.55:
            suppressed_idx.add(idx)
            suppressed_parents += 1
            if rec["name"] or rec["addr"]:
                # Transfer parent complex name/address onto its tallest/largest building:part child!
                best_child = max(child_indices, key=lambda ci: (raw_buildings[ci]["h"], raw_buildings[ci]["area"]))
                bc = raw_buildings[best_child]
                if rec["name"] and not bc["name"]:
                    bc["name"] = rec["name"]
                    inherited_parent_labels += 1
                if rec["addr"] and not bc["addr"]:
                    bc["addr"] = rec["addr"]
                    bc["hn"] = rec["hn"]
            if rec["name"] and len(rec["name"]) >= 3:
                search_index.append(
                    [rec["name"][:64], rec["addr"][:48], rec["typ"], int(round(cx)), int(round(cz)), round(rec["h"], 1), rec["id"]]
                )

    for idx, rec in enumerate(raw_buildings):
        if idx in suppressed_idx:
            continue
        cx, cz, area = rec["cx"], rec["cz"], rec["area"]

        # Spatial-join interior OSM POI / address nodes onto unlabeled buildings!
        if not rec["name"] or not rec["addr"]:
            p0x, p0z = int(cx // 35), int(cz // 35)
            search_r = max(14.0, min(42.0, math.sqrt(area) * 0.65))
            best_n_prio = -1
            best_n = ""
            best_a = ""
            # Tall towers (> 25m) only accept major building/office/mall/hotel/landmark POIs (prio >= 65),
            # and heritage shophouses that already have a real street address prefer civic/heritage names (prio >= 60)
            # over tiny ground-floor retail/cafe/tattoo/noodle tenants!
            min_poi_prio = 65 if rec["h"] > 25.0 else (60 if (rec["typ"] == 1 and rec["addr"]) else 0)
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for nx, nz, nprio, nname, naddr in poi_nodes_by_cell.get((p0x + dx, p0z + dz), ()):
                        if math.hypot(nx - cx, nz - cz) <= search_r:
                            if nname and nprio >= min_poi_prio and nprio > best_n_prio:
                                best_n_prio = nprio
                                best_n = nname
                            if naddr and not best_a:
                                best_a = naddr
            if best_n and not rec["name"]:
                rec["name"] = best_n
                poi_joined_labels += 1
            if best_a and not rec["addr"]:
                rec["addr"] = best_a
                if not rec["hn"]:
                    rec["hn"] = best_a.split(" ")[0]

        # Exact polygon-containment join of enclosing condo / school / hospital / mall compound onto buildings!
        # Using exact Shapely prepared-polygon containment prevents diagonal school AABBs from leaking onto HDB blocks!
        if not rec["name"] or rec["typ"] in (0, 11):
            sx, sz = int(cx // 120), int(cz // 120)
            best_s_prio = -1
            best_site = ""
            best_skind = ""
            pt_c = sg.Point(cx, cz)
            for minx, maxx, minz, maxz, sprio, sname, skind, sp_prep in site_polys_by_cell.get((sx, sz), ()):
                if minx <= cx <= maxx and minz <= cz <= maxz and sprio > best_s_prio and sp_prep.contains(pt_c):
                    best_s_prio = sprio
                    best_site = sname
                    best_skind = skind
            if best_site and not rec["name"]:
                if rec["hn"] and _HDB_BLK_RE.match(rec["hn"]) and best_skind not in ("school", "college", "university", "hospital"):
                    rec["name"] = f"Blk {rec['hn']} · {best_site}"[:60]
                else:
                    rec["name"] = best_site
                site_joined_labels += 1
            # Upgrade generic building=yes inside schools/colleges/hospitals to full civic_school typology (typ=8)!
            if best_skind in ("school", "college", "university", "hospital", "community_centre") and rec["typ"] in (0, 11):
                rec["typ"] = 8
                rec["skills"] = SKILL_TROPICAL_SUNSHADE | SKILL_CURTAIN_WALL | SKILL_ROOFTOP_TANK_PV

        # Post-join architectural typology refinement from inherited parent / POI / site names
        if rec["name"] and rec["typ"] in (0, 7, 11):
            lname = rec["name"].lower()
            new_typ: int | None = None
            if any(t in lname for t in ("mosque", "masjid", "surau")):
                new_typ = 4
            elif any(t in lname for t in ("temple", "kuil", "vihara")):
                new_typ = 5
            elif any(t in lname for t in ("museum", "gallery", "theatre", "theater", "concert", "esplanade", "raffles hotel", "fullerton", "victoria ", "arts house", "cathedral", "church", "supreme court", "city hall", "chijmes")):
                new_typ = 3
            elif any(t in lname for t in ("tampines hub", "sports hub", "stadium", "swimming", "aquatic", "arena", "library", "community club", "community centre", "hometeamns", "safra", "school", "polytechnic", "university", "college", "institute", "hospital", "polyclinic")):
                new_typ = 8
            elif any(t in lname for t in ("mrt", "lrt", "bus interchange", "terminal")):
                new_typ = 10
            elif any(t in lname for t in ("mall", "plaza", "square", "point", "centre", "center", "complex", "market", "hawker", "food court", "mice", "expo", "convention", "vivocity", "suntec", "jewel")):
                new_typ = 2 if rec["h"] >= 42.0 else 9
            elif "hotel" in lname or ("tower" in lname and rec["h"] >= 38.0):
                new_typ = 2
            if new_typ is not None:
                rec["typ"] = new_typ
                if new_typ == 3:
                    rec["skills"] = SKILL_FIVE_FOOT_WAY | SKILL_LOUVERED_SHUTTERS | SKILL_BRACKETED_CORNICE | SKILL_TERRACOTTA_ROOF
                    rec["roof_id"] = ROOF_IDS["hipped"]
                elif new_typ == 4:
                    rec["roof_id"] = ROOF_IDS["dome"]
                elif new_typ == 5:
                    rec["roof_id"] = ROOF_IDS["pyramidal"]
                elif new_typ in (8, 9):
                    rec["skills"] = SKILL_TROPICAL_SUNSHADE | SKILL_CURTAIN_WALL | SKILL_ROOFTOP_TANK_PV
                elif new_typ == 2:
                    rec["skills"] = SKILL_CURTAIN_WALL | SKILL_ROOFTOP_TANK_PV

        if rec["name"] or rec["addr"]:
            labelled_total += 1
        if rec["name"] and rec["h"] >= 95.0 and len(rec["name"]) >= 3:
            overview_labels.append([int(round(cx)), int(round(cz)), int(round(rec["h"])) + 8, 3, rec["name"][:42]])

        typ = rec["typ"]
        typ_counts[TYPOLOGY_NAMES[typ]] += 1
        gx = int(math.floor(cx / TILE_SIZE_M))
        gz = int(math.floor(cz / TILE_SIZE_M))
        ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
        oz = gz * TILE_SIZE_M + TILE_SIZE_M * 0.5

        # Deterministic micro-height offset (±0.06 m) + 4cm inward party-wall expansion joint -> ZERO wall z-fighting!
        eps_dm = int(round((_det_hash_unit(rec["id"], 97) - 0.5) * 1.2))
        h_dm = max(25, int(round(rec["h"] * 10.0)) + eps_dm)
        m_dm = int(round(rec["min_h"] * 10.0))
        skills = rec["skills"]
        for hx, hz, min_lx, max_lx, min_lz, max_lz, cyaw, syaw in hero_obbs:
            dx_h = cx - hx
            dz_h = cz - hz
            lx = dx_h * cyaw + dz_h * syaw
            lz = -dx_h * syaw + dz_h * cyaw
            if min_lx <= lx <= max_lx and min_lz <= lz <= max_lz:
                skills |= SKILL_HERO_URDF
                break

        ck = (int(math.floor(cx / CHUNK_SIZE_M)), int(math.floor(cz / CHUNK_SIZE_M)))
        chunk_bldgs[ck].append(
            [
                int(round(cx * 0.5)),
                int(round(cz * 0.5)),
                int(round(min(rec["bw"], 600.0))),
                int(round(min(rec["bd"], 600.0))),
                h_dm,
                int(round(math.degrees(rec["ang"]))),
                typ,
                gx,
                gz,
            ]
        )
        if rec["h"] > chunk_max_h[ck]:
            chunk_max_h[ck] = rec["h"]

        inset_ring = _inset_ring_fast(rec["ring"], 0.04)
        q_ring: list[int] = []
        for px, pz in inset_ring:
            q_ring.append(int(round((px - ox) * 10.0)))
            q_ring.append(int(round((pz - oz) * 10.0)))

        t_rec: dict[str, Any] = {
            "i": rec["id"],
            "p": q_ring,
            "h": h_dm,
            "m": m_dm,
            "l": rec["lvls"],
            "t": typ,
            "r": rec["roof_id"],
            "s": skills,
        }
        if rec["name"]:
            t_rec["n"] = rec["name"][:64]
        if rec["addr"]:
            t_rec["a"] = rec["addr"][:64]
        tiles_buildings[(gx, gz)].append(t_rec)

        if rec["name"] and len(rec["name"]) >= 3:
            search_index.append(
                [rec["name"][:64], rec["addr"][:48], typ, int(round(cx)), int(round(cz)), round(rec["h"], 1), rec["id"]]
            )
        elif rec["addr"] and len(rec["addr"]) >= 5 and _HDB_BLK_RE.match(rec["hn"]):
            search_index.append(
                [f"Blk {rec['addr']}"[:64], "", typ, int(round(cx)), int(round(cz)), round(rec["h"], 1), rec["id"]]
            )

    # Sort overview buildings & overview trees into 4 km spatial macro-chunks for O(1) GPU frustum culling!
    chunk_trees: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    for ti in range(0, len(overview_trees), 5):
        tx_2, tz_2, tr_d, th_d, tsp = overview_trees[ti : ti + 5]
        ck = (int(math.floor((tx_2 * 2.0) / CHUNK_SIZE_M)), int(math.floor((tz_2 * 2.0) / CHUNK_SIZE_M)))
        chunk_trees[ck].append([tx_2, tz_2, tr_d, th_d, tsp])

    all_chunks = sorted(set(chunk_bldgs) | set(chunk_trees))
    overview_buildings: list[int] = []
    sorted_overview_trees: list[int] = []
    chunk_index: list[list[int]] = []  # [cx4, cz4, bStart, bCount, tStart, tCount, maxH]
    for ck in all_chunks:
        b_list = chunk_bldgs.get(ck, [])
        t_list = chunk_trees.get(ck, [])
        b_start = len(overview_buildings) // 9
        t_start = len(sorted_overview_trees) // 5
        for row in b_list:
            overview_buildings.extend(row)
        for row in t_list:
            sorted_overview_trees.extend(row)
        chunk_index.append([ck[0], ck[1], b_start, len(b_list), t_start, len(t_list), int(math.ceil(chunk_max_h[ck]))])
    overview_trees = sorted_overview_trees

    # Polygonize Singapore's exact 12 islands from natural=coastline ways
    land_polys_xz: list[list[int]] = []
    if coast_lines_ll:
        merged_coast = sops.linemerge(coast_lines_ll)
        c_geoms = list(merged_coast.geoms) if hasattr(merged_coast, "geoms") else [merged_coast]
        for ln in c_geoms:
            coords = list(ln.coords)
            if len(coords) >= 4:
                if coords[0] != coords[-1] and sg.Point(coords[0]).distance(sg.Point(coords[-1])) < 0.08:
                    coords.append(coords[0])
                if coords[0] == coords[-1]:
                    poly = sg.Polygon(coords).buffer(0)
                    if isinstance(poly, sg.MultiPolygon):
                        poly = max(poly.geoms, key=lambda g: g.area)
                    if isinstance(poly, sg.Polygon) and poly.area > 5e-6 and sg_prep.contains(poly.representative_point()):
                        s = poly.simplify(0.0011, preserve_topology=True)
                        if isinstance(s, sg.Polygon):
                            flat_l: list[int] = []
                            for lon, lat in list(s.exterior.coords)[:-1]:
                                x, z = lonlat_to_xz(lon, lat)
                                flat_l.extend([int(round(x)), int(round(z))])
                            if len(flat_l) >= 6:
                                land_polys_xz.append(flat_l)

    total_bldgs = len(overview_buildings) // 9
    total_trees = sum(len(v) // 5 for v in tiles_trees.values())
    # Align ALL 16 street-object categories along their nearest Singapore road tangent + deduplicate overlaps!
    seen_furn_cell: set[tuple[int, int, int]] = set()
    street_cat_counts: Counter[int] = Counter()
    named_street_count = 0
    for sx, sz, scat, svar, forced_ang, slabel in raw_street_objs:
        # Category-appropriate spatial deduplication so multi-part 3D assemblies never overlap or z-fight
        dedup_m = 22.0 if scat == 5 else (8.0 if scat in (3, 4) else (6.0 if scat in (0, 1, 13) else 3.0))
        dkey = (scat, int(math.floor(sx / dedup_m)), int(math.floor(sz / dedup_m)))
        if dkey in seen_furn_cell:
            continue
        seen_furn_cell.add(dkey)

        ang_deg = forced_ang
        if ang_deg is None:
            rcx, rcz = int(sx // 40), int(sz // 40)
            best_d2 = 1e12
            best_ang = 0
            best_rcls = 5
            for ddx in (-1, 0, 1):
                for ddz in (-1, 0, 1):
                    for rmx, rmz, rang, rcls in road_tangents_by_cell.get((rcx + ddx, rcz + ddz), ()):
                        d2 = (rmx - sx) ** 2 + (rmz - sz) ** 2
                        if d2 < best_d2:
                            best_d2 = d2
                            best_ang = rang
                            best_rcls = rcls
            if best_d2 < 3600.0:
                # ERP gantries span PERPENDICULAR across the carriageway; all other objects run PARALLEL to kerb!
                ang_deg = (best_ang + 90) % 360 if scat == 1 else best_ang
                if scat == 1 and best_rcls <= 1:
                    svar = 56  # 14m expressway ERP gantry span
            else:
                ang_deg = 0

        gx = int(math.floor(sx / TILE_SIZE_M))
        gz = int(math.floor(sz / TILE_SIZE_M))
        ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
        oz = gz * TILE_SIZE_M + TILE_SIZE_M * 0.5
        tiles_street_objs[(gx, gz)].append(
            (int(round((sx - ox) * 10.0)), int(round((sz - oz) * 10.0)), scat, svar, ang_deg % 360, slabel)
        )
        street_cat_counts[scat] += 1
        if slabel:
            named_street_count += 1
            if scat == 1:
                search_index.append([slabel[:64], "LTA ERP Gantry", 10, int(round(sx)), int(round(sz)), 8.0, 900_000_000 + named_street_count])

    print(
        f"       Kept {total_bldgs:,} SG buildings ({labelled_total:,} labelled: +{inherited_parent_labels:,} parent-inherited, "
        f"+{poi_joined_labels:,} POI/addr-joined, +{site_joined_labels:,} campus/estate-joined), "
        f"{len(overview_green):,} green zones, {total_trees:,} 3D trees, "
        f"{sum(street_cat_counts.values()):,} road-aligned street objects ({len(street_cat_counts)}/16 categories, {named_street_count:,} named)!"
    )

    # Deduplicate overview_labels so instant 0-ms map labels stay crisp & compact
    seen_ol: set[tuple[str, int, int]] = set()
    clean_ov_labels: list[list[Any]] = []
    for ol in overview_labels:
        k = (str(ol[4]).lower()[:18], int(ol[0]) // 180, int(ol[1]) // 180)
        if k in seen_ol:
            continue
        seen_ol.add(k)
        clean_ov_labels.append(ol)
    # Sort by kind (MRT -> parks/water -> major landmarks/towers) and cap at 1,800
    clean_ov_labels.sort(key=lambda r: (int(r[3]), -int(r[2]), str(r[4])))
    clean_ov_labels = clean_ov_labels[:1800]

    print("  [4/5] Writing SGT5 binary gzipped 2 km x 2 km spatial tiles (road-aligned 16-category street objects!)...")
    # Remove any old .json.gz tiles so tiles/ stays clean
    for old_f in tiles_dir.glob("*.json.gz"):
        old_f.unlink()
    all_tile_keys = sorted(set(tiles_buildings) | set(tiles_green) | set(tiles_trees))
    tile_index: list[dict[str, Any]] = []
    total_tile_bytes = 0
    for gx, gz_i in all_tile_keys:
        bldgs = tiles_buildings.get((gx, gz_i), [])
        trees = tiles_trees.get((gx, gz_i), [])
        greens = tiles_green.get((gx, gz_i), [])
        if not bldgs and not trees and not greens:
            continue
        ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
        oz = gz_i * TILE_SIZE_M + TILE_SIZE_M * 0.5
        raw_bin = _encode_sgt5_tile(
            gx,
            gz_i,
            ox,
            oz,
            bldgs,
            tiles_roads.get((gx, gz_i), []),
            greens,
            tiles_street_objs.get((gx, gz_i), []),
            trees,
        )
        fname = f"t_{gx}_{gz_i}.sgt.gz"
        gz_bytes = gzip.compress(raw_bin, compresslevel=9)
        (tiles_dir / fname).write_bytes(gz_bytes)
        total_tile_bytes += len(gz_bytes)
        tile_index.append(
            {
                "k": f"{gx},{gz_i}",
                "gx": gx,
                "gz": gz_i,
                "ox": ox,
                "oz": oz,
                "n": len(bldgs),
                "nt": len(trees) // 5,
                "f": f"island/tiles/{fname}",
            }
        )

    print("  [5/5] Writing island overview (v5 + 16-category street objects + instant labels) & search index...")
    overview_payload = {
        "v": 5,
        "origin": {"lat": SG_ORIGIN_LAT, "lon": SG_ORIGIN_LON, "m_lat": M_PER_DEG_LAT, "m_lon": M_PER_DEG_LON},
        "tile_size_m": TILE_SIZE_M,
        "chunk_size_m": CHUNK_SIZE_M,
        "typologies": list(TYPOLOGY_NAMES),
        "regions": SG_REGIONS,
        "counts": {
            "buildings": total_bldgs,
            "courtyard_relation_wings": rel_building_wings,
            "synthesized_campus_sites": synthesized_sites,
            "synthesized_campus_wings": synthesized_wings,
            "labelled_buildings": labelled_total,
            "suppressed_coplanar_parents": suppressed_parents,
            "tiles": len(tile_index),
            "chunks": len(chunk_index),
            "roads_major": len(overview_roads),
            "mrt_segments": len(overview_mrt),
            "street_objects": sum(len(v) for v in tiles_street_objs.values()),
            "street_categories": len(street_cat_counts),
            "street_objects_named": named_street_count,
            "green_zones": len(overview_green),
            "trees_3d": total_trees,
            "overview_labels": len(clean_ov_labels),
            "named_searchable": len(search_index),
            "by_typology": dict(typ_counts),
            "by_street_cat": {str(k): v for k, v in sorted(street_cat_counts.items())},
        },
        "land": land_polys_xz,
        "green": overview_green,
        "water": water_polys_xz,
        "roads": overview_roads,
        "mrt": overview_mrt,
        "labels": clean_ov_labels,
        "tiles": tile_index,
        "chunks": chunk_index,
        "b": overview_buildings,
        "tr": overview_trees,
    }
    ov_bytes = gzip.compress(json.dumps(overview_payload, separators=(",", ":")).encode("utf-8"), compresslevel=9)
    (out / "overview.json.gz").write_bytes(ov_bytes)

    seen_s: set[tuple[str, int, int]] = set()
    clean_search: list[list[Any]] = []
    for item in search_index:
        key = (str(item[0]).lower(), int(item[3]) // 50, int(item[4]) // 50)
        if key in seen_s:
            continue
        seen_s.add(key)
        clean_search.append(item)
    clean_search.sort(key=lambda r: (-float(r[5]), str(r[0])))
    search_bytes = gzip.compress(json.dumps(clean_search, separators=(",", ":")).encode("utf-8"), compresslevel=9)
    (out / "search.json.gz").write_bytes(search_bytes)

    summary = {
        "buildings": total_bldgs,
        "labelled_buildings": labelled_total,
        "inherited_parent_labels": inherited_parent_labels,
        "poi_joined_labels": poi_joined_labels,
        "site_joined_labels": site_joined_labels,
        "overview_labels": len(clean_ov_labels),
        "suppressed_parents": suppressed_parents,
        "land_islands": len(land_polys_xz),
        "green_zones": len(overview_green),
        "trees_3d": total_trees,
        "tiles": len(tile_index),
        "overview_kb": round(len(ov_bytes) / 1024, 1),
        "tiles_mb": round(total_tile_bytes / (1024 * 1024), 2),
        "search_kb": round(len(search_bytes) / 1024, 1),
        "searchable_entries": len(clean_search),
    }
    print(f"  DONE in {time.time() - t0:.1f}s: {json.dumps(summary, indent=2)}")
    return summary
