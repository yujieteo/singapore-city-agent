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


def _extract_green_and_water_multipolygons(
    pbf_path: Path, sg_prep: Any
) -> tuple[list[tuple[int, sg.Polygon, str]], list[tuple[sg.Polygon, str]]]:
    """Extract OSM multipolygon nature reserves/parks AND reservoirs/Marina Bay/rivers in one pass."""
    green_outers: dict[int, tuple[int, str, list[int]]] = {}
    water_outers: dict[int, tuple[str, list[int]]] = {}
    needed_ways: set[int] = set()
    for obj in osmium.FileProcessor(str(pbf_path)).with_filter(osmium.filter.EntityFilter(osmium.osm.RELATION)):
        if obj.tags.get("type") != "multipolygon":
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
        return [], []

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

    return out_green, out_water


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

    if religion == "muslim" or "mosque" in name or "masjid" in name or btype == "mosque":
        typ = 4
    elif religion in ("hindu", "buddhist", "taoist") or "temple" in name or btype == "temple":
        typ = 5
    elif btype in ("train_station", "transportation") or "mrt" in name or "terminal" in name or "interchange" in name:
        typ = 10
    elif btype in ("industrial", "warehouse", "factory", "manufacture", "hangar"):
        typ = 6
    elif btype in ("school", "university", "college", "hospital", "civic", "public", "government", "kindergarten") or amenity in ("school", "university", "hospital", "community_centre"):
        typ = 8
    elif btype in ("house", "detached", "semidetached_house", "bungalow", "villa") or (btype == "terrace" and not in_heritage):
        typ = 7
    elif btype == "shophouse" or (in_heritage and area_m2 < 260 and (levels <= 4 or levels == 0) and btype in ("yes", "commercial", "retail", "terrace", "residential")):
        typ = 1
    elif btype in ("office", "hotel") or (btype == "commercial" and (levels >= 10 or (h_tag and h_tag >= 35))) or (dist_cbd < 1400 and (levels >= 12 or (h_tag and h_tag >= 42))):
        typ = 2
    elif btype in ("retail", "commercial", "supermarket", "kiosk") or shop != "" or "mall" in name or "plaza" in name or "centre" in name:
        typ = 9
    elif btype in ("apartments", "residential", "dormitory") or (
        btype == "yes" and (levels >= 5 or (_HDB_BLK_RE.match(addr_hn) and area_m2 >= 320))
    ):
        typ = 0 if (levels >= 4 or area_m2 >= 340 or "blk" in name or "block" in name or _HDB_BLK_RE.match(addr_hn)) else 7
    elif btype in ("church", "cathedral", "museum", "theatre") or "museum" in name or "gallery" in name or "raffles" in name or "fullerton" in name:
        typ = 3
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


def build_singapore_island_dataset(pbf_path: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Parse ALL of Singapore from `Singapore.osm.pbf` into deduplicated buildings, greenery, trees & tiles."""
    t0 = time.time()
    pbf = Path(pbf_path)
    out = Path(out_dir)
    tiles_dir = out / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    print("  [1/5] Extracting exact Singapore national boundary, multipolygon nature reserves & reservoirs...")
    sg_boundary = _extract_sg_boundary(pbf)
    sg_prep = sprep.prep(sg_boundary)
    b_minlon, b_minlat, b_maxlon, b_maxlat = sg_boundary.bounds
    mp_greens, mp_waters = _extract_green_and_water_multipolygons(pbf, sg_prep)
    print(f"       Boundary + {len(mp_greens)} green reserves + {len(mp_waters)} multipolygon reservoirs/rivers ready in {time.time() - t0:.1f}s.")

    print("  [2/5] Streaming all SG buildings, parts, greenery, trees, coastlines, roads & MRT...")
    # Separate `building` vs `building:part` first so we can cleanly suppress coplanar parent shells!
    raw_buildings: list[dict[str, Any]] = []
    part_centroids_by_cell: dict[tuple[int, int], list[tuple[float, float, float]]] = defaultdict(list)

    tiles_roads: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    tiles_street_objs: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    tiles_green: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    tiles_trees: dict[tuple[int, int], list[int]] = defaultdict(list)

    overview_green: list[list[int]] = []   # [stratum, x0, z0, x1, z1, ...]
    overview_trees: list[int] = []         # flat 5-tuples [x_2m, z_2m, rad_dm, h_dm, species]
    overview_roads: list[list[int]] = []
    overview_mrt: list[list[int]] = []
    coast_lines_ll: list[sg.LineString] = []
    water_polys_xz: list[list[int]] = []
    search_index: list[list[Any]] = []

    STREET_CAT_MAP = {
        "bus_stop": 0, "traffic_signals": 4, "street_lamp": 5, "recycling": 6,
        "waste_basket": 7, "fire_hydrant": 8, "bench": 10, "taxi": 13, "charging_station": 14,
    }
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
            area, *_ = _fast_ring_stats(ring)
            if area >= 2_500.0:
                flat_w: list[int] = []
                for px, pz in ring:
                    flat_w.extend([int(round(px)), int(round(pz))])
                water_polys_xz.append(flat_w)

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

    fp = (
        osmium.FileProcessor(str(pbf))
        .with_locations()
        .with_filter(
            osmium.filter.KeyFilter(
                "building", "building:part", "highway", "railway",
                "natural", "waterway", "amenity", "emergency", "leisure", "landuse",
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

            cat = STREET_CAT_MAP.get(t.get("highway") or "")
            if cat is None:
                cat = STREET_CAT_MAP.get(t.get("amenity") or "")
            if cat is None:
                cat = STREET_CAT_MAP.get(t.get("emergency") or "")
            if cat is None or not sg_prep.contains(sg.Point(lon, lat)):
                continue
            x, z = lonlat_to_xz(lon, lat)
            gx = int(math.floor(x / TILE_SIZE_M))
            gz = int(math.floor(z / TILE_SIZE_M))
            ox = gx * TILE_SIZE_M + TILE_SIZE_M * 0.5
            oz = gz * TILE_SIZE_M + TILE_SIZE_M * 0.5
            tiles_street_objs[(gx, gz)].append([int(round((x - ox) * 10)), int(round((z - oz) * 10)), cat])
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

        if not (is_bldg or nat in ("coastline", "water", "tree_row") or g_strat is not None or hw in ROAD_CLS_MAP or rw in ("subway", "light_rail", "rail") or ww == "riverbank"):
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
            name = t.get("name") or t.get("name:en") or ""
            hn = t.get("addr:housenumber") or ""
            st_name = t.get("addr:street") or ""
            addr = f"{hn} {st_name}".strip()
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
                part_centroids_by_cell[cell].append((cx, cz, area))
            continue

        if hw in ROAD_CLS_MAP:
            rcls = ROAD_CLS_MAP[hw]
            pts_xz = [lonlat_to_xz(lon, lat) for lon, lat in coords_ll]
            step = 1 if len(pts_xz) <= 10 else max(1, len(pts_xz) // 10)
            lpts = pts_xz[::step]
            if lpts[-1] != pts_xz[-1]:
                lpts.append(pts_xz[-1])
            if rcls <= 2:
                flat_r = [rcls]
                for px, pz in lpts:
                    flat_r.extend([int(round(px)), int(round(pz))])
                overview_roads.append(flat_r)
                # Singapore "City in a Garden" boulevard Rain Trees lining primary/expressway verges!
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

    # [3/5] Deduplicate overlapping parent `building` shells + apply -4cm party-wall inset + 4km spatial chunking
    print("  [3/5] Deduplicating coplanar overlaps, insetting party walls & indexing 4 km GPU chunks...")
    from sgcity.catalog_buildings import BUILDING_META

    hero_centers: list[tuple[float, float, float]] = []
    for _hid, hmeta in BUILDING_META.items():
        hx, hz = lonlat_to_xz(float(hmeta["lon"]), float(hmeta["lat"]))
        hero_centers.append((hx, hz, 34.0))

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

    for rec in raw_buildings:
        cx, cz, area = rec["cx"], rec["cz"], rec["area"]
        # If this is a parent `building` (not a `building:part`), check if surveyed parts cover >55% of it
        if not rec["is_part"]:
            c0x, c0z = int(cx // 80), int(cz // 80)
            covered = 0.0
            part_hits = 0
            rad_lim = math.sqrt(area) * 0.85 + 10.0
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for px, pz, parea in part_centroids_by_cell.get((c0x + dx, c0z + dz), ()):
                        if math.hypot(px - cx, pz - cz) <= rad_lim:
                            covered += parea
                            part_hits += 1
            if part_hits >= 2 and covered >= area * 0.55:
                suppressed_parents += 1
                if rec["name"] and len(rec["name"]) >= 3:
                    search_index.append(
                        [rec["name"][:64], rec["addr"][:48], rec["typ"], int(round(cx)), int(round(cz)), round(rec["h"], 1), rec["id"]]
                    )
                continue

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
        for hx, hz, hrad in hero_centers:
            if math.hypot(cx - hx, cz - hz) < hrad:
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
    print(
        f"       Kept {total_bldgs:,} deduplicated SG buildings (suppressed {suppressed_parents:,} coplanar parent shells), "
        f"{len(overview_green):,} major green zones, {total_trees:,} 3D trees ({mapped_trees:,} OSM + {seeded_tree_count:,} canopy/boulevard)!"
    )

    print("  [4/5] Writing gzipped 2 km x 2 km spatial tiles (buildings + greenery + 3D trees + roads + street objects)...")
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
        t_payload = {
            "gx": gx,
            "gz": gz_i,
            "ox": ox,
            "oz": oz,
            "size": TILE_SIZE_M,
            "b": bldgs,
            "r": tiles_roads.get((gx, gz_i), []),
            "f": tiles_street_objs.get((gx, gz_i), []),
            "g": greens,
            "tr": trees,
        }
        fname = f"t_{gx}_{gz_i}.json.gz"
        gz_bytes = gzip.compress(json.dumps(t_payload, separators=(",", ":")).encode("utf-8"), compresslevel=9)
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

    print("  [5/5] Writing island overview & search index...")
    overview_payload = {
        "v": 3,
        "origin": {"lat": SG_ORIGIN_LAT, "lon": SG_ORIGIN_LON, "m_lat": M_PER_DEG_LAT, "m_lon": M_PER_DEG_LON},
        "tile_size_m": TILE_SIZE_M,
        "chunk_size_m": CHUNK_SIZE_M,
        "typologies": list(TYPOLOGY_NAMES),
        "regions": SG_REGIONS,
        "counts": {
            "buildings": total_bldgs,
            "suppressed_coplanar_parents": suppressed_parents,
            "tiles": len(tile_index),
            "chunks": len(chunk_index),
            "roads_major": len(overview_roads),
            "mrt_segments": len(overview_mrt),
            "street_objects": sum(len(v) for v in tiles_street_objs.values()),
            "green_zones": len(overview_green),
            "trees_3d": total_trees,
            "named_searchable": len(search_index),
            "by_typology": dict(typ_counts),
        },
        "land": land_polys_xz,
        "green": overview_green,
        "water": water_polys_xz,
        "roads": overview_roads,
        "mrt": overview_mrt,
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
