"""Multi-modal Singapore data retrieval and coarse L0-L2 grounding (Sec. 3.1 & A.1-A.2).

Queries:
  1. OpenStreetMap Overpass API for building footprints, building:part sub-polygons,
     height/levels/roof tags, road graphs, and street-furniture nodes.
  2. OneMap Singapore public API for postal/building/planning-area metadata.
  3. Optional Google Gemini Search & Maps Grounding for architectural facts and
     coarse spec.json revision.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx
import shapely.geometry as sg

from bsdk_v4.spec import BuildingSpec, MassZone, SiteSpec, StoreyBand, normalize_footprint_lonlat

OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
ONEMAP_SEARCH_URL = "https://www.onemap.gov.sg/api/common/elastic/search"


@dataclass
class MultiModalEvidence:
    """E(x) = { P_osm, {(I_k, pi_k)}, I_aerial, F_web } (Eq. 1)."""

    lat: float
    lon: float
    osm_id: str
    name: str
    district: str
    address: str
    footprint_lonlat: list[tuple[float, float]]
    osm_tags: dict[str, str] = field(default_factory=dict)
    osm_parts: list[dict[str, Any]] = field(default_factory=list)
    street_views: list[dict[str, Any]] = field(default_factory=list)
    aerial_image: str | None = None
    web_facts: dict[str, Any] = field(default_factory=dict)


def _overpass_query(query: str, timeout: float = 30.0) -> dict[str, Any]:
    last_err: Exception | None = None
    for endpoint in OVERPASS_ENDPOINTS:
        try:
            resp = httpx.post(
                endpoint,
                data={"data": query},
                headers={"User-Agent": "singapore-city-agent/0.1 (https://github.com/yujieteo/singapore-city-agent)"},
                timeout=timeout,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All Overpass endpoints failed: {last_err}")


def _extract_way_ring(element: dict[str, Any]) -> list[tuple[float, float]]:
    geom = element.get("geometry") or []
    return [(float(p["lon"]), float(p["lat"])) for p in geom]


def fetch_osm_building(lat: float, lon: float, *, radius_m: float = 65.0) -> MultiModalEvidence:
    """Fetch the nearest real OpenStreetMap building footprint and its building:part polygons."""
    query = f"""
    [out:json][timeout:25];
    (
      way["building"](around:{radius_m},{lat},{lon});
      way["building:part"](around:{radius_m},{lat},{lon});
    );
    out tags geom;
    """
    data = _overpass_query(query)
    elements = data.get("elements", [])
    buildings = [e for e in elements if "building" in e.get("tags", {}) and len(e.get("geometry", [])) >= 4]
    parts = [e for e in elements if "building:part" in e.get("tags", {}) and len(e.get("geometry", [])) >= 4]

    if not buildings:
        raise ValueError(f"No OSM building found within {radius_m}m of ({lat}, {lon})")

    # Pick building containing (lon, lat) or nearest centroid
    target_pt = sg.Point(lon, lat)

    def _dist(el: dict[str, Any]) -> tuple[int, float]:
        ring = _extract_way_ring(el)
        poly = sg.Polygon(ring)
        if not poly.is_valid:
            poly = poly.buffer(0)
        contains = 0 if poly.contains(target_pt) else 1
        return (contains, float(poly.distance(target_pt)))

    best = min(buildings, key=_dist)
    best_ring = _extract_way_ring(best)
    best_poly = sg.Polygon(best_ring).buffer(0)
    tags = dict(best.get("tags", {}))

    # Collect overlapping building:part elements
    matched_parts: list[dict[str, Any]] = []
    for p in parts:
        pring = _extract_way_ring(p)
        ppoly = sg.Polygon(pring).buffer(0)
        if ppoly.area > 0 and best_poly.intersection(ppoly).area > 0.25 * ppoly.area:
            matched_parts.append({"osm_id": f"way/{p['id']}", "ring": pring, "tags": dict(p.get("tags", {}))})

    name = tags.get("name") or tags.get("name:en") or f"SG Building {best['id']}"
    addr_parts = [tags.get("addr:housenumber", ""), tags.get("addr:street", "")]
    address = " ".join(a for a in addr_parts if a).strip() or "Singapore"

    return MultiModalEvidence(
        lat=lat,
        lon=lon,
        osm_id=f"way/{best['id']}",
        name=name,
        district=tags.get("addr:suburb") or tags.get("addr:district") or "Singapore",
        address=address,
        footprint_lonlat=best_ring,
        osm_tags=tags,
        osm_parts=matched_parts,
    )


def fetch_onemap_context(query: str) -> dict[str, Any]:
    """Query public OneMap Singapore search endpoint for building address & postal metadata."""
    try:
        resp = httpx.get(
            ONEMAP_SEARCH_URL,
            params={"searchVal": query, "returnGeom": "Y", "getAddrDetails": "Y", "pageNum": "1"},
            timeout=10.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results") or []
        return results[0] if results else {}
    except Exception:
        return {}


def _parse_float_tag(tags: dict[str, str], key: str) -> float | None:
    raw = tags.get(key)
    if not raw:
        return None
    cleaned = raw.lower().replace("m", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_int_tag(tags: dict[str, str], key: str) -> int | None:
    raw = tags.get(key)
    if not raw:
        return None
    try:
        return int(round(float(raw.strip())))
    except ValueError:
        return None


def draft_spec_from_evidence(
    evidence: MultiModalEvidence,
    *,
    building_id: str | None = None,
    default_storey_height: float = 3.4,
) -> BuildingSpec:
    """Deterministically compile raw OSM evidence into coarse L0-L2 spec.json (Sec. A.2).

    Every surveyed building:part becomes a mass zone; unmapped footprint area becomes a
    fill zone at the building's default height; levels determine storey bands.
    """
    coords_m, lat0, lon0 = normalize_footprint_lonlat(evidence.footprint_lonlat, evidence.lat, evidence.lon)
    tags = evidence.osm_tags
    levels = _parse_int_tag(tags, "building:levels") or 4
    height = _parse_float_tag(tags, "height") or round(levels * default_storey_height, 2)
    roof_shape = tags.get("roof:shape", "flat")
    roof_h = _parse_float_tag(tags, "roof:height") or (2.4 if roof_shape in ("gabled", "hipped", "dome") else 0.0)
    btype = tags.get("building", "yes")

    bid = building_id or "".join(c if c.isalnum() else "_" for c in evidence.name.lower()).strip("_")
    site = SiteSpec(
        building_id=bid,
        name=evidence.name,
        district=evidence.district,
        address=evidence.address,
        lat=round(lat0, 6),
        lon=round(lon0, 6),
        footprint=coords_m,
        osm_id=evidence.osm_id,
        building_type=btype,
        tags=tags,
    )

    zones: list[MassZone] = []
    bands: list[StoreyBand] = []

    if evidence.osm_parts:
        for idx, p in enumerate(evidence.osm_parts):
            pcoords, _, _ = normalize_footprint_lonlat(p["ring"], lat0, lon0)
            ptags = p["tags"]
            z_min = _parse_float_tag(ptags, "min_height") or 0.0
            p_levels = _parse_int_tag(ptags, "building:levels") or max(1, levels)
            z_max = _parse_float_tag(ptags, "height") or max(z_min + 3.2, round(p_levels * default_storey_height, 2))
            z_name = f"part_{idx}"
            zones.append(
                MassZone(
                    name=z_name,
                    polygon=pcoords,
                    z_min=z_min,
                    z_max=z_max,
                    role="main" if idx == 0 else "wing",
                    roof_shape=ptags.get("roof:shape", roof_shape),
                    roof_height=_parse_float_tag(ptags, "roof:height") or 0.0,
                    surveyed=True,
                )
            )
            n_st = max(1, int(round((z_max - z_min) / default_storey_height)))
            st_h = round((z_max - z_min) / n_st, 3)
            bands.append(StoreyBand(role="shaft", count=n_st, height=st_h, zone=z_name, z_start=z_min))
    else:
        zones.append(
            MassZone(
                name="main",
                polygon=coords_m,
                z_min=0.0,
                z_max=height,
                role="main",
                roof_shape=roof_shape,
                roof_height=roof_h,
                surveyed=True,
            )
        )
        # Partition levels into base / shaft / crown bands
        if levels == 1:
            bands.append(StoreyBand(role="base", count=1, height=round(height, 3), zone="main"))
        elif levels <= 3:
            ground_h = round(min(4.6, height * 0.40), 3)
            rem_n = levels - 1
            rem_h = round((height - ground_h) / rem_n, 3)
            bands.append(StoreyBand(role="base", count=1, height=ground_h, zone="main"))
            bands.append(StoreyBand(role="shaft", count=rem_n, height=rem_h, zone="main"))
        else:
            ground_h = round(min(5.0, max(3.6, height / levels * 1.25)), 3)
            crown_n = 1 if levels < 8 else 2
            shaft_n = max(1, levels - 1 - crown_n)
            rem_h = (height - ground_h) / (shaft_n + crown_n)
            bands.append(StoreyBand(role="base", count=1, height=ground_h, zone="main"))
            bands.append(StoreyBand(role="shaft", count=shaft_n, height=round(rem_h, 3), zone="main"))
            bands.append(StoreyBand(role="crown", count=crown_n, height=round(rem_h, 3), zone="main"))

    return BuildingSpec(
        site=site,
        zones=zones,
        bands=bands,
        evidence_summary=f"OSM {evidence.osm_id} ({evidence.name}, {evidence.district}): {levels} levels, ~{height:.1f}m.",
        source="osm+onemap",
    )


def fetch_osm_district(south: float, west: float, north: float, east: float) -> dict[str, Any]:
    """Fetch buildings, roads, and street-furniture nodes in a Singapore bbox from Overpass."""
    query = f"""
    [out:json][timeout:30];
    (
      way["building"]({south},{west},{north},{east});
      way["highway"]({south},{west},{north},{east});
      node["highway"~"bus_stop|street_lamp|traffic_signals|crossing"]({south},{west},{north},{east});
      node["amenity"~"bench|waste_basket|recycling|vending_machine|charging_station|taxi"]({south},{west},{north},{east});
      node["emergency"="fire_hydrant"]({south},{west},{north},{east});
      node["barrier"="bollard"]({south},{west},{north},{east});
    );
    out tags geom;
    """
    return _overpass_query(query, timeout=35.0)


def revise_spec_with_gemini(
    draft: BuildingSpec,
    evidence: MultiModalEvidence,
    *,
    model: str = "gemini-4-hydrogen",
) -> BuildingSpec:
    """Revise coarse spec.json using Gemini with Google Search + Maps grounding (Sec. A.2).

    Enforces the two survey-protection rules:
      1. Never delete or move a surveyed zone.
      2. Accept the revision only if it leaves <= the draft's consistency issues.
    """
    from google import genai

    client = genai.Client()
    prompt = (
        "You are an architectural grounding agent for Singapore buildings.\n"
        f"Building: {evidence.name} at ({evidence.lat}, {evidence.lon}), address: {evidence.address}.\n"
        "Use Google Search to verify true total height (m), storey count, podium/tower setbacks, "
        "roof shape, and facade materials. Return ONLY a JSON object with keys:\n"
        '{"summary": str, "appearance": str, "total_height_m": float, "storeys": int, '
        '"roof_shape": str, "revision_note": str}.'
    )
    interaction = client.interactions.create(
        model=model,
        input=prompt,
        tools=[{"type": "google_search"}],
        generation_config={"thinking_level": "medium"},
    )
    text = (interaction.output_text or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return draft
    facts = json.loads(text[start : end + 1])

    revised = BuildingSpec.from_dict(draft.to_dict())
    revised.evidence_summary = str(facts.get("summary") or revised.evidence_summary)
    revised.appearance_notes = str(facts.get("appearance") or revised.appearance_notes)
    note = str(facts.get("revision_note") or "Gemini web-grounded spec check")
    revised.revision_notes.append(note)

    # Apply conservative height/storey revision only to single-zone unsplitted drafts
    new_h = facts.get("total_height_m")
    new_st = facts.get("storeys")
    if len(revised.zones) == 1 and isinstance(new_h, (int, float)) and isinstance(new_st, int) and new_st >= 1:
        if 3.0 <= float(new_h) <= 320.0:
            revised.zones[0].z_max = round(float(new_h), 2)
            revised.zones[0].roof_shape = str(facts.get("roof_shape") or revised.zones[0].roof_shape)
            st_h = round(float(new_h) / new_st, 3)
            if 2.2 <= st_h <= 12.0:
                revised.bands = [StoreyBand(role="shaft", count=new_st, height=st_h, zone=revised.zones[0].name)]

    # Survey protection rule #2: accept only if issues do not worsen
    if len(revised.check()) <= len(draft.check()):
        return revised
    return draft
