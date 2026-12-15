"""Catalog of 16 real OSM-grounded Singapore buildings + 2 assembled districts + 3-tier comparisons.

Generates standalone `spec.json` and `building.py` files inside `buildings/<id>/` so every
building is compiled through the strict 6-step BuildingCompiler and exported to both URDF+OBJ
and compact WebGL skinned-mesh bundles.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bsdk_v4.spec import BuildingSpec, MassZone, SiteSpec, StoreyBand, save_spec


def _rect(w: float, d: float) -> list[list[float]]:
    hw, hd = round(w * 0.5, 3), round(d * 0.5, 3)
    return [[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd]]


def _rect_shifted(w: float, d: float, cx: float, cy: float) -> list[list[float]]:
    hw, hd = w * 0.5, d * 0.5
    return [
        [round(cx - hw, 3), round(cy - hd, 3)],
        [round(cx + hw, 3), round(cy - hd, 3)],
        [round(cx + hw, 3), round(cy + hd, 3)],
        [round(cx - hw, 3), round(cy + hd, 3)],
    ]


# Metadata & architectural briefs for all 16 real Singapore buildings
BUILDING_META: dict[str, dict[str, Any]] = {
    "chinatown_shophouse": {
        "name": "Pagoda Street Heritage Shophouse",
        "district": "Chinatown",
        "typology": "Heritage Shophouse",
        "address": "42 Pagoda Street, Singapore 059201",
        "lat": 1.2837,
        "lon": 103.8442,
        "osm_id": "way/172769460",
        "summary": "3-storey Late-style Chinatown shophouse with ground-floor five-foot way (kaki lima), pintu pagar swing doors, 3-bay louvered timber shutters with semicircular fanlights, bracketed cornice, and pitched clay-tile roof with ventilated jack roof.",
        "w": 6.4,
        "d": 15.6,
        "height": 11.4,
    },
    "joo_chiat_shophouse": {
        "name": "Koon Seng Road Peranakan Terrace",
        "district": "Joo Chiat / Katong",
        "typology": "Heritage Shophouse",
        "address": "18–22 Koon Seng Road, Singapore 426968",
        "lat": 1.3106,
        "lon": 103.9024,
        "osm_id": "way/310640058",
        "summary": "Row of three colourful Peranakan shophouses in ochre, dusty pink, and mint plaster featuring glazed ceramic tile dados, continuous five-foot way arcades, 18 operable louvered shutters, classical pilasters, and pitched terracotta roofs.",
        "w": 16.8,
        "d": 13.8,
        "height": 11.2,
    },
    "raffles_hotel": {
        "name": "Raffles Hotel Singapore",
        "district": "Civic District",
        "typology": "Colonial Heritage",
        "address": "1 Beach Road, Singapore 189673",
        "lat": 1.2949,
        "lon": 103.8545,
        "osm_id": "way/254815992",
        "summary": "Grand 3-storey Neo-Renaissance white colonial palace with cast-iron porte-cochère, two-tier arched veranda colonnades with turned balusters, green louvered shutters, bracketed cornices, and pitched terracotta roofs.",
        "w": 36.0,
        "d": 18.0,
        "height": 14.8,
    },
    "national_gallery": {
        "name": "National Gallery Singapore (Former Supreme Court)",
        "district": "Civic District",
        "typology": "Colonial Heritage",
        "address": "1 St Andrew's Road, Singapore 178957",
        "lat": 1.2902,
        "lon": 103.8515,
        "osm_id": "way/46595597",
        "summary": "Monumental Neoclassical civic landmark with 8-column Corinthian portico, sculpted pediment tympanum, rusticated granite base, colonnaded wings, and ribbed copper-patina rotunda dome crowned by a cupola lantern.",
        "w": 42.0,
        "d": 26.0,
        "height": 22.0,
    },
    "victoria_theatre": {
        "name": "Victoria Theatre & Concert Hall",
        "district": "Civic District",
        "typology": "Colonial Heritage",
        "address": "9 Empress Place, Singapore 179556",
        "lat": 1.2882,
        "lon": 103.8516,
        "osm_id": "way/46595390",
        "summary": "Twin Palladian white colonial halls bridged by a 54-metre central square clock tower featuring four illuminated clock dials, open arched belfry, copper-patina dome, pedimented porticos, and operable timber doors.",
        "w": 38.0,
        "d": 18.5,
        "height": 34.0,
    },
    "fullerton_hotel": {
        "name": "The Fullerton Hotel Singapore",
        "district": "Marina Bay",
        "typology": "Colonial Heritage",
        "address": "1 Fullerton Square, Singapore 049178",
        "lat": 1.2862,
        "lon": 103.8530,
        "osm_id": "way/46595395",
        "summary": "Neoclassical Palladian landmark wrapped in giant-order fluted Doric colonnades above a rusticated granite arcade base, topped by a bold bracketed cornice, rooftop balustrade, and pedimented riverfront portico.",
        "w": 40.0,
        "d": 24.0,
        "height": 26.5,
    },
    "marina_bay_sands": {
        "name": "Marina Bay Sands",
        "district": "Marina Bay",
        "typology": "Marina Bay Icon",
        "address": "10 Bayfront Avenue, Singapore 018956",
        "lat": 1.2834,
        "lon": 103.8607,
        "osm_id": "way/116800998",
        "summary": "Three sweeping sloped twin-leg hotel towers clad in glazed curtain walls and vertical solar fins, unified at the crown by the cantilevered boat-shaped Sands SkyPark deck with infinity pool and observation bow.",
        "w": 62.0,
        "d": 22.0,
        "height": 58.0,
    },
    "artscience_museum": {
        "name": "ArtScience Museum",
        "district": "Marina Bay",
        "typology": "Marina Bay Icon",
        "address": "6 Bayfront Avenue, Singapore 018974",
        "lat": 1.2863,
        "lon": 103.8593,
        "osm_id": "way/827855854",
        "summary": "Ten-petal lotus-inspired museum radiating asymmetrically upward from a circular water-lily reflecting pond plinth, with sculpted white curved gallery fingers, angled skylight tips, and operable glass entry doors.",
        "w": 32.0,
        "d": 32.0,
        "height": 24.0,
    },
    "esplanade": {
        "name": "Esplanade – Theatres on the Bay",
        "district": "Marina Bay",
        "typology": "Marina Bay Icon",
        "address": "1 Esplanade Drive, Singapore 038981",
        "lat": 1.2898,
        "lon": 103.8558,
        "osm_id": "way/97582570",
        "summary": "Twin iconic rounded geodesic theatre domes clad in faceted triangular aluminium sun-shading spikes over tinted blue glass shells and a waterfront foyer podium.",
        "w": 44.0,
        "d": 24.0,
        "height": 21.0,
    },
    "ocbc_centre": {
        "name": "OCBC Centre",
        "district": "Downtown Core",
        "typology": "CBD Tower",
        "address": "65 Chulia Street, Singapore 049513",
        "lat": 1.2852,
        "lon": 103.8492,
        "osm_id": "way/171999325",
        "summary": "I.M. Pei's 52-storey Brutalist 'Calculator Building' with twin semicircular concrete structural end-cores suspending three cantilevered office mega-blocks separated by recessed structural transfer sky-gaps.",
        "w": 32.0,
        "d": 15.0,
        "height": 54.0,
    },
    "sultan_mosque": {
        "name": "Masjid Sultan",
        "district": "Kampong Gelam",
        "typology": "Cultural Landmark",
        "address": "3 Muscat Street, Singapore 198833",
        "lat": 1.3023,
        "lon": 103.8590,
        "osm_id": "way/155990076",
        "summary": "Indo-Saracenic Kampong Gelam sanctuary crowned by twin monumental golden onion domes on ringed drums, four corner minarets with balconies and cupolas, pointed arches, crenelated parapets, and operable timber sanctuary doors.",
        "w": 30.0,
        "d": 22.0,
        "height": 18.0,
    },
    "sri_mariamman": {
        "name": "Sri Mariamman Temple",
        "district": "Chinatown",
        "typology": "Cultural Landmark",
        "address": "244 South Bridge Road, Singapore 058793",
        "lat": 1.2827,
        "lon": 103.8452,
        "osm_id": "way/300380459",
        "summary": "Singapore's oldest Hindu temple featuring its six-tiered polychrome Dravidian gopuram tower topped by a barrel-vaulted roof and five golden kalasam finials, colonnaded compound wall, mandapa hall, and carved timber gates.",
        "w": 22.0,
        "d": 30.0,
        "height": 18.5,
    },
    "peoples_park_complex": {
        "name": "People's Park Complex",
        "district": "Chinatown",
        "typology": "Brutalist Modernist",
        "address": "1 Park Road, Singapore 059108",
        "lat": 1.2842,
        "lon": 103.8424,
        "osm_id": "way/44414589",
        "summary": "Iconic ochre-yellow and green Brutalist mixed-use megastructure combining a wide 4-storey bustling podium and skylight atrium with a slender 20-storey residential slab, external lift cores, deep sunshades, and rooftop water tanks.",
        "w": 38.0,
        "d": 24.0,
        "height": 46.0,
    },
    "pinnacle_duxton": {
        "name": "The Pinnacle@Duxton",
        "district": "Tanjong Pagar / Duxton",
        "typology": "HDB Heartland",
        "address": "1A–1G Cantonment Road, Singapore 085101",
        "lat": 1.2768,
        "lon": 103.8414,
        "osm_id": "way/97585684",
        "summary": "Landmark high-rise HDB public housing estate featuring linked slender towers with deep rhythmic bay-window grids, recessed balconies, and two dramatic cantilevered landscaped skybridges at mid-height and roof crown.",
        "w": 46.0,
        "d": 14.0,
        "height": 54.0,
    },
    "tampines_hdb_slab": {
        "name": "Blk 201A Tampines St 21 (HDB Slab Block)",
        "district": "Tampines",
        "typology": "HDB Heartland",
        "address": "201A Tampines Street 21, Singapore 521201",
        "lat": 1.3531,
        "lon": 103.9532,
        "osm_id": "way/76185179",
        "summary": "Classic 12-storey Tampines HDB slab block with an open ground-floor void deck, pilotis columns, operable sliding lift doors, stacked common access corridors with terracotta and blue bands, tropical sunshades, rear AC ledges, and rooftop water tanks with SolarNova PV panels.",
        "w": 34.0,
        "d": 12.6,
        "height": 37.6,
    },
    "our_tampines_hub": {
        "name": "Our Tampines Hub",
        "district": "Tampines",
        "typology": "HDB Heartland",
        "address": "1 Tampines Walk, Singapore 528523",
        "lat": 1.3531,
        "lon": 103.9403,
        "osm_id": "way/231670457",
        "summary": "Singapore's flagship integrated community hub featuring terraced landscaped sky-podiums, a grand shaded Festive Plaza entrance, vertical timber-and-aluminium tropical louvre screens, glazed library wing, and rooftop stadium canopy.",
        "w": 44.0,
        "d": 32.0,
        "height": 22.0,
    },
}


def make_spec(bid: str) -> BuildingSpec:
    m = BUILDING_META[bid]
    w, d = m["w"], m["d"]
    fp = _rect(w, d)

    if bid == "chinatown_shophouse":
        zones = [MassZone("main", fp, 0.0, 11.4, role="main", roof_shape="gabled", roof_height=2.6)]
        bands = [
            StoreyBand("base", 1, 4.2, "main"),
            StoreyBand("shaft", 1, 3.6, "main"),
            StoreyBand("crown", 1, 3.6, "main"),
        ]
    elif bid == "joo_chiat_shophouse":
        uw = w / 3.0
        zones = [
            MassZone("unit_left", _rect_shifted(uw, d, -uw, 0.0), 0.0, 11.2, role="main", roof_shape="gabled", roof_height=2.5),
            MassZone("unit_mid", _rect_shifted(uw, d, 0.0, 0.0), 0.0, 11.2, role="main", roof_shape="gabled", roof_height=2.5),
            MassZone("unit_right", _rect_shifted(uw, d, uw, 0.0), 0.0, 11.2, role="main", roof_shape="gabled", roof_height=2.5),
        ]
        bands = []
        for zn in ("unit_left", "unit_mid", "unit_right"):
            bands.extend([
                StoreyBand("base", 1, 4.0, zn),
                StoreyBand("shaft", 1, 3.6, zn),
                StoreyBand("crown", 1, 3.6, zn),
            ])
    elif bid == "raffles_hotel":
        zones = [
            MassZone("main", fp, 0.0, 14.4, role="main", roof_shape="hipped", roof_height=3.0),
        ]
        bands = [
            StoreyBand("base", 1, 5.2, "main"),
            StoreyBand("shaft", 1, 4.6, "main"),
            StoreyBand("crown", 1, 4.6, "main"),
        ]
    elif bid == "national_gallery":
        zones = [
            MassZone("main", fp, 0.0, 19.6, role="main", roof_shape="dome", roof_height=10.5),
        ]
        bands = [
            StoreyBand("base", 1, 5.6, "main"),
            StoreyBand("shaft", 2, 4.8, "main"),
            StoreyBand("crown", 1, 4.4, "main"),
        ]
    elif bid == "victoria_theatre":
        zones = [
            MassZone("west_hall", _rect_shifted(15.0, d, -11.5, 0.0), 0.0, 15.6, role="wing", roof_shape="gabled", roof_height=3.0),
            MassZone("east_hall", _rect_shifted(15.0, d, 11.5, 0.0), 0.0, 15.6, role="wing", roof_shape="gabled", roof_height=3.0),
            MassZone("clock_tower", _rect_shifted(8.0, 8.0, 0.0, -2.5), 0.0, 32.0, role="tower", roof_shape="dome", roof_height=6.5),
        ]
        bands = [
            StoreyBand("base", 1, 5.2, "west_hall"),
            StoreyBand("shaft", 2, 5.2, "west_hall"),
            StoreyBand("base", 1, 5.2, "east_hall"),
            StoreyBand("shaft", 2, 5.2, "east_hall"),
            StoreyBand("base", 1, 5.2, "clock_tower"),
            StoreyBand("shaft", 5, 4.4, "clock_tower"),
            StoreyBand("crown", 1, 4.8, "clock_tower"),
        ]
    elif bid == "fullerton_hotel":
        zones = [MassZone("main", fp, 0.0, 26.4, role="main", roof_shape="flat", roof_height=2.0)]
        bands = [
            StoreyBand("base", 1, 5.4, "main"),
            StoreyBand("shaft", 4, 4.2, "main"),
            StoreyBand("crown", 1, 4.2, "main"),
        ]
    elif bid == "marina_bay_sands":
        zones = [
            MassZone("podium", fp, 0.0, 8.0, role="podium"),
            MassZone("tower_1", _rect_shifted(11.0, 15.0, -21.0, 0.0), 8.0, 52.0, role="tower"),
            MassZone("tower_2", _rect_shifted(11.0, 15.0, 0.0, 0.0), 8.0, 52.0, role="tower"),
            MassZone("tower_3", _rect_shifted(11.0, 15.0, 21.0, 0.0), 8.0, 52.0, role="tower"),
        ]
        bands = [
            StoreyBand("podium", 2, 4.0, "podium"),
            StoreyBand("shaft", 11, 4.0, "tower_1", z_start=8.0),
            StoreyBand("shaft", 11, 4.0, "tower_2", z_start=8.0),
            StoreyBand("shaft", 11, 4.0, "tower_3", z_start=8.0),
        ]
    elif bid == "artscience_museum":
        zones = [MassZone("main", _rect(14.0, 14.0), 0.0, 12.0, role="main", roof_shape="curved", roof_height=12.0)]
        bands = [
            StoreyBand("base", 1, 4.5, "main"),
            StoreyBand("shaft", 2, 3.75, "main"),
        ]
    elif bid == "esplanade":
        zones = [MassZone("main", fp, 0.0, 9.6, role="podium", roof_shape="dome", roof_height=11.5)]
        bands = [
            StoreyBand("base", 1, 5.0, "main"),
            StoreyBand("shaft", 1, 4.6, "main"),
        ]
    elif bid == "ocbc_centre":
        zones = [
            MassZone("podium", fp, 0.0, 7.6, role="podium"),
            MassZone("block_1", _rect(26.0, 13.0), 9.6, 22.8, role="tower"),
            MassZone("block_2", _rect(26.0, 13.0), 25.2, 38.4, role="tower"),
            MassZone("block_3", _rect(26.0, 13.0), 40.8, 54.0, role="tower"),
        ]
        bands = [
            StoreyBand("base", 2, 3.8, "podium"),
            StoreyBand("shaft", 4, 3.3, "block_1", z_start=9.6),
            StoreyBand("shaft", 4, 3.3, "block_2", z_start=25.2),
            StoreyBand("crown", 4, 3.3, "block_3", z_start=40.8),
        ]
    elif bid == "sultan_mosque":
        zones = [MassZone("main", fp, 0.0, 13.6, role="main", roof_shape="dome", roof_height=11.0)]
        bands = [
            StoreyBand("base", 1, 5.2, "main"),
            StoreyBand("shaft", 2, 4.2, "main"),
        ]
    elif bid == "sri_mariamman":
        zones = [
            MassZone("sanctum", _rect_shifted(18.0, 22.0, 0.0, 2.0), 0.0, 8.8, role="main"),
            MassZone("gopuram_base", _rect_shifted(8.6, 5.6, 0.0, -11.5), 0.0, 10.0, role="tower"),
        ]
        bands = [
            StoreyBand("base", 1, 4.8, "sanctum"),
            StoreyBand("crown", 1, 4.0, "sanctum"),
            StoreyBand("base", 2, 5.0, "gopuram_base"),
        ]
    elif bid == "peoples_park_complex":
        zones = [
            MassZone("podium", fp, 0.0, 14.4, role="podium"),
            MassZone("slab_tower", _rect_shifted(32.0, 10.5, 0.0, 4.0), 14.4, 46.4, role="tower"),
        ]
        bands = [
            StoreyBand("podium", 4, 3.6, "podium"),
            StoreyBand("shaft", 9, 3.2, "slab_tower", z_start=14.4),
            StoreyBand("crown", 1, 3.2, "slab_tower"),
        ]
    elif bid == "pinnacle_duxton":
        zones = [
            MassZone("tower_a", _rect_shifted(11.0, 12.0, -16.5, 0.0), 0.0, 52.8, role="tower"),
            MassZone("tower_b", _rect_shifted(11.0, 12.0, 0.0, 0.0), 0.0, 52.8, role="tower"),
            MassZone("tower_c", _rect_shifted(11.0, 12.0, 16.5, 0.0), 0.0, 52.8, role="tower"),
        ]
        bands = []
        for zn in ("tower_a", "tower_b", "tower_c"):
            bands.extend([
                StoreyBand("void_deck", 1, 4.8, zn),
                StoreyBand("shaft", 14, 3.2, zn),
                StoreyBand("crown", 1, 3.2, zn),
            ])
    elif bid == "tampines_hdb_slab":
        zones = [MassZone("main", fp, 0.0, 37.6, role="main", roof_shape="flat")]
        bands = [
            StoreyBand("void_deck", 1, 4.6, "main"),
            StoreyBand("shaft", 10, 3.0, "main"),
            StoreyBand("crown", 1, 3.0, "main"),
        ]
    elif bid == "our_tampines_hub":
        zones = [
            MassZone("podium", fp, 0.0, 13.6, role="podium"),
            MassZone("upper_terrace", _rect_shifted(36.0, 24.0, 0.0, 2.0), 13.6, 21.6, role="setback"),
        ]
        bands = [
            StoreyBand("base", 1, 5.2, "podium"),
            StoreyBand("podium", 2, 4.2, "podium"),
            StoreyBand("crown", 2, 4.0, "upper_terrace", z_start=13.6),
        ]
    else:
        raise ValueError(f"Unknown building_id: {bid}")

    return BuildingSpec(
        site=SiteSpec(
            building_id=bid,
            name=m["name"],
            district=m["district"],
            address=m["address"],
            lat=m["lat"],
            lon=m["lon"],
            footprint=fp,
            osm_id=m["osm_id"],
            building_type=m["typology"],
        ),
        zones=zones,
        bands=bands,
        evidence_summary=m["summary"],
        appearance_notes=m["summary"],
        source="osm+onemap+gemini-4-neon-cli",
    )


# ---------------------------------------------------------------------------
# Standalone building.py source templates for every Singapore building
# ---------------------------------------------------------------------------

BUILDING_PROGRAMS: dict[str, str] = {
    "chinatown_shophouse": '''"""Pagoda Street Heritage Shophouse (Chinatown, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_bracketed_cornice, add_five_foot_way, add_louvered_shutters,
    add_pitched_terracotta_roof, shape_baluster,
)

HERE = Path(__file__).parent


def add_shophouse_pilasters(b: Building) -> None:
    """Classical fluted pilasters and moulded stringcourses framing the three front bays."""
    white = SG_MATERIALS["colonial_white"]
    for st in b.storeys[1:]:
        edge = st.primary_edge("front")
        for i in range(4):
            u = 0.03 + 0.94 * (i / 3.0)
            sl = wall_slot(st, "front", u, st.floor_z, 0.24, st.height, "pilaster", edge=edge)
            pil = gm.merge(
                gm.translate(gm.box(0.28, 0.14, 0.22), (0, 0.07, 0.11)),
                gm.translate(gm.box(0.20, 0.10, st.height - 0.44), (0, 0.05, st.height * 0.5)),
                gm.translate(gm.box(0.30, 0.16, 0.22), (0, 0.08, st.height - 0.11)),
            )
            b.attach(f"pilaster_s{st.index}_{i}", place_into(sl, pil), white, level=4, semantic_class="column_arch", storey_index=st.index)
        # Stringcourse band + ceramic tile dado strip
        fsl = wall_slot(st, "front", 0.5, st.floor_z, edge.length, 0.22, "stringcourse", edge=edge)
        b.attach(
            f"stringcourse_s{st.index}",
            place_into(fsl, gm.translate(gm.box(edge.length + 0.12, 0.18, 0.22), (0, 0.08, 0.11))),
            white, level=4, semantic_class="cornice", storey_index=st.index,
        )
        b.attach(
            f"dado_tile_s{st.index}",
            place_into(fsl, gm.translate(gm.box(edge.length - 0.3, 0.05, 0.58), (0, 0.03, 0.52))),
            SG_MATERIALS["tile_ceramic"], level=5, semantic_class="ornament", storey_index=st.index,
        )


def add_shophouse_balustrade(b: Building) -> None:
    """Second-storey front balcony parapet with revolved Straits balusters."""
    st = b.storeys[1]
    edge = st.primary_edge("front")
    for k in range(12):
        u = 0.06 + 0.88 * (k / 11.0)
        sl = wall_slot(st, "front", u, st.floor_z + 0.16, 0.14, 0.72, "baluster", edge=edge)
        bal = gm.translate(shape_baluster(sl, radius=0.042, sections=10), (0, 1.55, 0.0))
        b.attach(f"baluster_front_{k}", place_into(sl, bal), SG_MATERIALS["colonial_white"], level=5, semantic_class="balcony", storey_index=st.index)
    rsl = wall_slot(st, "front", 0.5, st.floor_z + 0.90, edge.length, 0.12, "rail", edge=edge)
    b.attach(
        "balcony_coping",
        place_into(rsl, gm.translate(gm.box(edge.length, 0.20, 0.12), (0, 1.55, 0.06))),
        SG_MATERIALS["colonial_white"], level=4, semantic_class="balcony", storey_index=st.index,
    )


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["shophouse_teal"])
    add_five_foot_way(b, side="front", bays=3, arcade_depth=1.65, pier_material=SG_MATERIALS["colonial_white"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=3, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="back", bays=2, with_fanlight=False, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="rear_shutter")
    add_shophouse_pilasters(b)
    add_shophouse_balustrade(b)
    add_bracketed_cornice(b, storey=b.storeys[-1], side="front", projection=0.45, bracket_count=9)
    add_pitched_terracotta_roof(b, pitch_height=2.6, eave_overhang=0.55, with_jack_roof=True)
    # Heritage signboard under arcade lintel
    sl = wall_slot(b.storeys[0], "front", 0.5, b.storeys[0].floor_z + 3.25, 2.2, 0.55, "sign")
    b.attach("heritage_signboard", place_into(sl, gm.translate(gm.box(2.2, 0.10, 0.55), (0, 1.72, 0.27))), SG_MATERIALS["sign_red"], level=5, semantic_class="sign", storey_index=0)
    b.add_stairs(xy=(0.0, 2.4), width=1.1, run_length=2.8)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=18)
    ctx.expect_part_pattern("five_foot_way")
    ctx.expect_part_pattern("terracotta_roof")
    return ctx.report()
''',

    "joo_chiat_shophouse": '''"""Koon Seng Road Peranakan Shophouse Terrace (Joo Chiat / Katong, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_bracketed_cornice, add_five_foot_way, add_louvered_shutters,
    add_pitched_terracotta_roof,
)

HERE = Path(__file__).parent


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    palettes = {
        "unit_left": (SG_MATERIALS["shophouse_ochre"], SG_MATERIALS["shutter_green"]),
        "unit_mid": (SG_MATERIALS["shophouse_pink"], SG_MATERIALS["shutter_blue"]),
        "unit_right": (SG_MATERIALS["shophouse_mint"], SG_MATERIALS["shutter_green"]),
    }
    for zn, (wall_mat, shut_mat) in palettes.items():
        sts = b.storeys_by_zone(zn)
        for st in sts:
            st.set_wall_material(wall_mat)
        # Per-unit five-foot way piers & shutters
        add_louvered_shutters(b, storeys=sts[1:], side="front", bays=3, with_fanlight=True, shutter_material=shut_mat, name_prefix=f"{zn}_win")
        add_bracketed_cornice(b, storey=sts[-1], side="front", projection=0.38, bracket_count=7, name_prefix=f"{zn}_cornice")
        add_pitched_terracotta_roof(b, zone_name=zn, pitch_height=2.4, eave_overhang=0.42, with_jack_roof=True, name_prefix=f"{zn}_roof")
        # Ground-floor ceramic tile dado and five-foot way arcade per unit
        st0 = sts[0]
        edge = st0.primary_edge("front")
        for i in range(4):
            u = 0.04 + 0.92 * (i / 3.0)
            sl = wall_slot(st0, "front", u, st0.floor_z, 0.36, st0.height - 0.2, "pier", edge=edge)
            b.attach(f"{zn}_five_foot_pier_{i}", place_into(sl, gm.translate(gm.box(0.36, 0.36, st0.height - 0.2), (0, 1.55, (st0.height - 0.2) * 0.5))), SG_MATERIALS["colonial_white"], level=4, semantic_class="column_arch", storey_index=st0.index)
        fsl = wall_slot(st0, "front", 0.5, st0.floor_z, edge.length, st0.height, "arcade", edge=edge)
        b.attach(f"{zn}_five_foot_soffit", place_into(fsl, gm.translate(gm.box(edge.length, 1.85, 0.25), (0, 0.9, st0.height - 0.12))), SG_MATERIALS["colonial_white"], level=4, semantic_class="storefront", storey_index=st0.index)
        b.attach(f"{zn}_dado", place_into(fsl, gm.translate(gm.box(edge.length - 0.2, 0.08, 0.95), (0, 0.04, 0.55))), SG_MATERIALS["tile_ceramic"], level=5, semantic_class="ornament", storey_index=st0.index)
    # Add full operable pintu pagar doors on the first unit via five-foot way
    add_five_foot_way(b, side="front", bays=3, arcade_depth=1.55, name_prefix="left_five_foot_way")
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(9)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("roof")
    return ctx.report()
''',

    "raffles_hotel": '''"""Raffles Hotel Singapore (Civic District, Neo-Renaissance Colonial)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_bracketed_cornice, add_five_foot_way, add_louvered_shutters,
    add_pitched_terracotta_roof, shape_baluster,
)

HERE = Path(__file__).parent


def add_veranda_colonnade(b: Building) -> None:
    """Two-tier white colonial arched veranda with turned balustrades along the front facade."""
    white = SG_MATERIALS["colonial_white"]
    for st in b.storeys[1:]:
        edge = st.primary_edge("front")
        n_bays = 9
        fsl = wall_slot(st, "front", 0.5, st.floor_z, edge.length, st.height, "veranda", edge=edge)
        b.attach(f"veranda_deck_s{st.index}", place_into(fsl, gm.translate(gm.box(edge.length, 2.4, 0.24), (0, 1.2, 0.12))), white, level=4, semantic_class="balcony", storey_index=st.index)
        cols = []
        for i in range(n_bays + 1):
            u = 0.02 + 0.96 * (i / n_bays)
            sl = wall_slot(st, "front", u, st.floor_z, 0.42, st.height - 0.2, "col", edge=edge)
            col = gm.merge(
                gm.translate(gm.box(0.46, 0.46, 0.42), (0, 2.1, 0.21)),
                gm.translate(gm.cylinder(0.18, st.height - 0.75, sections=14, center=False), (0, 2.1, 0.42)),
                gm.translate(gm.box(0.48, 0.48, 0.25), (0, 2.1, st.height - 0.2)),
            )
            cols.append(place_into(sl, col))
        b.attach(f"veranda_cols_s{st.index}", gm.merge(*cols), white, level=4, semantic_class="column_arch", storey_index=st.index)
        # Baluster rail
        bals = []
        for k in range(36):
            u = 0.03 + 0.94 * (k / 35.0)
            sl = wall_slot(st, "front", u, st.floor_z + 0.24, 0.12, 0.78, "bal", edge=edge)
            bals.append(place_into(sl, gm.translate(shape_baluster(sl, radius=0.04, sections=8), (0, 2.1, 0.0))))
        b.attach(f"veranda_balusters_s{st.index}", gm.merge(*bals), white, level=5, semantic_class="balcony", storey_index=st.index)
        b.attach(f"veranda_handrail_s{st.index}", place_into(fsl, gm.translate(gm.box(edge.length, 0.22, 0.12), (0, 2.1, 1.04))), white, level=4, semantic_class="balcony", storey_index=st.index)


def add_porte_cochere(b: Building) -> None:
    """Iconic cast-iron and white stucco porte-cochere driveway canopy."""
    st0 = b.storeys[0]
    sl = wall_slot(st0, "front", 0.5, st0.floor_z, 9.0, st0.height, "portico")
    dark = SG_MATERIALS["steel_dark"]
    white = SG_MATERIALS["colonial_white"]
    posts = [
        gm.translate(gm.cylinder(0.16, st0.height - 0.3, sections=12, center=False), (x, y, 0.0))
        for x in (-4.1, 4.1)
        for y in (2.8, 6.8)
    ]
    canopy = gm.translate(gm.box(9.4, 5.2, 0.36), (0, 4.8, st0.height - 0.2))
    ped_tri = [(-4.7, 0.0), (4.7, 0.0), (0.0, 2.1)]
    ped = gm.rotate_x(gm.extrude(ped_tri, 0.55, center=True), 1.5708)
    ped = gm.translate(ped, (0, 7.15, st0.height))
    b.attach("porte_cochere_posts", place_into(sl, gm.merge(*posts)), dark, level=4, semantic_class="column_arch", storey_index=0)
    b.attach("porte_cochere_canopy", place_into(sl, gm.merge(canopy, ped)), white, level=4, semantic_class="awning", storey_index=0)


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_five_foot_way(b, side="front", bays=9, arcade_depth=2.2, pier_material=SG_MATERIALS["colonial_white"])
    add_veranda_colonnade(b)
    add_porte_cochere(b)
    add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=9, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="back", bays=7, with_fanlight=False, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="rear_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.55, bracket_count=16)
    add_pitched_terracotta_roof(b, pitch_height=3.2, eave_overhang=0.85, with_jack_roof=True)
    # Corner Neo-Renaissance turret pavilions on roof
    rsl = roof_slot(b)
    cx, cy, z0 = rsl.center
    for idx, sx in enumerate((-15.0, 15.0)):
        tur = gm.merge(
            gm.translate(gm.box(4.8, 4.8, 2.4), (cx + sx, cy - 6.2, z0 + 1.2)),
            gm.translate(gm.pyramid(5.2, 5.2, 2.6, top_scale=0.15), (cx + sx, cy - 6.2, z0 + 2.4)),
        )
        b.attach(f"corner_pavilion_{idx}", tur, SG_MATERIALS["terracotta_tile"], level=4, semantic_class="roof")
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("porte_cochere")
    return ctx.report()
''',

    "national_gallery": '''"""National Gallery Singapore — Former Supreme Court (Civic District)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters

HERE = Path(__file__).parent


def add_corinthian_portico(b: Building) -> None:
    """Monumental 8-column Corinthian portico and triangular tympanum pediment."""
    stone = SG_MATERIALS["limestone"]
    granite = SG_MATERIALS["granite_base"]
    z_top = b.storeys[-1].ceiling_z
    sl = wall_slot(b.storeys[0], "front", 0.5, 0.0, 18.0, z_top, "portico")
    # Grand stepped podium stairs
    steps = [gm.translate(gm.box(19.0 - k * 0.5, 5.2 - k * 0.45, 0.35), (0, 2.6, 0.175 + k * 0.35)) for k in range(5)]
    b.attach("portico_steps", place_into(sl, gm.merge(*steps)), granite, level=4, semantic_class="slab", storey_index=0)
    # 8 giant-order Corinthian columns
    col_h = z_top - 2.6
    cols = []
    for i in range(8):
        x = -7.7 + i * (15.4 / 7.0)
        col = gm.merge(
            gm.translate(gm.box(1.15, 1.15, 0.65), (x, 4.2, 1.75 + 0.325)),
            gm.translate(gm.frustum(0.46, 0.39, col_h - 1.5, sections=16, center=False), (x, 4.2, 2.4)),
            gm.translate(gm.frustum(0.42, 0.64, 0.95, sections=16, center=False), (x, 4.2, 2.4 + col_h - 1.5)),
        )
        cols.append(col)
    b.attach("corinthian_columns", place_into(sl, gm.merge(*cols)), stone, level=4, semantic_class="column_arch")
    # Entablature + triangular pediment with recessed tympanum relief
    ent = gm.translate(gm.box(18.6, 5.0, 1.35), (0, 2.4, z_top - 0.4))
    ped_tri = [(-9.5, 0.0), (9.5, 0.0), (0.0, 4.4)]
    ped = gm.rotate_x(gm.extrude(ped_tri, 4.6, center=True), 1.5708)
    ped = gm.translate(ped, (0, 2.4, z_top + 0.25))
    b.attach("portico_pediment", place_into(sl, gm.merge(ent, ped)), stone, level=4, semantic_class="cornice")
    # Operable grand bronze entrance doors
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.036, 1.75, 1.5, 3.6, "door")
        leaf = gm.translate(gm.box(1.5, 0.14, 3.6), (-sgn * 0.75, 0.08, 1.8))
        b.attach_movable(
            f"supreme_court_door_{idx}",
            place_into(dsl, leaf),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5,
            upper=1.5 if sgn < 0 else 0.0,
            level=4,
            semantic_class="door",
            storey_index=0,
        )


def add_rotunda_dome(b: Building) -> None:
    """Iconic green copper-patina rotunda dome on colonnaded drum with lantern cupola."""
    rsl = roof_slot(b)
    cx, cy, z0 = rsl.center
    stone = SG_MATERIALS["limestone"]
    copper = SG_MATERIALS["copper_patina"]
    # Square attic plinth + cylindrical drum with ring of pilasters
    plinth = gm.translate(gm.box(15.5, 15.5, 2.8), (cx, cy, z0 + 1.4))
    drum = gm.translate(gm.cylinder(6.6, 4.8, sections=24, center=False), (cx, cy, z0 + 2.8))
    drum_cols = gm.radial_array(gm.translate(gm.cylinder(0.28, 4.6, sections=10, center=False), (6.85, 0, z0 + 2.9)), 16, point=(cx, cy, 0))
    drum_cols = gm.translate(drum_cols, (cx, cy, 0)) if abs(cx) > 1e-4 or abs(cy) > 1e-4 else drum_cols
    b.attach("rotunda_drum", gm.merge(plinth, drum, drum_cols), stone, level=4, semantic_class="roof")
    # Ribbed copper dome + lantern cupola
    dome = gm.translate(gm.dome(6.7, 6.4, sections=28, rings=14), (cx, cy, z0 + 7.5))
    lantern = gm.merge(
        gm.translate(gm.cylinder(1.5, 2.0, sections=16, center=False), (cx, cy, z0 + 13.7)),
        gm.translate(gm.dome(1.55, 1.6, sections=16, rings=8), (cx, cy, z0 + 15.7)),
    )
    b.attach("rotunda_copper_dome", gm.merge(dome, lantern), copper, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    b.storeys[0].set_wall_material(SG_MATERIALS["granite_base"])
    for st in b.storeys[1:]:
        st.set_wall_material(SG_MATERIALS["limestone"])
    add_corinthian_portico(b)
    add_rotunda_dome(b)
    add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=9, with_fanlight=True, shutter_material=SG_MATERIALS["steel_dark"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="right", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["steel_dark"], name_prefix="east_win")
    add_louvered_shutters(b, storeys=b.storeys[1:], side="left", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["steel_dark"], name_prefix="west_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.65, height=0.62, bracket_count=18, material=SG_MATERIALS["limestone"])
    b.add_elevator(xy=(0.0, 4.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(4)
    ctx.expect_articulated(min_count=10)
    ctx.expect_part_pattern("rotunda_copper_dome")
    ctx.expect_part_pattern("corinthian_columns")
    return ctx.report()
''',

    "victoria_theatre": '''"""Victoria Theatre & Concert Hall (Civic District, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_bracketed_cornice, add_louvered_shutters, add_pitched_terracotta_roof,
)

HERE = Path(__file__).parent


def add_clock_tower_crown(b: Building) -> None:
    """Four-sided Victoria Clock Tower dials, open belfry cupola, and spire."""
    rsl = roof_slot(b, zone_name="clock_tower")
    cx, cy, z0 = rsl.center
    white = SG_MATERIALS["colonial_white"]
    gold = SG_MATERIALS["gold_dome"]
    copper = SG_MATERIALS["copper_patina"]
    dark = SG_MATERIALS["steel_dark"]

    # Four clock faces on the crown storey
    st_top = b.storeys_by_zone("clock_tower")[-1]
    for side in ("front", "right", "back", "left"):
        sl = wall_slot(st_top, side, 0.5, st_top.floor_z + st_top.height * 0.5, 3.0, 3.0, "clock")
        ring = gm.rotate_x(gm.cylinder(1.55, 0.22, sections=24), 1.5708)
        face = gm.rotate_x(gm.cylinder(1.35, 0.26, sections=24), 1.5708)
        hand = gm.translate(gm.box(0.14, 0.30, 1.05), (0, 0.05, 0.35))
        b.attach(f"clock_ring_{side}", place_into(sl, ring), gold, level=5, semantic_class="sign", storey_index=st_top.index)
        b.attach(f"clock_face_{side}", place_into(sl, face), white, level=5, semantic_class="sign", storey_index=st_top.index)
        b.attach(f"clock_hand_{side}", place_into(sl, hand), dark, level=5, semantic_class="sign", storey_index=st_top.index)

    # Open arched belfry pavilion + copper cupola + spire
    belfry_cols = [
        gm.translate(gm.cylinder(0.28, 3.6, sections=12, center=False), (cx + dx, cy + dy, z0))
        for dx in (-2.5, 2.5)
        for dy in (-2.5, 2.5)
    ]
    belfry_cap = gm.translate(gm.box(6.2, 6.2, 0.55), (cx, cy, z0 + 3.85))
    cupola = gm.translate(gm.dome(2.8, 3.2, sections=20, rings=10), (cx, cy, z0 + 4.1))
    spire = gm.translate(gm.cone(0.32, 3.4, sections=12), (cx, cy, z0 + 7.2))
    b.attach("belfry_structure", gm.merge(*belfry_cols, belfry_cap), white, level=4, semantic_class="column_arch")
    b.attach("belfry_cupola", gm.merge(cupola, spire), copper, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    for zn in ("west_hall", "east_hall"):
        sts = b.storeys_by_zone(zn)
        add_louvered_shutters(b, storeys=sts[1:], side="front", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix=f"{zn}_win")
        add_bracketed_cornice(b, storey=sts[-1], side="all", projection=0.5, bracket_count=10, name_prefix=f"{zn}_cornice")
        add_pitched_terracotta_roof(b, zone_name=zn, pitch_height=2.8, eave_overhang=0.55, with_jack_roof=False, roof_material=SG_MATERIALS["roof_slate"], name_prefix=f"{zn}_roof")
    add_bracketed_cornice(b, storey=b.storeys_by_zone("clock_tower")[-1], side="all", projection=0.55, bracket_count=8, name_prefix="tower_cornice")
    add_clock_tower_crown(b)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(13)
    ctx.expect_articulated(min_count=16)
    ctx.expect_part_pattern("clock_face")
    ctx.expect_part_pattern("belfry_cupola")
    return ctx.report()
''',

    "fullerton_hotel": '''"""The Fullerton Hotel Singapore (Marina Bay / Singapore River)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters, shape_baluster

HERE = Path(__file__).parent


def add_doric_colonnade(b: Building) -> None:
    """Giant-order fluted Doric colonnade wrapping the upper shaft storeys."""
    stone = SG_MATERIALS["limestone"]
    z0 = b.storeys[1].floor_z
    z1 = b.storeys[-2].ceiling_z
    col_h = z1 - z0
    for side, count in (("front", 11), ("back", 11), ("right", 7), ("left", 7)):
        edge = b.storeys[1].primary_edge(side)
        cols = []
        for i in range(count):
            u = 0.04 + 0.92 * (i / max(1, count - 1))
            sl = wall_slot(b.storeys[1], side, u, z0, 0.95, col_h, "doric", edge=edge)
            col = gm.merge(
                gm.translate(gm.box(1.05, 1.05, 0.55), (0, 0.65, 0.275)),
                gm.translate(gm.frustum(0.42, 0.36, col_h - 1.15, sections=14, center=False), (0, 0.65, 0.55)),
                gm.translate(gm.box(1.08, 1.08, 0.55), (0, 0.65, col_h - 0.30)),
            )
            cols.append(place_into(sl, col))
        b.attach(f"doric_colonnade_{side}", gm.merge(*cols), stone, level=4, semantic_class="column_arch")
    # Grand riverfront pediment over central 5 bays
    sl = wall_slot(b.storeys[-1], "front", 0.5, b.storeys[-1].ceiling_z, 15.0, 3.6, "pediment")
    ped = gm.rotate_x(gm.extrude([(-7.5, 0.0), (7.5, 0.0), (0.0, 3.4)], 1.2, center=True), 1.5708)
    b.attach("fullerton_pediment", place_into(sl, gm.translate(ped, (0, 0.55, 0.1))), stone, level=4, semantic_class="cornice")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    b.storeys[0].set_wall_material(SG_MATERIALS["granite_base"])
    for st in b.storeys[1:]:
        st.set_wall_material(SG_MATERIALS["limestone"])
    add_doric_colonnade(b)
    add_louvered_shutters(b, storeys=b.storeys[1:5], side="front", bays=10, with_fanlight=False, shutter_material=SG_MATERIALS["steel_dark"])
    add_louvered_shutters(b, storeys=b.storeys[1:5], side="right", bays=6, with_fanlight=False, shutter_material=SG_MATERIALS["steel_dark"], name_prefix="side_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.72, height=0.68, bracket_count=18, material=SG_MATERIALS["limestone"])
    # Revolving / grand entrance doors
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.035, 0.2, 1.4, 3.4, "door")
        b.attach_movable(
            f"fullerton_entry_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.4, 0.12, 3.4), (-sgn * 0.7, 0.06, 1.7))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5,
            upper=1.5 if sgn < 0 else 0.0,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(6)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("doric_colonnade")
    return ctx.report()
''',

    "marina_bay_sands": '''"""Marina Bay Sands (Marina Bay, Singapore)."""
from __future__ import annotations
import math
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system

HERE = Path(__file__).parent


def add_curved_tower_legs(b: Building) -> None:
    """Iconic sloping outer curved leg silhouettes on all three Marina Bay Sands towers."""
    concrete = SG_MATERIALS["hdb_concrete"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    for idx, tx in enumerate((-21.0, 0.0, 21.0)):
        # Two angled sweeping legs leaning inward from base y=+-11.5 to merge at z=30
        for side_idx, sy in enumerate((-1.0, 1.0)):
            leg = gm.box(10.6, 4.2, 24.0)
            leg = gm.shear(leg, -sy * 0.22, axis="y", along="z")
            leg = gm.translate(leg, (tx, sy * 7.8, 20.0))
            b.attach(f"mbs_sloped_leg_{idx}_{side_idx}", leg, concrete, level=4, semantic_class="wall")
            # Glazed stepped atrium infill along sloped face
            g_infill = gm.box(9.6, 0.25, 22.0)
            g_infill = gm.shear(g_infill, -sy * 0.22, axis="y", along="z")
            g_infill = gm.translate(g_infill, (tx, sy * 9.95, 20.0))
            b.attach(f"mbs_leg_glass_{idx}_{side_idx}", g_infill, glass, level=4, semantic_class="curtain_wall")


def add_sands_skypark(b: Building) -> None:
    """Iconic cantilevered boat-shaped Sands SkyPark deck, infinity pool & viewing bow."""
    hull_mat = SG_MATERIALS["aluminum_silver"]
    deck_mat = SG_MATERIALS["teak_wood"]
    pool_mat = SG_MATERIALS["glass_curtain_blue"]
    foliage = SG_MATERIALS["foliage_green"]
    z_sky = 52.2

    # Boat-shaped hull profile (cantilevered dramatic prow extending toward -X)
    pts = [
        (-42.0, 0.0), (-34.0, 5.4), (-18.0, 8.8), (18.0, 8.6), (31.0, 5.8), (34.0, 0.0),
        (31.0, -5.8), (18.0, -8.6), (-18.0, -8.8), (-34.0, -5.4),
    ]
    hull_lower = gm.translate(gm.taper(gm.extrude(pts, 2.2, center=False), 1.06, axis="z"), (0, 0, z_sky))
    hull_deck = gm.translate(gm.extrude(pts, 0.65, center=False), (0, 0, z_sky + 2.2))
    b.attach("skypark_hull", hull_lower, hull_mat, level=4, semantic_class="roof")
    b.attach("skypark_deck", hull_deck, deck_mat, level=4, semantic_class="balcony")
    # 150m-style infinity pool along the bay side
    pool = gm.translate(gm.box(46.0, 4.6, 0.28), (0.0, -3.4, z_sky + 2.95))
    b.attach("skypark_infinity_pool", pool, pool_mat, level=5, semantic_class="window")
    # Rooftop SkyPark tropical palm trees
    trees = []
    for x in (-28.0, -14.0, 0.0, 14.0, 26.0):
        trees.append(gm.translate(gm.cylinder(0.25, 3.2, sections=8, center=False), (x, 3.6, z_sky + 2.85)))
        trees.append(gm.translate(gm.scale(gm.icosphere(2.0, subdivisions=1), (1.0, 1.0, 0.5)), (x, 3.6, z_sky + 6.3)))
    b.attach("skypark_palms", gm.merge(*trees), foliage, level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_curved_tower_legs(b)
    add_curtain_wall_system(b, storeys=[s for s in b.storeys if s.role == "shaft"], sides=("front", "back"), mullion_spacing=2.4, fin_depth=0.35, glass_material=SG_MATERIALS["glass_curtain_blue"])
    add_sands_skypark(b)
    # Operable podium main hotel entrance doors
    for idx, tx in enumerate((-21.0, 0.0, 21.0)):
        u = (tx + 31.0) / 62.0
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 2.2, 3.2, "door")
        b.attach_movable(
            f"mbs_lobby_door_{idx}",
            place_into(dsl, gm.translate(gm.box(2.2, 0.10, 3.2), (1.1, 0.08, 1.6))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0,
            upper=1.5,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(35)
    ctx.expect_articulated(min_count=6)
    ctx.expect_part_pattern("skypark_hull")
    ctx.expect_part_pattern("skypark_infinity_pool")
    return ctx.report()
''',

    "artscience_museum": '''"""ArtScience Museum (Marina Bay, Singapore)."""
from __future__ import annotations
import math
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm

HERE = Path(__file__).parent


def add_lotus_petals(b: Building) -> None:
    """Ten sculpted radiating lotus-petal shells with glazed skylight tips."""
    white = SG_MATERIALS["colonial_white"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    pond = SG_MATERIALS["glass_curtain_emerald"]
    dark = SG_MATERIALS["granite_base"]

    # Circular lily pond plinth
    b.attach("lily_pond_rim", gm.translate(gm.cylinder(16.5, 0.8, sections=36, center=False), (0, 0, 0.0)), dark, level=4, semantic_class="slab")
    b.attach("lily_pond_water", gm.translate(gm.cylinder(15.6, 0.85, sections=36, center=False), (0, 0, 0.02)), pond, level=4, semantic_class="window")

    # Central bowl base rising from pond
    bowl = gm.translate(gm.frustum(7.2, 11.4, 7.0, sections=24, center=False), (0, 0, 0.8))
    b.attach("lotus_core_bowl", bowl, white, level=4, semantic_class="wall")

    # 10 asymmetric radiating lotus petals (varying heights & flare angles like Moshe Safdie's design)
    petal_heights = [16.5, 21.0, 18.0, 23.0, 19.5, 22.0, 17.0, 20.5, 18.5, 16.0]
    for i, ph in enumerate(petal_heights):
        ang = 2.0 * math.pi * i / 10.0
        # Curved tapered finger built by lofting 4 elliptical rings curving outward & upward
        rings = []
        for s in range(5):
            t = s / 4.0
            r_out = 5.4 + 9.2 * (t ** 1.15)
            z = 4.2 + ph * (t ** 0.88)
            rx = 2.6 * (1.0 - 0.55 * t)
            ry = 2.1 * (1.0 - 0.52 * t)
            ring = []
            for k in range(10):
                a = 2.0 * math.pi * k / 10.0
                lx = rx * math.cos(a)
                ly = r_out + ry * math.sin(a) * 0.65
                lz = z + ry * math.sin(a) * 0.55
                # rotate around Z by ang
                wx = lx * math.cos(ang) - ly * math.sin(ang)
                wy = lx * math.sin(ang) + ly * math.cos(ang)
                ring.append((wx, wy, lz))
            rings.append(ring)
        petal_mesh = gm.loft(rings, closed_rings=True, cap_ends=True)
        b.attach(f"lotus_petal_{i}", petal_mesh, white, level=4, semantic_class="roof")

        # Glazed skylight tip at top of each petal
        tip_r = 5.4 + 9.4
        tx = -tip_r * math.sin(ang)
        ty = tip_r * math.cos(ang)
        skylight = gm.rotate_z(gm.rotate_x(gm.box(2.2, 1.8, 0.14), 0.55), ang)
        b.attach(f"lotus_skylight_{i}", gm.translate(skylight, (tx, ty, 4.2 + ph + 0.1)), glass, level=5, semantic_class="window")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_lotus_petals(b)
    # Operable glazed gallery entrance doors
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.08, 0.85, 1.4, 3.0, "door")
        b.attach_movable(
            f"museum_entry_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.4, 0.08, 3.0), (-sgn * 0.7, 0.12, 1.5))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5,
            upper=1.5 if sgn < 0 else 0.0,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.2, depth=2.2)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=3)
    ctx.expect_part_pattern("lotus_petal", min_count=10)
    return ctx.report()
''',

    "esplanade": '''"""Esplanade – Theatres on the Bay (Marina Bay, Singapore)."""
from __future__ import annotations
import math
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system

HERE = Path(__file__).parent


def add_durian_shells(b: Building) -> None:
    """Twin iconic geodesic rounded domes clad in triangular aluminium sunshading spikes."""
    glass = SG_MATERIALS["glass_curtain_blue"]
    silver = SG_MATERIALS["aluminum_silver"]
    z0 = 8.4

    for idx, (cx, rx, ry, rz) in enumerate(((-10.5, 10.6, 9.6, 11.2), (10.5, 10.6, 9.6, 11.2))):
        # Smooth ellipsoid glass inner shell
        shell = gm.scale(gm.dome(1.0, 1.0, sections=22, rings=10), (rx, ry, rz))
        b.attach(f"esplanade_glass_dome_{idx}", gm.translate(shell, (cx, 0.0, z0)), glass, level=4, semantic_class="roof")

        # Faceted triangular aluminium sun-shading durian spikes arranged in concentric rings
        spikes = []
        for r_idx in range(1, 7):
            phi = (math.pi * 0.46) * (r_idx / 6.5)
            n_seg = max(8, int(round(20 * math.cos(phi))))
            for k in range(n_seg):
                th = 2.0 * math.pi * (k + 0.5 * (r_idx % 2)) / n_seg
                px = cx + rx * math.cos(phi) * math.cos(th)
                py = ry * math.cos(phi) * math.sin(th)
                pz = z0 + rz * math.sin(phi)
                nx = math.cos(phi) * math.cos(th)
                ny = math.cos(phi) * math.sin(th)
                nz = math.sin(phi)
                spike = gm.pyramid(1.75, 1.75, 1.05, top_scale=0.04)
                # Orient +Z of pyramid along surface normal
                tilt = math.acos(max(-1.0, min(1.0, nz)))
                az = math.atan2(ny, nx)
                spike = gm.rotate_y(spike, tilt)
                spike = gm.rotate_z(spike, az)
                spikes.append(gm.translate(spike, (px, py, pz)))
        b.attach(f"esplanade_durian_spikes_{idx}", gm.merge(*spikes), silver, level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["granite_base"])
    add_curtain_wall_system(b, storeys=b.storeys, sides=("front", "right", "left"), mullion_spacing=2.6, fin_depth=0.22)
    add_durian_shells(b)
    # Waterfront terrace canopy + operable concert foyer doors
    for idx, u in enumerate((0.28, 0.50, 0.72)):
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 1.8, 3.2, "door")
        b.attach_movable(
            f"esplanade_foyer_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.8, 0.08, 3.2), (0.9, 0.14, 1.6))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0,
            upper=1.5,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(2)
    ctx.expect_articulated(min_count=3)
    ctx.expect_part_pattern("esplanade_durian_spikes", min_count=2)
    return ctx.report()
''',

    "ocbc_centre": '''"""OCBC Centre — I.M. Pei's Brutalist 'Calculator Building' (Downtown Core, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system, add_rooftop_water_tank

HERE = Path(__file__).parent


def add_semicircular_cores(b: Building) -> None:
    """Twin monumental rounded-end Brutalist concrete structural cores supporting the 3 mega-blocks."""
    concrete = SG_MATERIALS["sandstone"]
    dark = SG_MATERIALS["steel_dark"]
    for idx, sx in enumerate((-15.0, 15.0)):
        core = gm.translate(gm.cylinder(6.4, 56.0, sections=24, center=False), (sx, 0.0, 0.0))
        b.attach(f"ocbc_end_core_{idx}", core, concrete, level=4, semantic_class="wall")
    # Recessed dark structural transfer beams between the 3 cantilevered mega-blocks
    for idx, gz in enumerate((7.6, 22.8, 38.4)):
        gap = gm.translate(gm.box(22.0, 9.6, 2.4), (0.0, 0.0, gz + 1.2))
        b.attach(f"ocbc_transfer_truss_{idx}", gap, dark, level=4, semantic_class="wall")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["sandstone"])
    add_semicircular_cores(b)
    add_curtain_wall_system(
        b,
        storeys=[s for s in b.storeys if s.role in ("shaft", "crown")],
        sides=("front", "back"),
        mullion_spacing=2.2,
        fin_depth=0.42,
        glass_material=SG_MATERIALS["glass_curtain_blue"],
        mullion_material=SG_MATERIALS["sandstone"],
    )
    add_rooftop_water_tank(b, zone_name="block_3", tank_count=2, tank_radius=1.4, with_solar=False)
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.05, 0.15, 1.6, 3.0, "door")
        b.attach_movable(
            f"ocbc_lobby_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.6, 0.10, 3.0), (-sgn * 0.8, 0.10, 1.5))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5,
            upper=1.5 if sgn < 0 else 0.0,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.6, depth=2.6)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(14)
    ctx.expect_articulated(min_count=4)
    ctx.expect_part_pattern("ocbc_end_core", min_count=2)
    return ctx.report()
''',

    "sultan_mosque": '''"""Masjid Sultan (Kampong Gelam, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters

HERE = Path(__file__).parent


def add_golden_onion_domes_and_minarets(b: Building) -> None:
    """Twin massive golden onion domes on ringed drums + four corner Indo-Saracenic minarets."""
    gold = SG_MATERIALS["gold_dome"]
    cream = SG_MATERIALS["colonial_cream"]
    dark = SG_MATERIALS["steel_dark"]
    rsl = roof_slot(b)
    cx, cy, z0 = rsl.center

    # Twin primary golden onion domes
    for idx, dx in enumerate((-6.8, 6.8)):
        drum = gm.translate(gm.cylinder(4.8, 2.8, sections=24, center=False), (cx + dx, cy, z0))
        bottle_ring = gm.translate(gm.torus(4.95, 0.34, major_sections=28, minor_sections=10), (cx + dx, cy, z0 + 2.8))
        onion = gm.translate(gm.dome(5.0, 6.8, sections=28, rings=14, onion_factor=0.38), (cx + dx, cy, z0 + 2.9))
        finial = gm.translate(gm.cylinder(0.14, 2.2, sections=10, center=False), (cx + dx, cy, z0 + 10.2))
        b.attach(f"sultan_drum_{idx}", drum, cream, level=4, semantic_class="roof")
        b.attach(f"sultan_bottle_ring_{idx}", bottle_ring, dark, level=5, semantic_class="ornament")
        b.attach(f"sultan_gold_dome_{idx}", gm.merge(onion, finial), gold, level=4, semantic_class="roof")

    # Four corner minarets with tiered balconies & golden cupolas
    for idx, (mx, my) in enumerate(((-14.2, -10.2), (14.2, -10.2), (14.2, 10.2), (-14.2, 10.2))):
        shaft = gm.translate(gm.cylinder(1.15, z0 + 8.2, sections=16, center=False), (mx, my, 0.0))
        bal1 = gm.translate(gm.cylinder(1.75, 0.55, sections=16, center=False), (mx, my, z0 + 2.4))
        bal2 = gm.translate(gm.cylinder(1.55, 0.50, sections=16, center=False), (mx, my, z0 + 6.4))
        cap = gm.translate(gm.dome(1.28, 2.4, sections=16, rings=8, onion_factor=0.35), (mx, my, z0 + 8.2))
        b.attach(f"minaret_shaft_{idx}", gm.merge(shaft, bal1, bal2), cream, level=4, semantic_class="column_arch")
        b.attach(f"minaret_cupola_{idx}", cap, gold, level=4, semantic_class="roof")

    # Crenelated Islamic parapet merlons along front & back roofline
    merlons = []
    for x in range(-12, 13, 2):
        for sy in (-10.9, 10.9):
            merlons.append(gm.translate(gm.pyramid(0.95, 0.45, 1.05, top_scale=0.15), (float(x), sy, z0)))
    b.attach("mosque_crenelations", gm.merge(*merlons), cream, level=5, semantic_class="parapet")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_cream"])
    add_golden_onion_domes_and_minarets(b)
    add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=7, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="right", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="side_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.45, bracket_count=14, material=SG_MATERIALS["colonial_cream"])
    # Twin carved sanctuary doors
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.045, 0.15, 1.35, 3.4, "door")
        b.attach_movable(
            f"mosque_sanctuary_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.35, 0.12, 3.4), (-sgn * 0.68, 0.08, 1.7))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5,
            upper=1.5 if sgn < 0 else 0.0,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=12)
    ctx.expect_part_pattern("sultan_gold_dome", min_count=2)
    ctx.expect_part_pattern("minaret_cupola", min_count=4)
    return ctx.report()
''',

    "sri_mariamman": '''"""Sri Mariamman Temple (Chinatown, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm

HERE = Path(__file__).parent


def add_dravidian_gopuram(b: Building) -> None:
    """Iconic 6-tiered polychrome South Indian Dravidian gopuram entrance tower."""
    cx, cy = 0.0, -11.5
    tier_mats = [
        SG_MATERIALS["shophouse_ochre"],
        SG_MATERIALS["shophouse_pink"],
        SG_MATERIALS["shophouse_teal"],
        SG_MATERIALS["shophouse_blue"],
        SG_MATERIALS["hdb_terracotta_band"],
        SG_MATERIALS["gold_dome"],
    ]
    z = 5.4
    for t in range(6):
        w = 8.4 - t * 0.92
        d = 5.2 - t * 0.56
        h = 1.95
        tier = gm.translate(gm.pyramid(w, d, h, top_scale=0.88), (cx, cy, z))
        cornice = gm.translate(gm.box(w + 0.36, d + 0.32, 0.24), (cx, cy, z + h - 0.1))
        b.attach(f"gopuram_tier_{t}", gm.merge(tier, cornice), tier_mats[t], level=4, semantic_class="ornament")
        # Miniature kudu shrine niches along front of tier
        niches = [
            gm.translate(gm.box(0.55, 0.32, 0.95), (cx + (-w * 0.34 + k * (w * 0.68 / 3.0)), cy - d * 0.48, z + h * 0.45))
            for k in range(4)
        ]
        b.attach(f"gopuram_niches_{t}", gm.merge(*niches), SG_MATERIALS["colonial_white"], level=5, semantic_class="ornament")
        z += h
    # Barrel-vaulted sala crown + 5 golden kalasam finials
    sala = gm.rotate_y(gm.cylinder(1.15, 3.6, sections=16, center=True), 1.5708)
    b.attach("gopuram_sala_crown", gm.translate(sala, (cx, cy, z + 0.55)), SG_MATERIALS["gold_dome"], level=4, semantic_class="roof")
    kalasams = [
        gm.translate(gm.cone(0.18, 0.95, sections=10), (cx - 1.4 + k * 0.7, cy, z + 1.65))
        for k in range(5)
    ]
    b.attach("gopuram_kalasams", gm.merge(*kalasams), SG_MATERIALS["gold_dome"], level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_cream"])
    add_dravidian_gopuram(b)
    # Compound wall terracotta-and-white stripes + inner sanctum dome
    b.attach("sanctum_vimana_dome", gm.translate(gm.dome(3.4, 4.2, sections=20, rings=10), (0.0, 4.0, 8.8)), SG_MATERIALS["gold_dome"], level=4, semantic_class="roof")
    # Carved double wooden temple gates with revolute joints
    st_g = b.storeys_by_zone("gopuram_base")[0]
    st_g.carve_opening("front", 0.5, 0.1, 3.2, 3.8)
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(st_g, "front", 0.5 + sgn * 0.18, 0.15, 1.55, 3.7, "door")
        b.attach_movable(
            f"temple_gate_{idx}",
            place_into(dsl, gm.translate(gm.box(1.55, 0.14, 3.7), (-sgn * 0.78, 0.08, 1.85))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.6,
            upper=1.6 if sgn < 0 else 0.0,
            level=4,
            semantic_class="door",
            storey_index=st_g.index,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(4)
    ctx.expect_articulated(min_count=2)
    ctx.expect_part_pattern("gopuram_tier", min_count=6)
    return ctx.report()
''',

    "peoples_park_complex": '''"""People's Park Complex (Chinatown, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_ac_ledge, add_hdb_corridor, add_rooftop_water_tank, add_tropical_sunshade,
)

HERE = Path(__file__).parent


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys_by_zone("podium"):
        st.set_wall_material(SG_MATERIALS["shophouse_ochre"])
    for st in b.storeys_by_zone("slab_tower"):
        st.set_wall_material(SG_MATERIALS["shophouse_ochre"])

    tower_sts = b.storeys_by_zone("slab_tower")
    podium_sts = b.storeys_by_zone("podium")
    add_tropical_sunshade(b, storeys=podium_sts[1:], side="front", bays=8, projection=0.95, material=SG_MATERIALS["shutter_green"], name_prefix="podium_hood")
    add_hdb_corridor(b, storeys=tower_sts, side="front", corridor_depth=1.55, units_per_floor=6, parapet_material=SG_MATERIALS["shophouse_ochre"], accent_material=SG_MATERIALS["shutter_green"], name_prefix="ppc_balcony")
    add_ac_ledge(b, storeys=tower_sts[::2], side="back", u_positions=(0.2, 0.5, 0.8))
    add_rooftop_water_tank(b, zone_name="slab_tower", tank_count=2, tank_radius=1.5, with_solar=False)

    # Expressive Brutalist external lift cores on the slab tower flanks
    for idx, sx in enumerate((-17.2, 17.2)):
        core = gm.translate(gm.box(2.8, 4.2, 34.5), (sx, 4.0, 14.4 + 17.25))
        b.attach(f"ppc_external_core_{idx}", core, SG_MATERIALS["brutalist_concrete"], level=4, semantic_class="wall")
    # Podium skylight atrium roof
    b.attach("ppc_atrium_skylight", gm.translate(gm.pyramid(18.0, 7.2, 2.4, top_scale=0.35), (0.0, -5.5, 14.4)), SG_MATERIALS["glass_curtain_blue"], level=4, semantic_class="roof")
    b.add_elevator(xy=(0.0, 4.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(14)
    ctx.expect_articulated(min_count=10)
    ctx.expect_part_pattern("ppc_external_core", min_count=2)
    return ctx.report()
''',

    "pinnacle_duxton": '''"""The Pinnacle@Duxton (Tanjong Pagar / Duxton, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_ac_ledge, add_curtain_wall_system, add_hdb_void_deck, add_tropical_sunshade,
)

HERE = Path(__file__).parent


def add_duxton_skybridges(b: Building) -> None:
    """Iconic 26th-storey and 50th-storey cantilevered landscaped skybridges."""
    concrete = SG_MATERIALS["hdb_concrete"]
    dark = SG_MATERIALS["steel_dark"]
    foliage = SG_MATERIALS["foliage_green"]
    for label, z_br in (("mid_26f", 27.2), ("crown_50f", 52.8)):
        deck = gm.translate(gm.box(46.0, 9.5, 1.4), (0.0, 0.0, z_br + 0.7))
        rail_f = gm.translate(gm.box(46.0, 0.16, 1.25), (0.0, -4.65, z_br + 1.9))
        rail_b = gm.translate(gm.box(46.0, 0.16, 1.25), (0.0, 4.65, z_br + 1.9))
        b.attach(f"skybridge_deck_{label}", deck, concrete, level=4, semantic_class="balcony")
        b.attach(f"skybridge_rail_{label}", gm.merge(rail_f, rail_b), dark, level=4, semantic_class="balcony")
        # Sky-garden planter trees along bridge
        trees = [
            gm.translate(gm.scale(gm.icosphere(1.6, subdivisions=1), (1.0, 1.0, 0.6)), (x, 0.0, z_br + 2.5))
            for x in (-12.0, -8.2, 8.2, 12.0)
        ]
        b.attach(f"skybridge_garden_{label}", gm.merge(*trees), foliage, level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_hdb_void_deck(b, column_spacing=4.2, column_size=0.55, lobby_width=3.8, accent_material=SG_MATERIALS["hdb_terracotta_band"])
    for zn in ("tower_a", "tower_b", "tower_c"):
        sts = b.storeys_by_zone(zn)
        sts[0].set_open_void_deck(True)
        add_curtain_wall_system(b, storeys=sts[1:], sides=("front", "back"), mullion_spacing=2.2, fin_depth=0.32, glass_material=SG_MATERIALS["glass_curtain_emerald"], mullion_material=SG_MATERIALS["steel_dark"], name_prefix=f"{zn}_cw")
        add_tropical_sunshade(b, storeys=sts[2::3], side="front", bays=3, projection=0.85, material=SG_MATERIALS["hdb_terracotta_band"], name_prefix=f"{zn}_hood")
        add_ac_ledge(b, storeys=sts[2::4], side="back", u_positions=(0.3, 0.7), name_prefix=f"{zn}_ac")
    add_duxton_skybridges(b)
    b.add_elevator(xy=(0.0, 0.0), width=2.2, depth=2.2)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(48)
    ctx.expect_articulated(min_count=8)
    ctx.expect_part_pattern("skybridge_deck", min_count=2)
    return ctx.report()
''',

    "tampines_hdb_slab": '''"""Blk 201A Tampines St 21 — Classic Singapore HDB Slab Block (Tampines)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_ac_ledge, add_hdb_corridor, add_hdb_void_deck,
    add_rooftop_water_tank, add_tropical_sunshade,
)

HERE = Path(__file__).parent


def add_block_number_plaque(b: Building) -> None:
    """Iconic oversized HDB block number gable mural on the left/right end-wall."""
    st = b.storeys[-2]
    sl = wall_slot(st, "right", 0.5, st.floor_z + 0.5, 4.2, 2.4, "sign")
    b.attach("hdb_block_plaque", place_into(sl, gm.translate(gm.box(4.2, 0.12, 2.4), (0, 0.08, 1.2))), SG_MATERIALS["hdb_blue_band"], level=5, semantic_class="sign", storey_index=st.index)
    # Recessed stairwell ventilation slits on end wall
    for s in b.storeys[1:]:
        esl = wall_slot(s, "left", 0.5, s.floor_z + 0.4, 2.2, s.height - 0.8, "vent")
        b.attach(f"stair_louvre_s{s.index}", place_into(esl, gm.translate(gm.box(2.2, 0.18, s.height - 0.8), (0, 0.08, (s.height - 0.8) * 0.5))), SG_MATERIALS["hdb_terracotta_band"], level=4, semantic_class="window", storey_index=s.index)


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_hdb_void_deck(b, column_spacing=4.8, column_size=0.58, lobby_width=4.6, accent_material=SG_MATERIALS["hdb_blue_band"])
    add_hdb_corridor(
        b,
        storeys=b.storeys[1:],
        side="front",
        corridor_depth=1.55,
        units_per_floor=5,
        parapet_material=SG_MATERIALS["hdb_concrete"],
        accent_material=SG_MATERIALS["hdb_terracotta_band"],
    )
    add_tropical_sunshade(b, storeys=b.storeys[1:], side="back", bays=6, projection=0.68, material=SG_MATERIALS["hdb_blue_band"])
    add_ac_ledge(b, storeys=b.storeys[1:], side="back", u_positions=(0.18, 0.50, 0.82), width=1.8)
    add_rooftop_water_tank(b, tank_count=2, tank_radius=1.5, tank_height=2.8, with_solar=True)
    add_block_number_plaque(b)
    b.add_elevator(xy=(0.0, 0.0), width=2.2, depth=2.2)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(12)
    ctx.expect_articulated(min_count=25)
    ctx.expect_part_pattern("void_deck_columns")
    ctx.expect_part_pattern("hdb_corridor_slab")
    ctx.expect_part_pattern("rooftop_tank_solar_pv")
    return ctx.report()
''',

    "our_tampines_hub": '''"""Our Tampines Hub — Integrated Community & Lifestyle Hub (Tampines, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system, add_rooftop_water_tank, add_tropical_sunshade

HERE = Path(__file__).parent


def add_tropical_louvre_facade(b: Building) -> None:
    """Signature vertical timber-tone tropical brise-soleil louvre blades & sky-terrace greenery."""
    timber = SG_MATERIALS["teak_wood"]
    foliage = SG_MATERIALS["foliage_green"]
    for st in b.storeys_by_zone("podium"):
        edge = st.primary_edge("front")
        fins = []
        for i in range(28):
            u = 0.03 + 0.94 * (i / 27.0)
            sl = wall_slot(st, "front", u, st.floor_z, 0.14, st.height, "fin", edge=edge)
            fins.append(place_into(sl, gm.translate(gm.box(0.12, 0.65, st.height - 0.1), (0, 0.38, st.height * 0.5))))
        b.attach(f"oth_timber_fins_s{st.index}", gm.merge(*fins), timber, level=4, semantic_class="curtain_wall", storey_index=st.index)
    # Green landscaped terrace strips at z=13.6
    planters = [
        gm.translate(gm.box(38.0, 2.2, 0.85), (0.0, -14.2, 14.0)),
        gm.translate(gm.box(2.4, 26.0, 0.85), (-20.0, 0.0, 14.0)),
        gm.translate(gm.box(2.4, 26.0, 0.85), (20.0, 0.0, 14.0)),
    ]
    b.attach("oth_green_terraces", gm.merge(*planters), foliage, level=4, semantic_class="ornament")
    # Rooftop community stadium canopy arch & eco-track
    rsl = roof_slot(b, zone_name="upper_terrace")
    cx, cy, z0 = rsl.center
    canopy = gm.translate(gm.rotate_x(gm.box(30.0, 8.5, 0.45), -0.18), (cx, cy + 6.5, z0 + 4.8))
    struts = [gm.translate(gm.cylinder(0.28, 4.8, sections=10, center=False), (cx + x, cy + 9.2, z0)) for x in (-12.0, -4.0, 4.0, 12.0)]
    b.attach("oth_stadium_canopy", gm.merge(canopy, *struts), SG_MATERIALS["aluminum_silver"], level=4, semantic_class="awning")
    b.attach("oth_rooftop_pitch", gm.translate(gm.box(24.0, 12.0, 0.16), (cx, cy - 2.0, z0 + 0.08)), foliage, level=4, semantic_class="slab")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_curtain_wall_system(b, storeys=b.storeys, sides=("right", "left", "back"), mullion_spacing=2.6, fin_depth=0.35, glass_material=SG_MATERIALS["glass_curtain_emerald"])
    add_tropical_sunshade(b, storeys=b.storeys_by_zone("upper_terrace"), side="front", bays=8, projection=1.1, material=SG_MATERIALS["aluminum_silver"])
    add_tropical_louvre_facade(b)
    add_rooftop_water_tank(b, zone_name="upper_terrace", tank_count=1, tank_radius=1.3, with_solar=True)
    # Grand Festive Plaza operable double glass doors (6 leaves)
    for idx, u in enumerate((0.36, 0.42, 0.48, 0.54, 0.60, 0.66)):
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 1.5, 3.6, "door")
        b.attach_movable(
            f"oth_plaza_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.5, 0.08, 3.6), (0.75, 0.12, 1.8))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE,
            origin=dsl.center,
            axis=(0.0, 0.0, 1.0),
            lower=0.0,
            upper=1.5,
            level=4,
            semantic_class="door",
            storey_index=0,
        )
    b.add_elevator(xy=(0.0, 2.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(5)
    ctx.expect_articulated(min_count=5)
    ctx.expect_part_pattern("oth_stadium_canopy")
    return ctx.report()
''',
}


def write_all_building_programs(root_dir: str | Path, osm_overrides_path: Path | None = None) -> list[Path]:
    """Write spec.json and building.py for all 16 Singapore buildings."""
    osm_data: dict[str, Any] = {}
    if osm_overrides_path and osm_overrides_path.exists():
        osm_data = json.loads(osm_overrides_path.read_text(encoding="utf-8"))

    root = Path(root_dir)
    written: list[Path] = []
    for bid, code in BUILDING_PROGRAMS.items():
        spec = make_spec(bid)
        if bid in osm_data:
            rec = osm_data[bid]
            spec.site.osm_id = rec.get("osm_id", spec.site.osm_id)
            spec.site.lat = rec.get("lat", spec.site.lat)
            spec.site.lon = rec.get("lon", spec.site.lon)
            if rec.get("tags"):
                spec.site.tags = rec["tags"]
        bdir = root / bid
        bdir.mkdir(parents=True, exist_ok=True)
        save_spec(spec, bdir / "spec.json")
        prog_path = bdir / "building.py"
        prog_path.write_text(code, encoding="utf-8")
        written.append(prog_path)
    return written
