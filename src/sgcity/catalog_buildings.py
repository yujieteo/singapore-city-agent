"""Catalog of 16 real OSM-grounded Singapore buildings + 2 assembled districts + 3-tier comparisons.

Generates standalone `spec.json` and `building.py` files inside `buildings/<id>/` so every
building is compiled through the strict 6-step BuildingCompiler and exported to both URDF+OBJ
and compact WebGL skinned-mesh bundles (used 1:1 in both the interactive URDF inspector and
Tier-3 Hero URDF streaming on the live full-island Singapore 3D map).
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


# Metadata, real-world architectural briefs, and exact Singapore OSM map alignment for all 16 buildings
BUILDING_META: dict[str, dict[str, Any]] = {
    "chinatown_shophouse": {
        "name": "Pagoda Street Heritage Shophouse",
        "district": "Chinatown",
        "typology": "Heritage Shophouse",
        "address": "42 Pagoda Street, Singapore 059201",
        "lat": 1.28370,
        "lon": 103.84420,
        "osm_id": "way/172769460",
        "summary": "3-storey Late-style Straits Eclectic shophouse with arched five-foot way (kaki lima), carved pintu pagar saloon doors, 3-bay green louvered timber shutters with coloured semicircular fanlights, Corinthian pilasters, majolica ceramic tile dados, curved gable parapets, and pitched terracotta roof with ventilated jack roof.",
        "w": 6.4,
        "d": 15.6,
        "height": 11.4,
        "map_scale_xz": 1.0,
        "map_scale_y": 1.0,
        "map_yaw_deg": -60.0,
        "hero_radius_m": 8.0,
    },
    "joo_chiat_shophouse": {
        "name": "Koon Seng Road Peranakan Terrace",
        "district": "Joo Chiat / Katong",
        "typology": "Heritage Shophouse",
        "address": "18–22 Koon Seng Road, Singapore 426968",
        "lat": 1.31060,
        "lon": 103.90240,
        "osm_id": "way/310640058",
        "summary": "Iconic pastel Peranakan shophouse trio in mint green, dusty rose pink, and baby blue with crisp white classical pilasters, floral majolica ceramic tile dados, continuous five-foot way arcades, operable pintu pagar doors, 18 louvered shutters with fanlights, roof balustrades, and pitched terracotta jack roofs.",
        "w": 16.8,
        "d": 13.8,
        "height": 11.2,
        "map_scale_xz": 1.0,
        "map_scale_y": 1.0,
        "map_yaw_deg": 54.0,
        "hero_radius_m": 12.0,
    },
    "raffles_hotel": {
        "name": "Raffles Hotel Singapore",
        "district": "Civic District",
        "typology": "Colonial Heritage",
        "address": "1 Beach Road, Singapore 189673",
        "lat": 1.29487,
        "lon": 103.85440,
        "osm_id": "way/254815992",
        "summary": "Grand U-shaped 3-storey Neo-Renaissance white colonial palace by R.A.J. Bidwell framing the landscaped Palm Court and Victorian fountain, with cast-iron porte-cochère, central Palladian pediment, two-tier arched veranda colonnades with turned balusters, green louvered shutters, corner mansard turrets, and pitched terracotta roofs.",
        "w": 42.0,
        "d": 28.0,
        "height": 14.8,
        "map_scale_xz": 2.20,
        "map_scale_y": 1.32,
        "map_yaw_deg": -34.0,
        "hero_radius_m": 58.0,
    },
    "national_gallery": {
        "name": "National Gallery Singapore (Supreme Court & City Hall)",
        "district": "Civic District",
        "typology": "Colonial Heritage",
        "address": "1 St Andrew's Road, Singapore 178957",
        "lat": 1.29015,
        "lon": 103.85155,
        "osm_id": "way/46595597",
        "summary": "Former Supreme Court (8-column Corinthian portico, sculpted tympanum pediment & ribbed green copper rotunda dome) and Former City Hall (monumental 18-column colonnade & ceremonial granite steps) united by studioMilou's draped golden filigree aluminium-and-glass rooftop canopy, tree-columns, skybridge, and rooftop reflection pool.",
        "w": 66.0,
        "d": 28.0,
        "height": 20.0,
        "map_scale_xz": 2.02,
        "map_scale_y": 1.15,
        "map_yaw_deg": -66.0,
        "hero_radius_m": 82.0,
    },
    "victoria_theatre": {
        "name": "Victoria Theatre & Concert Hall",
        "district": "Civic District",
        "typology": "Colonial Heritage",
        "address": "9 Empress Place, Singapore 179556",
        "lat": 1.28835,
        "lon": 103.85160,
        "osm_id": "way/46595390",
        "summary": "Twin Palladian white colonial halls with fluted Corinthian entrance porticos, triangular pediments, rusticated arcades, and slate pitched roofs bridged by the soaring 54-metre Victorian Clock Tower with four golden clock dials, open four-arch belfry, ribbed copper-patina dome, and gilded spire.",
        "w": 40.0,
        "d": 19.0,
        "height": 34.0,
        "map_scale_xz": 1.92,
        "map_scale_y": 1.15,
        "map_yaw_deg": -18.0,
        "hero_radius_m": 50.0,
    },
    "fullerton_hotel": {
        "name": "The Fullerton Hotel Singapore",
        "district": "Marina Bay",
        "typology": "Colonial Heritage",
        "address": "1 Fullerton Square, Singapore 049178",
        "lat": 1.28627,
        "lon": 103.85286,
        "osm_id": "way/46595395",
        "summary": "Monumental Shanghai-plaster Neoclassical Palladian landmark by Keys & Dowdeswell wrapped in giant-order fluted Doric colonnades over deep shaded loggias and a rusticated granite arcade base, crowned by a grand riverfront pediment, classical rooftop balustrade, glazed barrel-vault atrium roof, and the historic octagonal Fullerton Lighthouse cupola.",
        "w": 44.0,
        "d": 24.0,
        "height": 26.4,
        "map_scale_xz": 2.15,
        "map_scale_y": 1.16,
        "map_yaw_deg": -90.0,
        "hero_radius_m": 56.0,
    },
    "marina_bay_sands": {
        "name": "Marina Bay Sands",
        "district": "Marina Bay",
        "typology": "Marina Bay Icon",
        "address": "10 Bayfront Avenue, Singapore 018956",
        "lat": 1.28384,
        "lon": 103.86075,
        "osm_id": "way/116800998",
        "summary": "Moshe Safdie's three soaring asymmetric twin-leg hotel towers (each pairing a straight vertical East leg with a dramatically curved sloping West leg leaning inward above an open hollow atrium void) clad in horizontal balcony fins and blue curtain glazing, crowned by the 340 m-proportion boat-shaped Sands SkyPark with 66.5 m cantilevered observation prow, 150 m infinity pool, palm grove, and CÉ LA VI sky-pavilion.",
        "w": 66.0,
        "d": 22.0,
        "height": 64.0,
        "map_scale_xz": 3.55,
        "map_scale_y": 3.05,
        "map_yaw_deg": 121.0,
        "hero_radius_m": 155.0,
    },
    "artscience_museum": {
        "name": "ArtScience Museum",
        "district": "Marina Bay",
        "typology": "Marina Bay Icon",
        "address": "6 Bayfront Avenue, Singapore 018974",
        "lat": 1.28630,
        "lon": 103.85930,
        "osm_id": "way/827855854",
        "summary": "Moshe Safdie's 'Welcoming Hand of Singapore': ten wide asymmetric cupped white FRP lotus petals with angled skylight tips radiating around a recessed central rainwater oculus dish, hovering on ten diagonal steel struts above a circular emerald water-lily reflecting pond dotted with lily pads and a glazed waterfront entry pavilion.",
        "w": 34.0,
        "d": 34.0,
        "height": 26.0,
        "map_scale_xz": 1.55,
        "map_scale_y": 1.38,
        "map_yaw_deg": 16.0,
        "hero_radius_m": 34.0,
    },
    "esplanade": {
        "name": "Esplanade – Theatres on the Bay",
        "district": "Marina Bay",
        "typology": "Marina Bay Icon",
        "address": "1 Esplanade Drive, Singapore 038981",
        "lat": 1.28965,
        "lon": 103.85555,
        "osm_id": "way/97582570",
        "summary": "DP Architects & Michael Wilford's twin asymmetrical elongated geodesic 'Durian' theatre shells angled toward Marina Bay, densely clad in overlapping triangular aluminium sunshade spikes over blue MERO glass space-frames, rising from a glazed waterfront foyer podium and scalloped Outdoor Theatre canopy.",
        "w": 52.0,
        "d": 30.0,
        "height": 23.0,
        "map_scale_xz": 2.68,
        "map_scale_y": 1.55,
        "map_yaw_deg": -24.0,
        "hero_radius_m": 92.0,
    },
    "ocbc_centre": {
        "name": "OCBC Centre",
        "district": "Downtown Core",
        "typology": "CBD Tower",
        "address": "65 Chulia Street, Singapore 049513",
        "lat": 1.28526,
        "lon": 103.84930,
        "osm_id": "way/171999325",
        "summary": "I.M. Pei's 52-storey Brutalist 'Calculator Building' with twin monumental semicircular granite end-cores suspending three cantilevered 14-storey precast waffle-grid office mega-blocks separated by recessed dark steel X-braced transfer-truss sky-gaps above a column-free glazed banking hall.",
        "w": 34.0,
        "d": 15.0,
        "height": 62.0,
        "map_scale_xz": 1.90,
        "map_scale_y": 3.10,
        "map_yaw_deg": 27.0,
        "hero_radius_m": 44.0,
    },
    "sultan_mosque": {
        "name": "Masjid Sultan",
        "district": "Kampong Gelam",
        "typology": "Cultural Landmark",
        "address": "3 Muscat Street, Singapore 198833",
        "lat": 1.30226,
        "lon": 103.85902,
        "osm_id": "way/155990076",
        "summary": "Denis Santry's cream Indo-Saracenic Kampong Gelam sanctuary featuring a grand projecting triple-arched Muscat Street entrance portico, twin giant golden ogee onion domes ringed by iconic dark glass-bottle base collars and crescent finials, four tall octagonal minarets with twin balconies and golden cupolas, emerald louvered windows, and crenellated merlon parapets.",
        "w": 32.0,
        "d": 24.0,
        "height": 20.0,
        "map_scale_xz": 1.40,
        "map_scale_y": 1.22,
        "map_yaw_deg": -67.0,
        "hero_radius_m": 34.0,
    },
    "sri_mariamman": {
        "name": "Sri Mariamman Temple",
        "district": "Chinatown",
        "typology": "Cultural Landmark",
        "address": "244 South Bridge Road, Singapore 058793",
        "lat": 1.28270,
        "lon": 103.84520,
        "osm_id": "way/300380459",
        "summary": "Singapore's oldest Hindu temple featuring terracotta-and-white vertically striped Dravidian compound walls topped with seated sacred Nandi figures, a soaring six-tiered polychrome rajagopuram entrance pyramid encrusted with deity niches, kudu arches, barrel-vaulted sala crown and five golden kalasam finials, colonnaded mandapa hall, gilded vimana dome, and operable carved teak gates.",
        "w": 22.0,
        "d": 30.0,
        "height": 19.5,
        "map_scale_xz": 1.25,
        "map_scale_y": 1.12,
        "map_yaw_deg": 97.0,
        "hero_radius_m": 26.0,
    },
    "peoples_park_complex": {
        "name": "People's Park Complex",
        "district": "Chinatown",
        "typology": "Brutalist Modernist",
        "address": "1 Park Road, Singapore 059108",
        "lat": 1.28412,
        "lon": 103.84232,
        "osm_id": "way/44414589",
        "summary": "DP Architects' landmark 31-storey Brutalist mixed-use megastructure in bold crimson-red and white concrete waffle grids, uniting a wide stepped shopping-atrium podium with glazed skylight lanterns and landscaped roof deck to a slender residential slab pierced by mid-tower 'streets-in-the-air' sky-corridors and flanked by expressive external lift cores.",
        "w": 42.0,
        "d": 26.0,
        "height": 52.0,
        "map_scale_xz": 2.25,
        "map_scale_y": 1.92,
        "map_yaw_deg": -41.0,
        "hero_radius_m": 62.0,
    },
    "pinnacle_duxton": {
        "name": "The Pinnacle@Duxton",
        "district": "Tanjong Pagar / Duxton",
        "typology": "HDB Heartland",
        "address": "1A–1G Cantonment Road, Singapore 085101",
        "lat": 1.27680,
        "lon": 103.84140,
        "osm_id": "way/97585684",
        "summary": "ARC Studio + RSP's landmark 50-storey public housing towers featuring a staggered 'circuit-board' pixel matrix of projecting bay windows and recessed balconies, bridged by two continuous undulating landscaped skybridges at Level 26 and Level 50 with a terracotta sky-jogging track, viewing decks, sky-trees, and sculptural roof fins.",
        "w": 58.0,
        "d": 14.0,
        "height": 56.0,
        "map_scale_xz": 2.45,
        "map_scale_y": 2.68,
        "map_yaw_deg": -45.0,
        "hero_radius_m": 88.0,
    },
    "tampines_hdb_slab": {
        "name": "Blk 201A Tampines St 21 (HDB Slab Block)",
        "district": "Tampines",
        "typology": "HDB Heartland",
        "address": "201A Tampines Street 21, Singapore 521201",
        "lat": 1.35310,
        "lon": 103.95320,
        "osm_id": "way/76185179",
        "summary": "Classic 12-storey Tampines HDB slab block with an open ground-floor void deck, pilotis columns, stainless letterbox bank, operable sliding lift doors, stacked common access corridors with terracotta and blue estate colour bands, tropical sunshades, rear AC ledges, gable block-number mural, and rooftop water tanks with tilted SolarNova PV panels.",
        "w": 34.0,
        "d": 12.6,
        "height": 37.6,
        "map_scale_xz": 1.0,
        "map_scale_y": 1.0,
        "map_yaw_deg": 60.0,
        "hero_radius_m": 22.0,
    },
    "our_tampines_hub": {
        "name": "Our Tampines Hub",
        "district": "Tampines",
        "typology": "Integrated Civic Hub",
        "address": "1 Tampines Walk, Singapore 528523",
        "lat": 1.35315,
        "lon": 103.94028,
        "osm_id": "way/231670457",
        "summary": "DP Architects' flagship integrated community superblock wrapping a 5,000-seat sunken open-air FIFA football stadium bowl (Town Square) with tiered East & West grandstands, cantilevered stadium roof canopies and LED jumbotron inside four interlocking multi-level wings (Festive Plaza with ETFE canopy, Tampines Regional Library, timber-louvred sports wings, cascading green sky-terraces), topped by the Level 6 sheltered Olympic Rooftop Swimming Complex and continuous terracotta-red elevated jogging track.",
        "w": 68.0,
        "d": 74.0,
        "height": 22.4,
        "map_scale_xz": 3.00,
        "map_scale_y": 1.62,
        "map_yaw_deg": 0.0,
        "hero_radius_m": 126.0,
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
        # Authentic U-shaped Palm Court palace: main block facing Beach Rd + twin side courtyard wings
        zones = [
            MassZone("main", _rect_shifted(42.0, 13.0, 0.0, -7.5), 0.0, 14.4, role="main", roof_shape="hipped", roof_height=3.0),
            MassZone("west_wing", _rect_shifted(10.5, 16.0, -15.75, 6.0), 0.0, 14.4, role="wing", roof_shape="hipped", roof_height=2.8),
            MassZone("east_wing", _rect_shifted(10.5, 16.0, 15.75, 6.0), 0.0, 14.4, role="wing", roof_shape="hipped", roof_height=2.8),
        ]
        bands = [
            StoreyBand("base", 1, 5.2, "main"),
            StoreyBand("shaft", 1, 4.6, "main"),
            StoreyBand("crown", 1, 4.6, "main"),
            StoreyBand("base", 1, 5.2, "west_wing"),
            StoreyBand("shaft", 1, 4.6, "west_wing"),
            StoreyBand("crown", 1, 4.6, "west_wing"),
            StoreyBand("base", 1, 5.2, "east_wing"),
            StoreyBand("shaft", 1, 4.6, "east_wing"),
            StoreyBand("crown", 1, 4.6, "east_wing"),
        ]
    elif bid == "national_gallery":
        # Former Supreme Court (left) + Former City Hall (right) bridged by studioMilou golden canopy
        zones = [
            MassZone("supreme_court", _rect_shifted(30.0, 26.0, -18.0, 0.0), 0.0, 19.6, role="main", roof_shape="dome", roof_height=10.5),
            MassZone("city_hall", _rect_shifted(32.0, 26.0, 17.0, 0.0), 0.0, 19.6, role="wing", roof_shape="flat", roof_height=2.0),
        ]
        bands = [
            StoreyBand("base", 1, 5.6, "supreme_court"),
            StoreyBand("shaft", 2, 4.8, "supreme_court"),
            StoreyBand("crown", 1, 4.4, "supreme_court"),
            StoreyBand("base", 1, 5.6, "city_hall"),
            StoreyBand("shaft", 2, 4.8, "city_hall"),
            StoreyBand("crown", 1, 4.4, "city_hall"),
        ]
    elif bid == "victoria_theatre":
        zones = [
            MassZone("west_hall", _rect_shifted(15.5, 19.0, -12.25, 0.0), 0.0, 15.6, role="wing", roof_shape="gabled", roof_height=3.0),
            MassZone("east_hall", _rect_shifted(15.5, 19.0, 12.25, 0.0), 0.0, 15.6, role="wing", roof_shape="gabled", roof_height=3.0),
            MassZone("clock_tower", _rect_shifted(9.0, 9.0, 0.0, -2.2), 0.0, 34.0, role="tower", roof_shape="dome", roof_height=7.0),
        ]
        bands = [
            StoreyBand("base", 1, 5.2, "west_hall"),
            StoreyBand("shaft", 2, 5.2, "west_hall"),
            StoreyBand("base", 1, 5.2, "east_hall"),
            StoreyBand("shaft", 2, 5.2, "east_hall"),
            StoreyBand("base", 1, 5.2, "clock_tower"),
            StoreyBand("shaft", 5, 4.8, "clock_tower"),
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
        # 3 soaring towers above hotel podium; sculpted twin splayed legs + hollow atrium added in building.py
        zones = [
            MassZone("podium", fp, 0.0, 7.6, role="podium"),
            MassZone("tower_1", _rect_shifted(11.0, 10.5, -22.5, 2.5), 7.6, 62.6, role="tower"),
            MassZone("tower_2", _rect_shifted(11.0, 10.5, 0.0, 2.5), 7.6, 62.6, role="tower"),
            MassZone("tower_3", _rect_shifted(11.0, 10.5, 22.5, 2.5), 7.6, 62.6, role="tower"),
        ]
        bands = [
            StoreyBand("podium", 2, 3.8, "podium"),
            StoreyBand("shaft", 11, 5.0, "tower_1", z_start=7.6),
            StoreyBand("shaft", 11, 5.0, "tower_2", z_start=7.6),
            StoreyBand("shaft", 11, 5.0, "tower_3", z_start=7.6),
        ]
    elif bid == "artscience_museum":
        zones = [MassZone("main", _rect(13.0, 13.0), 0.0, 11.0, role="main", roof_shape="curved", roof_height=15.0)]
        bands = [
            StoreyBand("base", 1, 4.2, "main"),
            StoreyBand("shaft", 2, 3.4, "main"),
        ]
    elif bid == "esplanade":
        zones = [MassZone("main", fp, 0.0, 9.2, role="podium", roof_shape="dome", roof_height=14.0)]
        bands = [
            StoreyBand("base", 1, 4.8, "main"),
            StoreyBand("shaft", 1, 4.4, "main"),
        ]
    elif bid == "ocbc_centre":
        zones = [
            MassZone("podium", fp, 0.0, 8.0, role="podium"),
            MassZone("block_1", _rect(28.0, 13.4), 10.8, 25.6, role="tower"),
            MassZone("block_2", _rect(28.0, 13.4), 28.6, 43.4, role="tower"),
            MassZone("block_3", _rect(28.0, 13.4), 46.4, 61.2, role="tower"),
        ]
        bands = [
            StoreyBand("base", 2, 4.0, "podium"),
            StoreyBand("shaft", 4, 3.7, "block_1", z_start=10.8),
            StoreyBand("shaft", 4, 3.7, "block_2", z_start=28.6),
            StoreyBand("crown", 4, 3.7, "block_3", z_start=46.4),
        ]
    elif bid == "sultan_mosque":
        zones = [MassZone("main", fp, 0.0, 14.0, role="main", roof_shape="dome", roof_height=12.0)]
        bands = [
            StoreyBand("base", 1, 5.4, "main"),
            StoreyBand("shaft", 2, 4.3, "main"),
        ]
    elif bid == "sri_mariamman":
        zones = [
            MassZone("sanctum", _rect_shifted(18.0, 21.0, 0.0, 2.5), 0.0, 8.8, role="main"),
            MassZone("gopuram_base", _rect_shifted(9.0, 5.8, 0.0, -11.5), 0.0, 9.6, role="tower"),
        ]
        bands = [
            StoreyBand("base", 1, 4.8, "sanctum"),
            StoreyBand("crown", 1, 4.0, "sanctum"),
            StoreyBand("base", 2, 4.8, "gopuram_base"),
        ]
    elif bid == "peoples_park_complex":
        # Wide stepped Brutalist shopping podium + slender residential slab with mid-tower sky-corridor gap
        zones = [
            MassZone("podium", fp, 0.0, 14.4, role="podium"),
            MassZone("slab_lower", _rect_shifted(36.0, 10.6, 0.0, 4.5), 14.4, 30.4, role="tower"),
            MassZone("slab_upper", _rect_shifted(36.0, 10.6, 0.0, 4.5), 33.2, 52.4, role="tower"),
        ]
        bands = [
            StoreyBand("podium", 4, 3.6, "podium"),
            StoreyBand("shaft", 5, 3.2, "slab_lower", z_start=14.4),
            StoreyBand("shaft", 5, 3.2, "slab_upper", z_start=33.2),
            StoreyBand("crown", 1, 3.2, "slab_upper"),
        ]
    elif bid == "pinnacle_duxton":
        # 5 slender linked towers bridged by continuous undulating L26 & L50 skybridges
        xs = (-24.0, -12.0, 0.0, 12.0, 24.0)
        zones = [
            MassZone(f"tower_{chr(97 + i)}", _rect_shifted(8.6, 11.4, x, 0.0), 0.0, 54.4, role="tower")
            for i, x in enumerate(xs)
        ]
        bands = []
        for i in range(5):
            zn = f"tower_{chr(97 + i)}"
            bands.extend([
                StoreyBand("void_deck", 1, 4.8, zn),
                StoreyBand("shaft", 14, 3.3, zn),
                StoreyBand("crown", 1, 3.4, zn),
            ])
    elif bid == "tampines_hdb_slab":
        zones = [MassZone("main", fp, 0.0, 37.6, role="main", roof_shape="flat")]
        bands = [
            StoreyBand("void_deck", 1, 4.6, "main"),
            StoreyBand("shaft", 10, 3.0, "main"),
            StoreyBand("crown", 1, 3.0, "main"),
        ]
    elif bid == "our_tampines_hub":
        # Authentic DP Architects Our Tampines Hub: 4 interlocking perimeter wings wrapping
        # a genuine OPEN-AIR CENTRAL 5,000-seat FIFA football stadium court (Town Square)!
        # Outer envelope: 68 m (X) x 74 m (Y); Open central stadium bowl: 36 m (X) x 44 m (Y)
        zones = [
            MassZone("north_festive", _rect_shifted(68.0, 15.0, 0.0, -29.5), 0.0, 18.0, role="podium"),
            MassZone("south_library", _rect_shifted(68.0, 15.0, 0.0, 29.5), 0.0, 22.0, role="podium"),
            MassZone("west_aquatic", _rect_shifted(16.0, 44.0, -26.0, 0.0), 0.0, 22.0, role="wing"),
            MassZone("east_sports", _rect_shifted(16.0, 44.0, 26.0, 0.0), 0.0, 18.0, role="wing"),
        ]
        bands = [
            StoreyBand("base", 1, 5.2, "north_festive"),
            StoreyBand("podium", 3, 4.267, "north_festive"),
            StoreyBand("base", 1, 5.2, "south_library"),
            StoreyBand("podium", 4, 4.2, "south_library"),
            StoreyBand("base", 1, 5.2, "west_aquatic"),
            StoreyBand("podium", 4, 4.2, "west_aquatic"),
            StoreyBand("base", 1, 5.2, "east_sports"),
            StoreyBand("podium", 3, 4.267, "east_sports"),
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
        source="osm+onemap+web-arch+gemini-4-neon-cli",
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
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import (
    add_bracketed_cornice, add_five_foot_way, add_louvered_shutters,
    add_pitched_terracotta_roof, shape_baluster,
)

HERE = Path(__file__).parent


def add_shophouse_pilasters(b: Building) -> None:
    """Classical fluted Corinthian pilasters, ceramic majolica tile dados & curved gable parapets."""
    white = SG_MATERIALS["colonial_white"]
    for st in b.storeys[1:]:
        edge = st.primary_edge("front")
        for i in range(4):
            u = 0.03 + 0.94 * (i / 3.0)
            sl = wall_slot(st, "front", u, st.floor_z, 0.24, st.height, "pilaster", edge=edge)
            pil = gm.merge(
                gm.translate(gm.box(0.30, 0.16, 0.24), (0, 0.08, 0.12)),
                gm.translate(gm.box(0.20, 0.11, st.height - 0.48), (0, 0.055, st.height * 0.5)),
                gm.translate(gm.box(0.32, 0.18, 0.24), (0, 0.09, st.height - 0.12)),
            )
            b.attach(f"pilaster_s{st.index}_{i}", place_into(sl, pil), white, level=4, semantic_class="column_arch", storey_index=st.index)
        fsl = wall_slot(st, "front", 0.5, st.floor_z, edge.length, 0.22, "stringcourse", edge=edge)
        b.attach(
            f"stringcourse_s{st.index}",
            place_into(fsl, gm.translate(gm.box(edge.length + 0.14, 0.20, 0.22), (0, 0.09, 0.11))),
            white, level=4, semantic_class="cornice", storey_index=st.index,
        )
        b.attach(
            f"dado_tile_s{st.index}",
            place_into(fsl, gm.translate(gm.box(edge.length - 0.3, 0.06, 0.62), (0, 0.035, 0.54))),
            SG_MATERIALS["tile_ceramic"], level=5, semantic_class="ornament", storey_index=st.index,
        )
    # Straits Eclectic curved parapet party-walls framing the clay roof
    rsl = roof_slot(b)
    cx, cy, z0 = rsl.center
    for idx, sx in enumerate((-3.08, 3.08)):
        pw = gm.translate(gm.box(0.26, 15.8, 0.95), (cx + sx, cy, z0 + 0.47))
        b.attach(f"party_wall_parapet_{idx}", pw, white, level=4, semantic_class="parapet")


def add_shophouse_balustrade(b: Building) -> None:
    """Second-storey front veranda balustrade with revolved Straits balusters."""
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
        place_into(rsl, gm.translate(gm.box(edge.length, 0.22, 0.12), (0, 1.55, 0.06))),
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
    sl = wall_slot(b.storeys[0], "front", 0.5, b.storeys[0].floor_z + 3.25, 2.4, 0.58, "sign")
    b.attach("heritage_signboard", place_into(sl, gm.translate(gm.box(2.4, 0.10, 0.58), (0, 1.72, 0.29))), SG_MATERIALS["sign_red"], level=5, semantic_class="sign", storey_index=0)
    b.attach("heritage_sign_frame", place_into(sl, gm.translate(gm.box(2.54, 0.06, 0.68), (0, 1.68, 0.29))), SG_MATERIALS["gold_dome"], level=5, semantic_class="ornament", storey_index=0)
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
    # Iconic Koon Seng Road pastel candy trio: mint green, dusty rose pink, baby blue
    palettes = {
        "unit_left": (SG_MATERIALS["shophouse_mint"], SG_MATERIALS["shutter_green"]),
        "unit_mid": (SG_MATERIALS["shophouse_pink"], SG_MATERIALS["shutter_blue"]),
        "unit_right": (SG_MATERIALS["shophouse_blue"], SG_MATERIALS["shutter_green"]),
    }
    white = SG_MATERIALS["colonial_white"]
    for zn, (wall_mat, shut_mat) in palettes.items():
        sts = b.storeys_by_zone(zn)
        for st in sts:
            st.set_wall_material(wall_mat)
        add_louvered_shutters(b, storeys=sts[1:], side="front", bays=3, with_fanlight=True, shutter_material=shut_mat, name_prefix=f"{zn}_win")
        add_bracketed_cornice(b, storey=sts[-1], side="front", projection=0.40, bracket_count=7, name_prefix=f"{zn}_cornice")
        add_pitched_terracotta_roof(b, zone_name=zn, pitch_height=2.5, eave_overhang=0.44, with_jack_roof=True, name_prefix=f"{zn}_roof")
        # Classical white pilasters, plaster festoons & majolica dadoes on upper storeys
        for st in sts[1:]:
            edge = st.primary_edge("front")
            pils = []
            for i in range(4):
                u = 0.04 + 0.92 * (i / 3.0)
                sl = wall_slot(st, "front", u, st.floor_z, 0.22, st.height, "pil", edge=edge)
                pils.append(place_into(sl, gm.translate(gm.box(0.20, 0.11, st.height), (0, 0.055, st.height * 0.5))))
            b.attach(f"{zn}_pilasters_s{st.index}", gm.merge(*pils), white, level=4, semantic_class="column_arch", storey_index=st.index)
            fsl = wall_slot(st, "front", 0.5, st.floor_z, edge.length, 0.55, "dado", edge=edge)
            b.attach(f"{zn}_upper_dado_s{st.index}", place_into(fsl, gm.translate(gm.box(edge.length - 0.25, 0.06, 0.52), (0, 0.03, 0.36))), SG_MATERIALS["tile_ceramic"], level=5, semantic_class="ornament", storey_index=st.index)
        # Ground-floor five-foot way piers, soffit & majolica tile dado
        st0 = sts[0]
        edge = st0.primary_edge("front")
        for i in range(4):
            u = 0.04 + 0.92 * (i / 3.0)
            sl = wall_slot(st0, "front", u, st0.floor_z, 0.36, st0.height - 0.2, "pier", edge=edge)
            b.attach(f"{zn}_five_foot_pier_{i}", place_into(sl, gm.translate(gm.box(0.38, 0.38, st0.height - 0.2), (0, 1.55, (st0.height - 0.2) * 0.5))), white, level=4, semantic_class="column_arch", storey_index=st0.index)
        fsl = wall_slot(st0, "front", 0.5, st0.floor_z, edge.length, st0.height, "arcade", edge=edge)
        b.attach(f"{zn}_five_foot_soffit", place_into(fsl, gm.translate(gm.box(edge.length, 1.85, 0.26), (0, 0.9, st0.height - 0.13))), white, level=4, semantic_class="storefront", storey_index=st0.index)
        b.attach(f"{zn}_dado", place_into(fsl, gm.translate(gm.box(edge.length - 0.2, 0.08, 0.95), (0, 0.04, 0.55))), SG_MATERIALS["tile_ceramic"], level=5, semantic_class="ornament", storey_index=st0.index)
    add_five_foot_way(b, side="front", bays=3, arcade_depth=1.55, name_prefix="left_five_foot_way")
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(9)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("roof")
    return ctx.report()
''',

    "raffles_hotel": '''"""Raffles Hotel Singapore — U-Shaped Neo-Renaissance Colonial Palace & Palm Court."""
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
    """Two-tier white colonial arched verandas with turned balusters along the Main Block & Wings."""
    white = SG_MATERIALS["colonial_white"]
    for st in b.storeys_by_zone("main")[1:]:
        edge = st.primary_edge("front")
        n_bays = 10
        fsl = wall_slot(st, "front", 0.5, st.floor_z, edge.length, st.height, "veranda", edge=edge)
        b.attach(f"veranda_deck_s{st.index}", place_into(fsl, gm.translate(gm.box(edge.length, 2.4, 0.24), (0, 1.2, 0.12))), white, level=4, semantic_class="balcony", storey_index=st.index)
        cols = []
        for i in range(n_bays + 1):
            u = 0.02 + 0.96 * (i / n_bays)
            sl = wall_slot(st, "front", u, st.floor_z, 0.44, st.height - 0.2, "col", edge=edge)
            col = gm.merge(
                gm.translate(gm.box(0.48, 0.48, 0.42), (0, 2.1, 0.21)),
                gm.translate(gm.cylinder(0.18, st.height - 0.78, sections=14, center=False), (0, 2.1, 0.42)),
                gm.translate(gm.box(0.50, 0.50, 0.26), (0, 2.1, st.height - 0.2)),
            )
            cols.append(place_into(sl, col))
        b.attach(f"veranda_cols_s{st.index}", gm.merge(*cols), white, level=4, semantic_class="column_arch", storey_index=st.index)
        bals = []
        for k in range(36):
            u = 0.03 + 0.94 * (k / 35.0)
            sl = wall_slot(st, "front", u, st.floor_z + 0.24, 0.12, 0.78, "bal", edge=edge)
            bals.append(place_into(sl, gm.translate(shape_baluster(sl, radius=0.04, sections=8), (0, 2.1, 0.0))))
        b.attach(f"veranda_balusters_s{st.index}", gm.merge(*bals), white, level=5, semantic_class="balcony", storey_index=st.index)
        b.attach(f"veranda_handrail_s{st.index}", place_into(fsl, gm.translate(gm.box(edge.length, 0.22, 0.12), (0, 2.1, 1.04))), white, level=4, semantic_class="balcony", storey_index=st.index)


def add_porte_cochere_and_palm_court(b: Building) -> None:
    """Iconic cast-iron porte-cochère, central Palladian pediment & landscaped Palm Court courtyard."""
    st0 = b.storeys_by_zone("main")[0]
    sl = wall_slot(st0, "front", 0.5, st0.floor_z, 10.0, st0.height, "portico")
    dark = SG_MATERIALS["steel_dark"]
    white = SG_MATERIALS["colonial_white"]
    posts = [
        gm.translate(gm.cylinder(0.16, st0.height - 0.3, sections=12, center=False), (x, y, 0.0))
        for x in (-4.4, 4.4)
        for y in (2.8, 7.2)
    ]
    canopy = gm.translate(gm.box(10.0, 5.4, 0.36), (0, 5.0, st0.height - 0.2))
    ped = gm.rotate_x(gm.extrude([(-5.0, 0.0), (5.0, 0.0), (0.0, 2.2)], 0.55, center=True), 1.5708)
    ped = gm.translate(ped, (0, 7.5, st0.height))
    b.attach("porte_cochere_posts", place_into(sl, gm.merge(*posts)), dark, level=4, semantic_class="column_arch", storey_index=0)
    b.attach("porte_cochere_canopy", place_into(sl, gm.merge(canopy, ped)), white, level=4, semantic_class="awning", storey_index=0)

    # Grand central rooftop Neo-Renaissance pediment above Main Block entrance
    rsl = roof_slot(b, zone_name="main")
    cx, cy, z0 = rsl.center
    main_ped = gm.rotate_x(gm.extrude([(-6.8, 0.0), (6.8, 0.0), (0.0, 3.2)], 1.2, center=True), 1.5708)
    b.attach("raffles_central_pediment", gm.translate(main_ped, (cx, cy - 6.8, z0 + 0.1)), white, level=4, semantic_class="cornice")

    # Iconic Palm Court garden framed by the U-shaped wings (lawn, central Victorian fountain & Traveller's Palms)
    b.attach("palm_court_lawn", gm.translate(gm.box(19.5, 14.5, 0.14), (0.0, 6.2, 0.07)), SG_MATERIALS["stadium_turf"], level=4, semantic_class="slab")
    b.attach("palm_court_paths", gm.merge(
        gm.translate(gm.box(19.8, 2.0, 0.18), (0.0, 6.2, 0.09)),
        gm.translate(gm.box(2.0, 14.8, 0.18), (0.0, 6.2, 0.09)),
    ), SG_MATERIALS["sidewalk"], level=4, semantic_class="slab")
    fountain_base = gm.merge(
        gm.translate(gm.cylinder(2.2, 0.65, sections=20, center=False), (0.0, 6.2, 0.12)),
        gm.translate(gm.cylinder(0.45, 2.1, sections=12, center=False), (0.0, 6.2, 0.5)),
        gm.translate(gm.cylinder(1.1, 0.25, sections=16, center=False), (0.0, 6.2, 2.0)),
    )
    b.attach("palm_court_fountain", fountain_base, white, level=5, semantic_class="ornament")
    b.attach("palm_court_water", gm.translate(gm.cylinder(1.9, 0.58, sections=20, center=False), (0.0, 6.2, 0.22)), SG_MATERIALS["pool_azure"], level=5, semantic_class="window")
    palms = []
    trunks = []
    for px, py in ((-6.8, 2.4), (6.8, 2.4), (-6.8, 10.0), (6.8, 10.0), (-6.8, 6.2), (6.8, 6.2)):
        trunks.append(gm.translate(gm.cylinder(0.22, 5.4, sections=8, center=False), (px, py, 0.14)))
        palms.append(gm.translate(gm.scale(gm.icosphere(2.0, subdivisions=1), (1.0, 1.0, 0.45)), (px, py, 5.8)))
    b.attach("palm_court_trunks", gm.merge(*trunks), SG_MATERIALS["teak_wood"], level=5, semantic_class="ornament")
    b.attach("palm_court_canopies", gm.merge(*palms), SG_MATERIALS["foliage_green"], level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    main_sts = b.storeys_by_zone("main")
    add_five_foot_way(b, side="front", bays=10, arcade_depth=2.2, pier_material=SG_MATERIALS["colonial_white"])
    add_veranda_colonnade(b)
    add_porte_cochere_and_palm_court(b)
    add_louvered_shutters(b, storeys=main_sts[1:], side="front", bays=10, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"])
    add_louvered_shutters(b, storeys=b.storeys_by_zone("west_wing")[1:], side="right", bays=4, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="west_court_win")
    add_louvered_shutters(b, storeys=b.storeys_by_zone("east_wing")[1:], side="left", bays=4, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="east_court_win")
    for zn in ("main", "west_wing", "east_wing"):
        sts = b.storeys_by_zone(zn)
        add_bracketed_cornice(b, storey=sts[-1], side="all", projection=0.52, bracket_count=12, name_prefix=f"{zn}_cornice")
        add_pitched_terracotta_roof(b, zone_name=zn, pitch_height=2.9, eave_overhang=0.75, with_jack_roof=(zn == "main"), name_prefix=f"{zn}_roof")
    # Corner Neo-Renaissance turret pavilions on Main Block roof
    rsl = roof_slot(b, zone_name="main")
    cx, cy, z0 = rsl.center
    for idx, sx in enumerate((-18.2, 18.2)):
        tur = gm.merge(
            gm.translate(gm.box(4.8, 4.8, 2.5), (cx + sx, cy - 4.2, z0 + 1.25)),
            gm.translate(gm.pyramid(5.3, 5.3, 2.8, top_scale=0.14), (cx + sx, cy - 4.2, z0 + 2.5)),
        )
        b.attach(f"corner_pavilion_{idx}", tur, SG_MATERIALS["terracotta_tile"], level=4, semantic_class="roof")
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(9)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("porte_cochere")
    ctx.expect_part_pattern("palm_court_fountain")
    return ctx.report()
''',

    "national_gallery": '''"""National Gallery Singapore — Former Supreme Court + City Hall + studioMilou Golden Canopy."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters

HERE = Path(__file__).parent


def add_supreme_court_portico_and_dome(b: Building) -> None:
    """Former Supreme Court: 8-column Corinthian portico, pediment & green copper rotunda dome."""
    stone = SG_MATERIALS["limestone"]
    granite = SG_MATERIALS["granite_base"]
    copper = SG_MATERIALS["copper_patina"]
    sts = b.storeys_by_zone("supreme_court")
    z_top = sts[-1].ceiling_z
    sl = wall_slot(sts[0], "front", 0.5, 0.0, 17.5, z_top, "portico")

    steps = [gm.translate(gm.box(18.5 - k * 0.45, 5.0 - k * 0.42, 0.34), (0, 2.5, 0.17 + k * 0.34)) for k in range(5)]
    b.attach("portico_steps", place_into(sl, gm.merge(*steps)), granite, level=4, semantic_class="slab", storey_index=sts[0].index)

    col_h = z_top - 2.4
    cols = []
    for i in range(8):
        x = -7.3 + i * (14.6 / 7.0)
        cols.append(gm.merge(
            gm.translate(gm.box(1.10, 1.10, 0.62), (x, 4.1, 1.7 + 0.31)),
            gm.translate(gm.frustum(0.44, 0.38, col_h - 1.4, sections=14, center=False), (x, 4.1, 2.32)),
            gm.translate(gm.frustum(0.40, 0.62, 0.90, sections=14, center=False), (x, 4.1, 2.32 + col_h - 1.4)),
        ))
    b.attach("corinthian_columns", place_into(sl, gm.merge(*cols)), stone, level=4, semantic_class="column_arch")

    ent = gm.translate(gm.box(18.0, 4.8, 1.35), (0, 2.3, z_top - 0.4))
    ped = gm.rotate_x(gm.extrude([(-9.2, 0.0), (9.2, 0.0), (0.0, 4.2)], 4.4, center=True), 1.5708)
    b.attach("portico_pediment", place_into(sl, gm.merge(ent, gm.translate(ped, (0, 2.3, z_top + 0.25)))), stone, level=4, semantic_class="cornice")

    # Iconic green copper-patina Rotunda Dome & cupola lantern
    rsl = roof_slot(b, zone_name="supreme_court")
    cx, cy, z0 = rsl.center
    plinth = gm.translate(gm.box(15.2, 15.2, 2.8), (cx, cy, z0 + 1.4))
    drum = gm.translate(gm.cylinder(6.4, 4.8, sections=24, center=False), (cx, cy, z0 + 2.8))
    drum_cols = []
    import math
    for k in range(16):
        a = 2.0 * math.pi * k / 16.0
        drum_cols.append(gm.translate(gm.cylinder(0.26, 4.6, sections=8, center=False), (cx + 6.65 * math.cos(a), cy + 6.65 * math.sin(a), z0 + 2.9)))
    b.attach("rotunda_drum", gm.merge(plinth, drum, *drum_cols), stone, level=4, semantic_class="roof")
    dome = gm.translate(gm.dome(6.5, 6.4, sections=28, rings=14), (cx, cy, z0 + 7.5))
    lantern = gm.merge(
        gm.translate(gm.cylinder(1.45, 2.0, sections=14, center=False), (cx, cy, z0 + 13.7)),
        gm.translate(gm.dome(1.5, 1.55, sections=14, rings=8), (cx, cy, z0 + 15.7)),
    )
    b.attach("rotunda_copper_dome", gm.merge(dome, lantern), copper, level=4, semantic_class="roof")

    # Operable grand bronze Supreme Court entrance doors
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(sts[0], "front", 0.5 + sgn * 0.045, 1.7, 1.45, 3.6, "door")
        leaf = gm.translate(gm.box(1.45, 0.14, 3.6), (-sgn * 0.725, 0.08, 1.8))
        b.attach_movable(
            f"supreme_court_door_{idx}", place_into(dsl, leaf), SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=sts[0].index,
        )


def add_city_hall_colonnade_and_golden_canopy(b: Building) -> None:
    """Former City Hall 18-column Padang colonnade + studioMilou draped golden filigree rooftop canopy."""
    stone = SG_MATERIALS["limestone"]
    granite = SG_MATERIALS["granite_base"]
    gold = SG_MATERIALS["gold_filigree"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    sts = b.storeys_by_zone("city_hall")
    z_top = sts[-1].ceiling_z
    sl = wall_slot(sts[0], "front", 0.5, 0.0, 31.0, z_top, "city_hall_portico")

    # Monumental full-width ceremonial granite steps facing the Padang
    ch_steps = [gm.translate(gm.box(31.5 - k * 0.35, 5.2 - k * 0.45, 0.34), (0, 2.6, 0.17 + k * 0.34)) for k in range(6)]
    b.attach("city_hall_grand_steps", place_into(sl, gm.merge(*ch_steps)), granite, level=4, semantic_class="slab", storey_index=sts[0].index)

    # Iconic 18 giant-order Corinthian columns across City Hall facade
    col_h = z_top - 2.8
    cols = []
    for i in range(18):
        x = -14.4 + i * (28.8 / 17.0)
        cols.append(gm.merge(
            gm.translate(gm.box(0.86, 0.86, 0.55), (x, 3.6, 2.04 + 0.275)),
            gm.translate(gm.frustum(0.36, 0.31, col_h - 1.2, sections=10, center=False), (x, 3.6, 2.58)),
            gm.translate(gm.frustum(0.33, 0.50, 0.72, sections=10, center=False), (x, 3.6, 2.58 + col_h - 1.2)),
        ))
    b.attach("city_hall_18_columns", place_into(sl, gm.merge(*cols)), stone, level=4, semantic_class="column_arch")
    b.attach("city_hall_entablature", place_into(sl, gm.translate(gm.box(31.6, 4.2, 1.45), (0, 2.0, z_top - 0.35))), stone, level=4, semantic_class="cornice")

    # studioMilou's dramatic draped golden filigree canopy uniting Supreme Court & City Hall over the Padang Atrium
    canopy_z = z_top + 2.4
    # Branching sculptural golden tree-columns inside the central gap (x = -1.5..+0.5)
    tree_cols = []
    for ty in (-9.0, -3.0, 3.0, 9.0):
        tree_cols.append(gm.translate(gm.cylinder(0.42, canopy_z, sections=10, center=False), (-1.0, ty, 0.0)))
        tree_cols.append(gm.translate(gm.frustum(0.45, 2.4, 3.8, sections=10, center=False), (-1.0, ty, canopy_z - 3.8)))
    b.attach("gallery_tree_columns", gm.merge(*tree_cols), gold, level=4, semantic_class="column_arch")
    # Draped undulating golden filigree aluminum veil + skylight glass roof + skybridge link
    veil_strips = []
    for k in range(12):
        vx = -6.5 + k * 2.2
        vz = canopy_z + (0.65 if k in (2, 3, 4, 8, 9) else 0.0)
        veil_strips.append(gm.translate(gm.box(2.05, 26.5, 0.38), (vx, 0.0, vz)))
    b.attach("gallery_golden_filigree_canopy", gm.merge(*veil_strips), gold, level=4, semantic_class="roof")
    b.attach("gallery_atrium_skylight", gm.translate(gm.box(26.0, 25.0, 0.18), (6.0, 0.0, canopy_z - 0.35)), glass, level=4, semantic_class="window")
    b.attach("gallery_skybridge", gm.translate(gm.box(5.6, 4.2, 0.65), (-1.0, 0.0, 12.2)), gold, level=4, semantic_class="balcony")
    # Rooftop reflection pool on City Hall roof deck
    b.attach("gallery_rooftop_pool", gm.translate(gm.box(14.0, 8.0, 0.25), (17.0, -2.0, z_top + 0.14)), SG_MATERIALS["pool_azure"], level=5, semantic_class="window")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for zn in ("supreme_court", "city_hall"):
        sts = b.storeys_by_zone(zn)
        sts[0].set_wall_material(SG_MATERIALS["granite_base"])
        for st in sts[1:]:
            st.set_wall_material(SG_MATERIALS["limestone"])
        add_louvered_shutters(b, storeys=sts[1:], side="front", bays=7, with_fanlight=True, shutter_material=SG_MATERIALS["steel_dark"], name_prefix=f"{zn}_win")
        add_bracketed_cornice(b, storey=sts[-1], side="all", projection=0.62, height=0.58, bracket_count=14, material=SG_MATERIALS["limestone"], name_prefix=f"{zn}_cornice")
    add_supreme_court_portico_and_dome(b)
    add_city_hall_colonnade_and_golden_canopy(b)
    b.add_elevator(xy=(-18.0, 4.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(8)
    ctx.expect_articulated(min_count=10)
    ctx.expect_part_pattern("rotunda_copper_dome")
    ctx.expect_part_pattern("corinthian_columns")
    ctx.expect_part_pattern("gallery_golden_filigree_canopy")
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


def add_palladian_porticos(b: Building) -> None:
    """Matching fluted Corinthian porticos & triangular pediments on both Theatre & Concert Hall."""
    white = SG_MATERIALS["colonial_white"]
    granite = SG_MATERIALS["granite_base"]
    for zn in ("west_hall", "east_hall"):
        sts = b.storeys_by_zone(zn)
        z_top = sts[-1].ceiling_z
        sl = wall_slot(sts[0], "front", 0.5, 0.0, 12.0, z_top, f"{zn}_portico")
        steps = [gm.translate(gm.box(12.4 - k * 0.4, 3.8 - k * 0.4, 0.28), (0, 1.9, 0.14 + k * 0.28)) for k in range(4)]
        cols = []
        for i in range(6):
            x = -5.0 + i * 2.0
            cols.append(gm.merge(
                gm.translate(gm.box(0.72, 0.72, 0.48), (x, 3.1, 1.12 + 0.24)),
                gm.translate(gm.frustum(0.30, 0.26, z_top - 2.3, sections=12, center=False), (x, 3.1, 1.60)),
                gm.translate(gm.box(0.76, 0.76, 0.45), (x, 3.1, z_top - 0.55)),
            ))
        ent = gm.translate(gm.box(12.2, 3.6, 0.95), (0, 1.8, z_top - 0.15))
        ped = gm.rotate_x(gm.extrude([(-6.2, 0.0), (6.2, 0.0), (0.0, 2.8)], 3.4, center=True), 1.5708)
        b.attach(f"{zn}_portico_steps", place_into(sl, gm.merge(*steps)), granite, level=4, semantic_class="slab")
        b.attach(f"{zn}_portico_cols", place_into(sl, gm.merge(*cols, ent, gm.translate(ped, (0, 1.8, z_top + 0.30)))), white, level=4, semantic_class="column_arch")
    # Connecting classical colonnade bridge between the two halls behind the Clock Tower
    b.attach("victoria_central_bridge", gm.translate(gm.box(10.0, 11.0, 13.5), (0.0, 2.8, 6.75)), white, level=4, semantic_class="wall")


def add_clock_tower_crown(b: Building) -> None:
    """Soaring 54 m Victoria Clock Tower: corner pilasters, 4 golden clock dials, arched belfry & copper cupola."""
    rsl = roof_slot(b, zone_name="clock_tower")
    cx, cy, z0 = rsl.center
    white = SG_MATERIALS["colonial_white"]
    gold = SG_MATERIALS["gold_dome"]
    copper = SG_MATERIALS["copper_patina"]
    dark = SG_MATERIALS["steel_dark"]

    # Expressive classical corner pilasters + mid-shaft cornice bands up the tower
    pils = [
        gm.translate(gm.box(0.85, 0.85, z0), (cx + dx, cy + dy, z0 * 0.5))
        for dx in (-4.4, 4.4)
        for dy in (-4.4, 4.4)
    ]
    bands = [gm.translate(gm.box(9.8, 9.8, 0.45), (cx, cy, bz)) for bz in (15.6, 22.0, 28.4)]
    b.attach("clock_tower_pilasters", gm.merge(*pils, *bands), white, level=4, semantic_class="column_arch")

    st_top = b.storeys_by_zone("clock_tower")[-1]
    for side in ("front", "right", "back", "left"):
        sl = wall_slot(st_top, side, 0.5, st_top.floor_z + st_top.height * 0.5, 3.2, 3.2, "clock")
        ring = gm.rotate_x(gm.cylinder(1.65, 0.24, sections=24), 1.5708)
        face = gm.rotate_x(gm.cylinder(1.42, 0.28, sections=24), 1.5708)
        hand1 = gm.translate(gm.box(0.14, 0.34, 1.12), (0, 0.06, 0.38))
        hand2 = gm.translate(gm.rotate_y(gm.box(0.12, 0.34, 0.82), 1.1), (0.32, 0.06, 0.14))
        b.attach(f"clock_ring_{side}", place_into(sl, ring), gold, level=5, semantic_class="sign", storey_index=st_top.index)
        b.attach(f"clock_face_{side}", place_into(sl, face), white, level=5, semantic_class="sign", storey_index=st_top.index)
        b.attach(f"clock_hand_{side}", place_into(sl, gm.merge(hand1, hand2)), dark, level=5, semantic_class="sign", storey_index=st_top.index)

    belfry_cols = [
        gm.translate(gm.cylinder(0.32, 4.0, sections=12, center=False), (cx + dx, cy + dy, z0))
        for dx in (-2.7, 0.0, 2.7)
        for dy in (-2.7, 2.7)
        if not (dx == 0.0 and dy == 0.0)
    ]
    belfry_cap = gm.translate(gm.box(6.8, 6.8, 0.60), (cx, cy, z0 + 4.25))
    cupola = gm.translate(gm.dome(3.1, 3.6, sections=22, rings=10), (cx, cy, z0 + 4.5))
    spire = gm.translate(gm.cone(0.34, 4.2, sections=12), (cx, cy, z0 + 8.0))
    b.attach("belfry_structure", gm.merge(*belfry_cols, belfry_cap), white, level=4, semantic_class="column_arch")
    b.attach("belfry_cupola", gm.merge(cupola, spire), copper, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    for zn in ("west_hall", "east_hall"):
        sts = b.storeys_by_zone(zn)
        add_louvered_shutters(b, storeys=sts[1:], side="front", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix=f"{zn}_win")
        add_bracketed_cornice(b, storey=sts[-1], side="all", projection=0.52, bracket_count=10, name_prefix=f"{zn}_cornice")
        add_pitched_terracotta_roof(b, zone_name=zn, pitch_height=2.9, eave_overhang=0.55, with_jack_roof=False, roof_material=SG_MATERIALS["roof_slate"], name_prefix=f"{zn}_roof")
    add_palladian_porticos(b)
    add_bracketed_cornice(b, storey=b.storeys_by_zone("clock_tower")[-1], side="all", projection=0.58, bracket_count=8, name_prefix="tower_cornice")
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

    "fullerton_hotel": '''"""The Fullerton Hotel Singapore — Monumental Palladian Landmark & Fullerton Lighthouse."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters, shape_baluster

HERE = Path(__file__).parent


def add_doric_colonnade_and_lighthouse(b: Building) -> None:
    """Giant-order fluted Doric colonnade, riverfront pediment, rooftop balustrade, atrium vault & historic Lighthouse."""
    stone = SG_MATERIALS["limestone"]
    copper = SG_MATERIALS["copper_patina"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    z0 = b.storeys[1].floor_z
    z1 = b.storeys[-2].ceiling_z
    col_h = z1 - z0
    for side, count in (("front", 13), ("back", 13), ("right", 7), ("left", 7)):
        edge = b.storeys[1].primary_edge(side)
        cols = []
        for i in range(count):
            u = 0.03 + 0.94 * (i / max(1, count - 1))
            sl = wall_slot(b.storeys[1], side, u, z0, 0.95, col_h, "doric", edge=edge)
            col = gm.merge(
                gm.translate(gm.box(1.08, 1.08, 0.58), (0, 0.72, 0.29)),
                gm.translate(gm.frustum(0.43, 0.36, col_h - 1.18, sections=14, center=False), (0, 0.72, 0.58)),
                gm.translate(gm.box(1.12, 1.12, 0.56), (0, 0.72, col_h - 0.28)),
            )
            cols.append(place_into(sl, col))
        b.attach(f"doric_colonnade_{side}", gm.merge(*cols), stone, level=4, semantic_class="column_arch")

    # Grand riverfront pediment + continuous rooftop classical balustrade
    z_roof = b.storeys[-1].ceiling_z
    sl = wall_slot(b.storeys[-1], "front", 0.5, z_roof, 16.5, 4.0, "pediment")
    ped = gm.rotate_x(gm.extrude([(-8.2, 0.0), (8.2, 0.0), (0.0, 3.8)], 1.4, center=True), 1.5708)
    b.attach("fullerton_pediment", place_into(sl, gm.translate(ped, (0, 0.65, 0.1))), stone, level=4, semantic_class="cornice")

    rsl = roof_slot(b)
    cx, cy, rz = rsl.center
    # Rooftop classical parapet balustrade around perimeter
    parapets = [
        gm.translate(gm.box(44.2, 0.65, 1.35), (cx, cy - 11.7, rz + 0.68)),
        gm.translate(gm.box(44.2, 0.65, 1.35), (cx, cy + 11.7, rz + 0.68)),
        gm.translate(gm.box(0.65, 24.0, 1.35), (cx - 21.7, cy, rz + 0.68)),
        gm.translate(gm.box(0.65, 24.0, 1.35), (cx + 21.7, cy, rz + 0.68)),
    ]
    b.attach("fullerton_roof_balustrade", gm.merge(*parapets), stone, level=4, semantic_class="parapet")

    # Glazed barrel-vaulted central atrium skylight roof
    vault = gm.rotate_y(gm.cylinder(5.2, 22.0, sections=18, center=True), 1.5708)
    b.attach("fullerton_atrium_vault", gm.translate(vault, (cx, cy, rz + 0.4)), glass, level=4, semantic_class="roof")

    # Historic octagonal Fullerton Lighthouse cupola overlooking Marina Bay
    lh_drum = gm.translate(gm.cylinder(3.4, 3.8, sections=8, center=False), (cx, cy - 5.2, rz))
    lh_lantern = gm.translate(gm.cylinder(2.2, 2.2, sections=8, center=False), (cx, cy - 5.2, rz + 3.8))
    lh_dome = gm.translate(gm.dome(2.4, 2.8, sections=16, rings=8), (cx, cy - 5.2, rz + 6.0))
    b.attach("fullerton_lighthouse_drum", lh_drum, stone, level=4, semantic_class="roof")
    b.attach("fullerton_lighthouse_glass", lh_lantern, glass, level=5, semantic_class="window")
    b.attach("fullerton_lighthouse_cupola", lh_dome, copper, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    b.storeys[0].set_wall_material(SG_MATERIALS["granite_base"])
    for st in b.storeys[1:]:
        st.set_wall_material(SG_MATERIALS["limestone"])
    add_doric_colonnade_and_lighthouse(b)
    add_louvered_shutters(b, storeys=b.storeys[1:5], side="front", bays=11, with_fanlight=False, shutter_material=SG_MATERIALS["steel_dark"])
    add_louvered_shutters(b, storeys=b.storeys[1:5], side="right", bays=6, with_fanlight=False, shutter_material=SG_MATERIALS["steel_dark"], name_prefix="side_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.76, height=0.68, bracket_count=18, material=SG_MATERIALS["limestone"])
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.035, 0.2, 1.4, 3.4, "door")
        b.attach_movable(
            f"fullerton_entry_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.4, 0.12, 3.4), (-sgn * 0.7, 0.06, 1.7))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=0,
        )
    b.add_elevator(xy=(0.0, 0.0), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(6)
    ctx.expect_articulated(min_count=20)
    ctx.expect_part_pattern("doric_colonnade")
    ctx.expect_part_pattern("fullerton_lighthouse")
    return ctx.report()
''',

    "marina_bay_sands": '''"""Marina Bay Sands — Moshe Safdie's 3 Asymmetric Twin-Leg Towers & 340 m Sands SkyPark."""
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


def add_asymmetric_twin_legs_and_balconies(b: Building) -> None:
    """Signature asymmetric splayed twin legs (vertical East leg + 26-deg curved sloping West leg) + horizontal balcony fins."""
    concrete = SG_MATERIALS["colonial_white"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    silver = SG_MATERIALS["aluminum_silver"]
    for idx, tx in enumerate((-22.5, 0.0, 22.5)):
        # Sweeping curved/sloping West leg leaning up to 26 deg inward from y=-11.5 at base to fuse at z=38
        # Built from 6 stepped sloped segments so the concave curve & hollow triangular atrium void read unmistakably!
        west_segs = []
        west_glass = []
        for s in range(6):
            t0 = s / 6.0
            t1 = (s + 1) / 6.0
            tm = 0.5 * (t0 + t1)
            z_mid = 7.6 + tm * 31.0
            h_seg = 31.0 / 6.0 + 0.35
            # Quadratic inward curve from y = -11.2 to y = -2.2
            y_mid = -11.2 + 9.0 * (tm ** 0.85)
            slope_dy = 9.0 * 0.85 * (max(0.08, tm) ** -0.15) / 31.0
            seg = gm.shear(gm.box(10.8, 3.8, h_seg), slope_dy, axis="y", along="z")
            west_segs.append(gm.translate(seg, (tx, y_mid, z_mid)))
            gseg = gm.shear(gm.box(9.8, 0.28, h_seg - 0.15), slope_dy, axis="y", along="z")
            west_glass.append(gm.translate(gseg, (tx, y_mid - 1.95, z_mid)))
        b.attach(f"mbs_curved_west_leg_{idx}", gm.merge(*west_segs), concrete, level=4, semantic_class="wall")
        b.attach(f"mbs_curved_leg_glass_{idx}", gm.merge(*west_glass), glass, level=4, semantic_class="curtain_wall")

        # Dense horizontal cantilevered hotel balcony bands wrapping upper merged tower & atrium link
        bands = []
        for lvl in range(12):
            bz = 12.0 + lvl * 4.4
            bands.append(gm.translate(gm.box(11.6, 11.4, 0.38), (tx, 2.5, bz)))
        # Sculpted triangular glazed atrium roof skylight linking the twin legs at podium height
        atr_roof = gm.translate(gm.rotate_x(gm.box(10.4, 6.2, 0.25), 0.25), (tx, -5.2, 8.2))
        b.attach(f"mbs_balcony_bands_{idx}", gm.merge(*bands), silver, level=4, semantic_class="balcony")
        b.attach(f"mbs_atrium_skylight_{idx}", atr_roof, glass, level=4, semantic_class="window")


def add_sands_skypark(b: Building) -> None:
    """Iconic 340 m-proportion boat-shaped Sands SkyPark with 66.5 m cantilevered prow, infinity pool & CÉ LA VI pavilion."""
    hull_mat = SG_MATERIALS["aluminum_silver"]
    deck_mat = SG_MATERIALS["teak_wood"]
    pool_mat = SG_MATERIALS["pool_azure"]
    foliage = SG_MATERIALS["foliage_green"]
    glass = SG_MATERIALS["glass_clear"]
    z_sky = 62.6

    # Sweeping asymmetric boat hull with dramatic cantilevered observation prow extending toward -X
    pts = [
        (-49.0, 0.0), (-41.0, 4.6), (-26.0, 8.2), (18.0, 8.4), (32.0, 6.0), (36.5, 0.0),
        (32.0, -6.0), (18.0, -8.4), (-26.0, -8.2), (-41.0, -4.6),
    ]
    hull_lower = gm.translate(gm.taper(gm.extrude(pts, 2.8, center=False), 1.07, axis="z"), (0, 1.5, z_sky))
    hull_deck = gm.translate(gm.extrude(pts, 0.72, center=False), (0, 1.5, z_sky + 2.8))
    # Ribbed under-hull steel trusses between towers
    ribs = [gm.translate(gm.box(1.1, 13.5, 1.8), (rx, 1.5, z_sky - 0.5)) for rx in (-34.0, -11.2, 11.2)]
    b.attach("skypark_hull", gm.merge(hull_lower, *ribs), hull_mat, level=4, semantic_class="roof")
    b.attach("skypark_deck", hull_deck, deck_mat, level=4, semantic_class="balcony")

    # 150 m-proportion azure infinity pool along the bay edge + glass observation deck railing
    pool = gm.translate(gm.box(50.0, 4.4, 0.34), (-2.0, -2.2, z_sky + 3.65))
    b.attach("skypark_infinity_pool", pool, pool_mat, level=5, semantic_class="window")
    # CÉ LA VI cantilevered white/silver sky-pavilion near the observation prow
    celavi = gm.merge(
        gm.translate(gm.box(10.5, 6.2, 3.2), (-25.0, 2.4, z_sky + 5.1)),
        gm.translate(gm.box(13.2, 8.2, 0.45), (-25.0, 2.4, z_sky + 6.9)),
    )
    b.attach("skypark_celavi_pavilion", celavi, hull_mat, level=4, semantic_class="awning")
    b.attach("skypark_prow_glass", gm.translate(gm.box(16.0, 6.8, 1.4), (-39.0, 1.5, z_sky + 4.2)), glass, level=5, semantic_class="balcony")

    # Lush rooftop tropical palm grove
    trunks = []
    crowns = []
    for x in (-14.0, -4.0, 6.0, 16.0, 25.0, 31.0):
        trunks.append(gm.translate(gm.cylinder(0.24, 3.8, sections=8, center=False), (x, 5.2, z_sky + 3.5)))
        crowns.append(gm.translate(gm.scale(gm.icosphere(2.2, subdivisions=1), (1.0, 1.0, 0.48)), (x, 5.2, z_sky + 7.5)))
    b.attach("skypark_palm_trunks", gm.merge(*trunks), SG_MATERIALS["teak_wood"], level=5, semantic_class="ornament")
    b.attach("skypark_palms", gm.merge(*crowns), foliage, level=5, semantic_class="ornament")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_asymmetric_twin_legs_and_balconies(b)
    add_curtain_wall_system(b, storeys=[s for s in b.storeys if s.role == "shaft"], sides=("front", "back"), mullion_spacing=2.4, fin_depth=0.38, glass_material=SG_MATERIALS["glass_curtain_blue"])
    add_sands_skypark(b)
    for idx, tx in enumerate((-22.5, 0.0, 22.5)):
        u = (tx + 33.0) / 66.0
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 2.2, 3.2, "door")
        b.attach_movable(
            f"mbs_lobby_door_{idx}",
            place_into(dsl, gm.translate(gm.box(2.2, 0.10, 3.2), (1.1, 0.08, 1.6))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0, upper=1.5, level=4, semantic_class="door", storey_index=0,
        )
    b.add_elevator(xy=(0.0, 2.5), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(35)
    ctx.expect_articulated(min_count=6)
    ctx.expect_part_pattern("skypark_hull")
    ctx.expect_part_pattern("skypark_infinity_pool")
    ctx.expect_part_pattern("mbs_curved_west_leg", min_count=3)
    return ctx.report()
''',

    "artscience_museum": '''"""ArtScience Museum — Moshe Safdie's 10-Petal Lotus & Central Rainwater Oculus."""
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
    """Ten wide cupped white FRP lotus petals radiating around a central oculus over a lily reflecting pond."""
    white = SG_MATERIALS["colonial_white"]
    glass = SG_MATERIALS["glass_curtain_blue"]
    pond = SG_MATERIALS["glass_curtain_emerald"]
    dark = SG_MATERIALS["granite_base"]
    steel = SG_MATERIALS["steel_dark"]

    # Circular water-lily reflecting pond with granite rim, floating emerald lily pads & entry footbridge
    b.attach("lily_pond_rim", gm.translate(gm.cylinder(17.5, 0.85, sections=40, center=False), (0, 0, 0.0)), dark, level=4, semantic_class="slab")
    b.attach("lily_pond_water", gm.translate(gm.cylinder(16.6, 0.90, sections=40, center=False), (0, 0, 0.02)), pond, level=4, semantic_class="window")
    pads = []
    for k in range(18):
        a = 2.0 * math.pi * k / 18.0 + 0.12
        r = 12.2 + 2.8 * ((k % 3) / 2.0)
        pads.append(gm.translate(gm.cylinder(0.85 + 0.25 * (k % 2), 0.10, sections=10, center=False), (r * math.cos(a), r * math.sin(a), 0.90)))
    b.attach("lily_pads", gm.merge(*pads), SG_MATERIALS["water_lily_green"], level=5, semantic_class="ornament")
    b.attach("entry_footbridge", gm.translate(gm.box(6.4, 10.5, 0.55), (0.0, -13.5, 0.95)), SG_MATERIALS["sidewalk"], level=4, semantic_class="slab")

    # Sculpted curved floating lotus dish + 10 diagonal structural steel struts + recessed rainwater oculus
    bowl = gm.translate(gm.frustum(6.8, 12.2, 6.8, sections=28, center=False), (0, 0, 1.6))
    b.attach("lotus_core_bowl", bowl, white, level=4, semantic_class="wall")
    b.attach("lotus_rainwater_oculus", gm.translate(gm.cylinder(3.2, 0.45, sections=20, center=False), (0, 0, 8.3)), glass, level=5, semantic_class="window")
    struts = []
    for i in range(10):
        ang = 2.0 * math.pi * i / 10.0
        st_m = gm.rotate_z(gm.rotate_x(gm.cylinder(0.32, 6.2, sections=8, center=False), 0.42), ang)
        struts.append(gm.translate(st_m, (7.4 * math.cos(ang), 7.4 * math.sin(ang), 0.85)))
    b.attach("lotus_steel_struts", gm.merge(*struts), steel, level=4, semantic_class="column_arch")

    # 10 wide asymmetric cupped white FRP petals (alternating tall/short fingers like Moshe Safdie's iconic hand)
    petal_heights = [16.5, 22.8, 18.2, 24.5, 20.0, 23.6, 17.4, 21.8, 19.0, 15.8]
    for i, ph in enumerate(petal_heights):
        ang = 2.0 * math.pi * i / 10.0
        rings = []
        for s in range(6):
            t = s / 5.0
            # Cupped outward sweep that curves upward near the tip
            r_out = 5.6 + 10.2 * math.sin(t * math.pi * 0.54)
            z = 4.6 + ph * (t ** 0.94)
            rx = 3.1 * (1.0 - 0.56 * (t ** 1.1))
            ry = 2.0 * (1.0 - 0.48 * t)
            ring = []
            for k in range(10):
                a = 2.0 * math.pi * k / 10.0
                lx = rx * math.cos(a)
                # Slightly flattened/cupped inner face
                ly = r_out + ry * math.sin(a) * (0.45 if math.sin(a) < 0 else 0.72)
                lz = z + ry * math.sin(a) * 0.48
                wx = lx * math.cos(ang) - ly * math.sin(ang)
                wy = lx * math.sin(ang) + ly * math.cos(ang)
                ring.append((wx, wy, lz))
            rings.append(ring)
        b.attach(f"lotus_petal_{i}", gm.loft(rings, closed_rings=True, cap_ends=True), white, level=4, semantic_class="roof")

        tip_r = 5.6 + 10.2 * math.sin(math.pi * 0.54)
        tx = -tip_r * math.sin(ang)
        ty = tip_r * math.cos(ang)
        skylight = gm.rotate_z(gm.rotate_x(gm.box(2.5, 1.9, 0.16), 0.52), ang)
        b.attach(f"lotus_skylight_{i}", gm.translate(skylight, (tx, ty, 4.6 + ph + 0.12)), glass, level=5, semantic_class="window")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_lotus_petals(b)
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.08, 0.85, 1.4, 3.0, "door")
        b.attach_movable(
            f"museum_entry_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.4, 0.08, 3.0), (-sgn * 0.7, 0.12, 1.5))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=0,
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
    """Twin elongated asymmetrical geodesic 'Durian' theatre shells densely clad in triangular aluminum spikes."""
    glass = SG_MATERIALS["glass_curtain_blue"]
    silver = SG_MATERIALS["aluminum_silver"]
    z0 = 7.8

    # Concert Hall (left) & Lyric Theatre (right) — elongated ovoid shells angled outward toward Marina Bay
    specs = (
        (-12.2, 0.8, 12.6, 10.4, 13.6, 0.20),
        (12.2, -0.8, 12.6, 10.4, 13.6, -0.20),
    )
    for idx, (cx, cy, rx, ry, rz, yaw) in enumerate(specs):
        shell = gm.rotate_z(gm.scale(gm.dome(1.0, 1.0, sections=24, rings=10), (rx, ry, rz)), yaw)
        b.attach(f"esplanade_glass_dome_{idx}", gm.translate(shell, (cx, cy, z0)), glass, level=4, semantic_class="roof")

        spikes = []
        cyaw, syaw = math.cos(yaw), math.sin(yaw)
        for r_idx in range(1, 8):
            phi = (math.pi * 0.47) * (r_idx / 7.4)
            n_seg = max(8, int(round(22 * math.cos(phi))))
            for k in range(n_seg):
                th = 2.0 * math.pi * (k + 0.5 * (r_idx % 2)) / n_seg
                lx = rx * math.cos(phi) * math.cos(th)
                ly = ry * math.cos(phi) * math.sin(th)
                px = cx + lx * cyaw - ly * syaw
                py = cy + lx * syaw + ly * cyaw
                pz = z0 + rz * math.sin(phi)
                nx0 = math.cos(phi) * math.cos(th)
                ny0 = math.cos(phi) * math.sin(th)
                nx = nx0 * cyaw - ny0 * syaw
                ny = nx0 * syaw + ny0 * cyaw
                nz = math.sin(phi)
                spike = gm.pyramid(1.95, 1.95, 1.25, top_scale=0.04)
                tilt = math.acos(max(-1.0, min(1.0, nz)))
                az = math.atan2(ny, nx)
                spike = gm.rotate_z(gm.rotate_y(spike, tilt), az)
                spikes.append(gm.translate(spike, (px, py, pz)))
        b.attach(f"esplanade_durian_spikes_{idx}", gm.merge(*spikes), silver, level=5, semantic_class="ornament")

    # Bayfront scalloped Outdoor Theatre canopy & curved waterfront terrace deck
    b.attach("esplanade_waterfront_deck", gm.translate(gm.box(50.0, 7.2, 0.55), (0.0, -17.5, 0.28)), SG_MATERIALS["sidewalk"], level=4, semantic_class="slab")
    canopy = gm.merge(
        gm.translate(gm.rotate_x(gm.box(14.0, 6.4, 0.35), -0.22), (0.0, -18.2, 5.4)),
        gm.translate(gm.cylinder(0.28, 5.2, sections=10, center=False), (-5.8, -16.4, 0.3)),
        gm.translate(gm.cylinder(0.28, 5.2, sections=10, center=False), (5.8, -16.4, 0.3)),
    )
    b.attach("esplanade_outdoor_theatre_canopy", canopy, SG_MATERIALS["etfe_canopy"], level=4, semantic_class="awning")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["granite_base"])
    add_curtain_wall_system(b, storeys=b.storeys, sides=("front", "right", "left"), mullion_spacing=2.6, fin_depth=0.25)
    add_durian_shells(b)
    for idx, u in enumerate((0.28, 0.50, 0.72)):
        dsl = wall_slot(b.storeys[0], "front", u, 0.15, 1.8, 3.2, "door")
        b.attach_movable(
            f"esplanade_foyer_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.8, 0.08, 3.2), (0.9, 0.14, 1.6))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0, upper=1.5, level=4, semantic_class="door", storey_index=0,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(2)
    ctx.expect_articulated(min_count=3)
    ctx.expect_part_pattern("esplanade_durian_spikes", min_count=2)
    return ctx.report()
''',

    "ocbc_centre": '''"""OCBC Centre — I.M. Pei's 52-Storey Brutalist 'Calculator Building' (Downtown Core, Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system, add_rooftop_water_tank

HERE = Path(__file__).parent


def add_semicircular_cores_and_waffle_grid(b: Building) -> None:
    """Twin full-height semicircular granite end-cores, recessed X-braced transfer trusses & deep precast waffle fins."""
    granite = SG_MATERIALS["sandstone"]
    dark = SG_MATERIALS["steel_dark"]
    for idx, sx in enumerate((-15.8, 15.8)):
        core = gm.translate(gm.cylinder(6.8, 63.5, sections=24, center=False), (sx, 0.0, 0.0))
        b.attach(f"ocbc_end_core_{idx}", core, granite, level=4, semantic_class="wall")
    # Recessed dark steel structural transfer sky-gaps between the 3 cantilevered 14-storey mega-blocks
    for idx, gz in enumerate((8.0, 25.6, 43.4)):
        gap = gm.translate(gm.box(24.5, 9.6, 2.8), (0.0, 0.0, gz + 1.4))
        braces = []
        for bx in (-8.0, 0.0, 8.0):
            braces.append(gm.translate(gm.rotate_y(gm.box(0.55, 10.6, 3.6), 0.78), (bx, 0.0, gz + 1.4)))
            braces.append(gm.translate(gm.rotate_y(gm.box(0.55, 10.6, 3.6), -0.78), (bx, 0.0, gz + 1.4)))
        b.attach(f"ocbc_transfer_truss_{idx}", gm.merge(gap, *braces), dark, level=4, semantic_class="wall")
    # Deep horizontal precast granite spandrel ledges creating the famous 'Calculator' button grid
    spandrels = []
    for st in b.storeys:
        if st.role in ("shaft", "crown"):
            spandrels.append(gm.translate(gm.box(28.6, 14.3, 0.58), (0.0, 0.0, st.floor_z + 0.3)))
    b.attach("ocbc_waffle_spandrels", gm.merge(*spandrels), granite, level=4, semantic_class="cornice")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["sandstone"])
    add_semicircular_cores_and_waffle_grid(b)
    add_curtain_wall_system(
        b,
        storeys=[s for s in b.storeys if s.role in ("shaft", "crown")],
        sides=("front", "back"),
        mullion_spacing=2.2,
        fin_depth=0.48,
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
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=0,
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

    "sultan_mosque": '''"""Masjid Sultan — Indo-Saracenic Kampong Gelam Sanctuary (Singapore)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_bracketed_cornice, add_louvered_shutters

HERE = Path(__file__).parent


def add_golden_onion_domes_portico_and_minarets(b: Building) -> None:
    """Twin massive golden onion domes with dark bottle-base rings, Muscat St entrance portico & 4 octagonal minarets."""
    gold = SG_MATERIALS["gold_dome"]
    cream = SG_MATERIALS["colonial_cream"]
    dark = SG_MATERIALS["steel_dark"]
    rsl = roof_slot(b)
    cx, cy, z0 = rsl.center

    # Twin giant golden ogee onion domes with iconic glass-bottle base ring & crescent finial
    for idx, dx in enumerate((-7.4, 7.4)):
        drum = gm.translate(gm.cylinder(5.0, 3.0, sections=24, center=False), (cx + dx, cy, z0))
        bottle_ring = gm.translate(gm.torus(5.15, 0.36, major_sections=28, minor_sections=10), (cx + dx, cy, z0 + 3.0))
        onion = gm.translate(gm.dome(5.2, 7.2, sections=28, rings=14, onion_factor=0.40), (cx + dx, cy, z0 + 3.1))
        finial = gm.merge(
            gm.translate(gm.cylinder(0.14, 2.5, sections=10, center=False), (cx + dx, cy, z0 + 10.6)),
            gm.translate(gm.rotate_x(gm.torus(0.55, 0.10, major_sections=14, minor_sections=6), 1.5708), (cx + dx, cy, z0 + 13.0)),
        )
        b.attach(f"sultan_drum_{idx}", drum, cream, level=4, semantic_class="roof")
        b.attach(f"sultan_bottle_ring_{idx}", bottle_ring, dark, level=5, semantic_class="ornament")
        b.attach(f"sultan_gold_dome_{idx}", gm.merge(onion, finial), gold, level=4, semantic_class="roof")

    # Grand projecting triple-arched Muscat Street entrance portico crowned by golden entrance cupola
    portico_piers = [
        gm.translate(gm.box(1.1, 1.1, 6.2), (px, -15.4, 3.1))
        for px in (-5.6, -2.0, 2.0, 5.6)
    ]
    portico_roof = gm.translate(gm.box(12.6, 4.4, 1.2), (0.0, -14.0, 6.6))
    b.attach("sultan_muscat_portico", gm.merge(*portico_piers, portico_roof), cream, level=4, semantic_class="column_arch")
    b.attach("sultan_portico_cupola", gm.translate(gm.dome(2.1, 3.0, sections=16, rings=8, onion_factor=0.35), (0.0, -14.0, 7.2)), gold, level=4, semantic_class="roof")

    # Four tall octagonal Indo-Saracenic corner minarets with twin balconies & golden cupolas
    for idx, (mx, my) in enumerate(((-15.2, -11.2), (15.2, -11.2), (15.2, 11.2), (-15.2, 11.2))):
        shaft = gm.translate(gm.cylinder(1.22, z0 + 9.4, sections=8, center=False), (mx, my, 0.0))
        bal1 = gm.translate(gm.cylinder(1.90, 0.60, sections=8, center=False), (mx, my, z0 + 2.8))
        bal2 = gm.translate(gm.cylinder(1.68, 0.55, sections=8, center=False), (mx, my, z0 + 7.2))
        cap = gm.translate(gm.dome(1.38, 2.6, sections=16, rings=8, onion_factor=0.36), (mx, my, z0 + 9.4))
        b.attach(f"minaret_shaft_{idx}", gm.merge(shaft, bal1, bal2), cream, level=4, semantic_class="column_arch")
        b.attach(f"minaret_cupola_{idx}", cap, gold, level=4, semantic_class="roof")

    # Crenelated Islamic parapet merlons along front & back roofline
    merlons = []
    for x in range(-13, 14, 2):
        for sy in (-11.8, 11.8):
            merlons.append(gm.translate(gm.pyramid(0.95, 0.45, 1.1, top_scale=0.15), (float(x), sy, z0)))
    b.attach("mosque_crenelations", gm.merge(*merlons), cream, level=5, semantic_class="parapet")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_cream"])
    add_golden_onion_domes_portico_and_minarets(b)
    add_louvered_shutters(b, storeys=b.storeys[1:], side="front", bays=7, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"])
    add_louvered_shutters(b, storeys=b.storeys[1:], side="right", bays=5, with_fanlight=True, shutter_material=SG_MATERIALS["shutter_green"], name_prefix="side_win")
    add_bracketed_cornice(b, storey=b.storeys[-1], side="all", projection=0.48, bracket_count=14, material=SG_MATERIALS["colonial_cream"])
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(b.storeys[0], "front", 0.5 + sgn * 0.045, 0.15, 1.35, 3.4, "door")
        b.attach_movable(
            f"mosque_sanctuary_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.35, 0.12, 3.4), (-sgn * 0.68, 0.08, 1.7))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.5, upper=1.5 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=0,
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

    "sri_mariamman": '''"""Sri Mariamman Temple — Polychrome 6-Tier Dravidian Gopuram & Striped Compound (Chinatown)."""
from __future__ import annotations
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, wall_slot,
)
from bsdk_v4.kernel import geometry as gm

HERE = Path(__file__).parent


def add_dravidian_gopuram_and_compound(b: Building) -> None:
    """Soaring 6-tier polychrome rajagopuram + terracotta-and-white striped compound walls with Nandi bulls."""
    cx, cy = 0.0, -11.5
    tier_mats = [
        SG_MATERIALS["shophouse_ochre"],
        SG_MATERIALS["shophouse_pink"],
        SG_MATERIALS["shophouse_teal"],
        SG_MATERIALS["shophouse_blue"],
        SG_MATERIALS["terracotta_stripe"],
        SG_MATERIALS["gold_dome"],
    ]
    z = 5.2
    for t in range(6):
        w = 8.8 - t * 0.96
        d = 5.4 - t * 0.58
        h = 2.05
        tier = gm.translate(gm.pyramid(w, d, h, top_scale=0.88), (cx, cy, z))
        cornice = gm.translate(gm.box(w + 0.38, d + 0.34, 0.24), (cx, cy, z + h - 0.1))
        b.attach(f"gopuram_tier_{t}", gm.merge(tier, cornice), tier_mats[t], level=4, semantic_class="ornament")
        # Sculpted deity niches & kudu arches on both front and back faces
        niches = []
        for sy in (-1.0, 1.0):
            for k in range(5):
                niches.append(gm.translate(gm.box(0.52, 0.34, 1.02), (cx + (-w * 0.36 + k * (w * 0.72 / 4.0)), cy + sy * d * 0.48, z + h * 0.45)))
        b.attach(f"gopuram_niches_{t}", gm.merge(*niches), SG_MATERIALS["colonial_white"], level=5, semantic_class="ornament")
        z += h

    # Barrel-vaulted golden sala crown + 5 golden kalasam finials
    sala = gm.rotate_y(gm.cylinder(1.22, 3.8, sections=16, center=True), 1.5708)
    b.attach("gopuram_sala_crown", gm.translate(sala, (cx, cy, z + 0.58)), SG_MATERIALS["gold_dome"], level=4, semantic_class="roof")
    kalasams = [gm.translate(gm.cone(0.20, 1.05, sections=10), (cx - 1.5 + k * 0.75, cy, z + 1.72)) for k in range(5)]
    b.attach("gopuram_kalasams", gm.merge(*kalasams), SG_MATERIALS["gold_dome"], level=5, semantic_class="ornament")

    # Iconic terracotta-and-white vertically striped Dravidian perimeter compound walls + seated sacred Nandi figures
    red_stripes = []
    white_walls = []
    nandis = []
    for sx in (-10.6, 10.6):
        white_walls.append(gm.translate(gm.box(0.55, 29.0, 3.6), (sx, 0.5, 1.8)))
        for k in range(12):
            ry = -12.5 + k * 2.35
            red_stripes.append(gm.translate(gm.box(0.68, 0.85, 3.55), (sx, ry, 1.8)))
            if k % 2 == 0:
                nandis.append(gm.translate(gm.box(0.75, 1.25, 0.78), (sx, ry, 3.98)))
    for side_x in (-7.6, 7.6):
        white_walls.append(gm.translate(gm.box(6.4, 0.55, 3.6), (side_x, -13.8, 1.8)))
        for dx in (-2.0, 0.0, 2.0):
            red_stripes.append(gm.translate(gm.box(0.85, 0.68, 3.55), (side_x + dx, -13.8, 1.8)))
            nandis.append(gm.translate(gm.box(1.15, 0.72, 0.78), (side_x + dx, -13.8, 3.98)))
    b.attach("compound_wall_white", gm.merge(*white_walls), SG_MATERIALS["colonial_white"], level=4, semantic_class="parapet")
    b.attach("compound_wall_stripes", gm.merge(*red_stripes), SG_MATERIALS["terracotta_stripe"], level=5, semantic_class="ornament")
    b.attach("compound_nandi_statues", gm.merge(*nandis), SG_MATERIALS["colonial_white"], level=5, semantic_class="ornament")

    # Inner tiered gilded vimana sanctum tower
    vimana = gm.merge(
        gm.translate(gm.pyramid(6.8, 6.8, 2.4, top_scale=0.78), (0.0, 4.5, 8.8)),
        gm.translate(gm.pyramid(5.0, 5.0, 2.0, top_scale=0.72), (0.0, 4.5, 11.2)),
        gm.translate(gm.dome(2.4, 2.8, sections=18, rings=8), (0.0, 4.5, 13.2)),
    )
    b.attach("sanctum_vimana_dome", vimana, SG_MATERIALS["gold_dome"], level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_cream"])
    add_dravidian_gopuram_and_compound(b)
    st_g = b.storeys_by_zone("gopuram_base")[0]
    st_g.carve_opening("front", 0.5, 0.1, 3.4, 3.8)
    for idx, sgn in enumerate((-1.0, 1.0)):
        dsl = wall_slot(st_g, "front", 0.5 + sgn * 0.18, 0.15, 1.6, 3.7, "door")
        b.attach_movable(
            f"temple_gate_{idx}",
            place_into(dsl, gm.translate(gm.box(1.6, 0.14, 3.7), (-sgn * 0.8, 0.08, 1.85))),
            SG_MATERIALS["teak_wood"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0 if sgn < 0 else -1.6, upper=1.6 if sgn < 0 else 0.0,
            level=4, semantic_class="door", storey_index=st_g.index,
        )
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(4)
    ctx.expect_articulated(min_count=2)
    ctx.expect_part_pattern("gopuram_tier", min_count=6)
    ctx.expect_part_pattern("compound_wall_stripes")
    return ctx.report()
''',

    "peoples_park_complex": '''"""People's Park Complex — DP Architects' Brutalist Mixed-Use Megastructure (Chinatown)."""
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
    # Iconic restored crimson-red & crisp white Brutalist architectural concrete palette
    ppc_red = SG_MATERIALS["ppc_red"]
    white = SG_MATERIALS["colonial_white"]
    for st in b.storeys_by_zone("podium"):
        st.set_wall_material(ppc_red)
    tower_sts = b.storeys_by_zone("slab_lower") + b.storeys_by_zone("slab_upper")
    for st in tower_sts:
        st.set_wall_material(white)

    podium_sts = b.storeys_by_zone("podium")
    add_tropical_sunshade(b, storeys=podium_sts[1:], side="front", bays=9, projection=1.05, material=white, name_prefix="podium_hood")
    add_hdb_corridor(b, storeys=tower_sts, side="front", corridor_depth=1.55, units_per_floor=7, parapet_material=white, accent_material=ppc_red, name_prefix="ppc_balcony")
    add_ac_ledge(b, storeys=tower_sts[::2], side="back", u_positions=(0.2, 0.5, 0.8))
    add_rooftop_water_tank(b, zone_name="slab_upper", tank_count=2, tank_radius=1.5, with_solar=False)

    # Signature Brutalist mid-tower "streets-in-the-air" open sky-corridor columns (z=30.4..33.2)
    sky_cols = [gm.translate(gm.box(0.85, 8.8, 2.8), (x, 4.5, 31.8)) for x in (-15.0, -7.5, 0.0, 7.5, 15.0)]
    b.attach("ppc_sky_corridor_cols", gm.merge(*sky_cols), ppc_red, level=4, semantic_class="column_arch")
    b.attach("ppc_sky_corridor_planters", gm.translate(gm.box(34.0, 1.4, 0.9), (0.0, -0.4, 30.85)), SG_MATERIALS["foliage_green"], level=5, semantic_class="ornament")

    # Expressive cantilevered external concrete lift/stair towers on slab flanks + vertical waffle fins
    for idx, sx in enumerate((-19.4, 19.4)):
        core = gm.translate(gm.box(3.2, 5.0, 41.0), (sx, 4.5, 14.4 + 20.5))
        b.attach(f"ppc_external_core_{idx}", core, ppc_red, level=4, semantic_class="wall")
    # Podium skylight atrium lanterns + podium rooftop community garden deck
    lanterns = [gm.translate(gm.pyramid(10.0, 6.2, 2.2, top_scale=0.32), (lx, -6.5, 14.4)) for lx in (-9.5, 9.5)]
    b.attach("ppc_atrium_skylight", gm.merge(*lanterns), SG_MATERIALS["glass_curtain_blue"], level=4, semantic_class="roof")
    b.attach("ppc_podium_roof_garden", gm.translate(gm.box(36.0, 3.4, 0.45), (0.0, -10.8, 14.62)), SG_MATERIALS["foliage_green"], level=4, semantic_class="ornament")
    b.add_elevator(xy=(0.0, 4.5), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(15)
    ctx.expect_articulated(min_count=10)
    ctx.expect_part_pattern("ppc_external_core", min_count=2)
    ctx.expect_part_pattern("ppc_sky_corridor_cols")
    return ctx.report()
''',

    "pinnacle_duxton": '''"""The Pinnacle@Duxton — 5 Slender Linked Towers & Dual Undulating L26/L50 Skybridges."""
from __future__ import annotations
import math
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


def add_circuit_board_bays_and_skybridges(b: Building) -> None:
    """ARC Studio's staggered 'circuit-board' bay-window pixels + dual undulating L26 & L50 landscaped skybridges."""
    concrete = SG_MATERIALS["colonial_white"]
    dark = SG_MATERIALS["steel_dark"]
    terra = SG_MATERIALS["hdb_terracotta_band"]
    foliage = SG_MATERIALS["foliage_green"]
    track = SG_MATERIALS["track_red"]

    # Staggered protruding "circuit-board" bay-window boxes on all 5 slender towers
    bays = []
    for ti, tx in enumerate((-24.0, -12.0, 0.0, 12.0, 24.0)):
        for lvl in range(2, 15):
            if (ti + lvl) % 2 == 0:
                bx = tx + (-2.1 if (lvl % 3 == 0) else 2.1)
                bays.append(gm.translate(gm.box(3.4, 1.3, 2.6), (bx, -6.1, 4.8 + lvl * 3.3)))
            if (ti + lvl) % 3 == 1:
                bays.append(gm.translate(gm.box(3.6, 1.1, 2.5), (tx, 6.0, 4.8 + lvl * 3.3)))
    b.attach("duxton_circuit_bays", gm.merge(*bays), concrete, level=4, semantic_class="balcony")

    # Two continuous undulating skybridges (L26 mid-level & L50 rooftop crown) with jogging track & sky-trees
    for label, z_br in (("mid_26f", 28.0), ("crown_50f", 54.4)):
        segs = []
        rails = []
        tracks = []
        trees = []
        for s in range(12):
            x = -27.5 + s * 5.0
            dy = 1.6 * math.sin(s * 0.72)
            segs.append(gm.translate(gm.box(5.3, 9.8, 1.45), (x, dy, z_br + 0.72)))
            rails.append(gm.translate(gm.box(5.3, 0.16, 1.25), (x, dy - 4.8, z_br + 2.0)))
            rails.append(gm.translate(gm.box(5.3, 0.16, 1.25), (x, dy + 4.8, z_br + 2.0)))
            tracks.append(gm.translate(gm.box(5.2, 2.2, 0.12), (x, dy - 2.2, z_br + 1.50)))
            if s % 2 == 1:
                trees.append(gm.translate(gm.scale(gm.icosphere(1.65, subdivisions=1), (1.0, 1.0, 0.55)), (x, dy + 2.0, z_br + 2.9)))
        b.attach(f"skybridge_deck_{label}", gm.merge(*segs), concrete, level=4, semantic_class="balcony")
        b.attach(f"skybridge_rail_{label}", gm.merge(*rails), dark, level=4, semantic_class="balcony")
        b.attach(f"skybridge_track_{label}", gm.merge(*tracks), track, level=5, semantic_class="slab")
        b.attach(f"skybridge_garden_{label}", gm.merge(*trees), foliage, level=5, semantic_class="ornament")

    # Iconic sculpted white rooftop shade fins along L50 crown
    fins = [gm.translate(gm.box(1.4, 8.8, 3.6), (fx, 0.0, 56.6)) for fx in (-24.0, -12.0, 0.0, 12.0, 24.0)]
    b.attach("duxton_crown_fins", gm.merge(*fins), terra, level=4, semantic_class="roof")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["hdb_concrete"])
    add_hdb_void_deck(b, column_spacing=4.2, column_size=0.52, lobby_width=3.6, accent_material=SG_MATERIALS["hdb_terracotta_band"])
    for zn in ("tower_a", "tower_b", "tower_c", "tower_d", "tower_e"):
        sts = b.storeys_by_zone(zn)
        sts[0].set_open_void_deck(True)
        add_curtain_wall_system(b, storeys=sts[1::2], sides=("front", "back"), mullion_spacing=2.6, fin_depth=0.30, glass_material=SG_MATERIALS["glass_curtain_emerald"], mullion_material=SG_MATERIALS["steel_dark"], name_prefix=f"{zn}_cw")
        add_tropical_sunshade(b, storeys=sts[3::4], side="front", bays=2, projection=0.80, material=SG_MATERIALS["hdb_terracotta_band"], name_prefix=f"{zn}_hood")
        add_ac_ledge(b, storeys=sts[3::5], side="back", u_positions=(0.35, 0.65), name_prefix=f"{zn}_ac")
    add_circuit_board_bays_and_skybridges(b)
    b.add_elevator(xy=(0.0, 0.0), width=2.2, depth=2.2)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(80)
    ctx.expect_articulated(min_count=6)
    ctx.expect_part_pattern("skybridge_deck", min_count=2)
    ctx.expect_part_pattern("duxton_circuit_bays")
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


def add_hdb_heartland_refinements(b: Building) -> None:
    """Oversized HDB gable block-number mural, brushed-steel void deck letterbox bank & stairwell vent louvres."""
    st = b.storeys[-2]
    sl = wall_slot(st, "right", 0.5, st.floor_z + 0.5, 4.4, 2.5, "sign")
    b.attach("hdb_block_plaque", place_into(sl, gm.translate(gm.box(4.4, 0.12, 2.5), (0, 0.08, 1.25))), SG_MATERIALS["hdb_blue_band"], level=5, semantic_class="sign", storey_index=st.index)
    # Void deck stainless-steel HDB letterbox bank & noticeboard
    b.attach("hdb_letterbox_bank", gm.translate(gm.box(3.4, 0.65, 2.0), (-5.2, -2.6, 1.0)), SG_MATERIALS["aluminum_silver"], level=5, semantic_class="storefront", storey_index=0)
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
    add_hdb_heartland_refinements(b)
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

    "our_tampines_hub": '''"""Our Tampines Hub — DP Architects' Flagship Integrated Hub, Central FIFA Stadium & Rooftop Aquatic Complex."""
from __future__ import annotations
import math
from pathlib import Path
from bsdk_v4 import (
    Building, JointType, SG_MATERIALS, TestContext, TestReport,
    assemble, load_spec, place_into, roof_slot, wall_slot,
)
from bsdk_v4.kernel import geometry as gm
from sgcity.library import add_curtain_wall_system, add_rooftop_water_tank, add_tropical_sunshade

HERE = Path(__file__).parent


def add_central_town_square_stadium(b: Building) -> None:
    """5,000-seat sunken open-air FIFA football stadium bowl (Town Square) right in the heart of Our Tampines Hub."""
    turf_a = SG_MATERIALS["stadium_turf"]
    turf_b = SG_MATERIALS["stadium_turf_alt"]
    line = SG_MATERIALS["white_line"]
    concrete = SG_MATERIALS["colonial_white"]
    seat_blue = SG_MATERIALS["sign_blue"]
    seat_orange = SG_MATERIALS["hdb_terracotta_band"]
    silver = SG_MATERIALS["aluminum_silver"]
    dark = SG_MATERIALS["steel_dark"]

    # Central stadium bowl Level-1 elevated deck + mowed-stripe FIFA football pitch (26 m x 38 m in URDF -> 78 m x 114 m real!)
    b.attach("oth_stadium_base", gm.translate(gm.box(36.0, 44.0, 2.50), (0.0, 0.0, 1.25)), SG_MATERIALS["sidewalk"], level=4, semantic_class="slab")
    strips_a = []
    strips_b = []
    for k in range(10):
        sy = -17.1 + k * 3.8
        strip = gm.translate(gm.box(25.2, 3.8, 0.24), (0.0, sy, 2.62))
        (strips_a if k % 2 == 0 else strips_b).append(strip)
    b.attach("oth_fifa_pitch_a", gm.merge(*strips_a), turf_a, level=4, semantic_class="slab")
    b.attach("oth_fifa_pitch_b", gm.merge(*strips_b), turf_b, level=4, semantic_class="slab")

    # Crisp white FIFA pitch markings (touchlines, halfway line, centre circle, penalty boxes & goals)
    lines = [
        gm.translate(gm.box(24.0, 0.26, 0.10), (0.0, -18.2, 2.78)),
        gm.translate(gm.box(24.0, 0.26, 0.10), (0.0, 18.2, 2.78)),
        gm.translate(gm.box(0.26, 36.6, 0.10), (-12.0, 0.0, 2.78)),
        gm.translate(gm.box(0.26, 36.6, 0.10), (12.0, 0.0, 2.78)),
        gm.translate(gm.box(24.0, 0.26, 0.10), (0.0, 0.0, 2.78)),
        gm.translate(gm.torus(3.4, 0.14, major_sections=24, minor_sections=6), (0.0, 0.0, 2.78)),
        # Penalty boxes
        gm.translate(gm.box(12.4, 0.24, 0.10), (0.0, -12.6, 2.78)),
        gm.translate(gm.box(0.24, 5.6, 0.10), (-6.2, -15.4, 2.78)),
        gm.translate(gm.box(0.24, 5.6, 0.10), (6.2, -15.4, 2.78)),
        gm.translate(gm.box(12.4, 0.24, 0.10), (0.0, 12.6, 2.78)),
        gm.translate(gm.box(0.24, 5.6, 0.10), (-6.2, 15.4, 2.78)),
        gm.translate(gm.box(0.24, 5.6, 0.10), (6.2, 15.4, 2.78)),
        # Twin football goals
        gm.translate(gm.box(4.6, 0.18, 1.55), (0.0, -18.8, 3.56)),
        gm.translate(gm.box(4.6, 0.18, 1.55), (0.0, 18.8, 3.56)),
    ]
    b.attach("oth_pitch_markings", gm.merge(*lines), line, level=5, semantic_class="sign")

    # Tiered stepped East & West spectator grandstands facing the central FIFA pitch (5,000 seats!)
    tiers_concrete = []
    seats_blue = []
    seats_orange = []
    for side_sgn in (-1.0, 1.0):
        for t in range(6):
            tx = side_sgn * (13.4 + t * 0.82)
            tz = 3.0 + t * 1.15
            tiers_concrete.append(gm.translate(gm.box(0.90, 35.0, 1.15), (tx, 0.0, tz)))
            seat = gm.translate(gm.box(0.45, 33.8, 0.38), (tx - side_sgn * 0.18, 0.0, tz + 0.74))
            (seats_blue if t % 2 == 0 else seats_orange).append(seat)
    b.attach("oth_grandstand_tiers", gm.merge(*tiers_concrete), concrete, level=4, semantic_class="slab")
    b.attach("oth_grandstand_seats_blue", gm.merge(*seats_blue), seat_blue, level=5, semantic_class="balcony")
    b.attach("oth_grandstand_seats_orange", gm.merge(*seats_orange), seat_orange, level=5, semantic_class="balcony")

    # Dramatic cantilevered stadium roof canopies sheltering the East & West grandstands + South LED Jumbotron
    canopy_w = gm.translate(gm.rotate_y(gm.box(9.5, 42.0, 0.55), 0.14), (-16.2, 0.0, 22.8))
    canopy_e = gm.translate(gm.rotate_y(gm.box(9.5, 42.0, 0.55), -0.14), (16.2, 0.0, 19.6))
    struts = [
        gm.translate(gm.cylinder(0.30, 5.2, sections=8, center=False), (sx, sy, sz))
        for sx, sz in ((-18.2, 18.2), (18.2, 15.0))
        for sy in (-16.0, -5.5, 5.5, 16.0)
    ]
    b.attach("oth_stadium_canopy", gm.merge(canopy_w, canopy_e, *struts), silver, level=4, semantic_class="awning")

    # Giant South-end stadium LED Jumbotron scoreboard overlooking Town Square
    b.attach("oth_stadium_jumbotron", gm.translate(gm.box(16.0, 0.65, 6.2), (0.0, 21.4, 14.5)), dark, level=5, semantic_class="sign")
    b.attach("oth_jumbotron_screen", gm.translate(gm.box(14.8, 0.22, 5.2), (0.0, 21.0, 14.5)), SG_MATERIALS["glass_curtain_blue"], level=5, semantic_class="sign")


def add_rooftop_aquatic_complex_and_track(b: Building) -> None:
    """Level 6 sheltered Rooftop Swimming Complex (6 pools!), terracotta elevated jogging track & sky-gardens."""
    pool_mat = SG_MATERIALS["pool_azure"]
    track_mat = SG_MATERIALS["track_red"]
    etfe = SG_MATERIALS["etfe_canopy"]
    silver = SG_MATERIALS["aluminum_silver"]
    foliage = SG_MATERIALS["foliage_green"]
    white = SG_MATERIALS["white_line"]

    # West Wing Roof (z=22.0): Sheltered 50m Olympic competition pool + training pool + kids' splash pool!
    z_w = 22.0
    b.attach("oth_olympic_pool", gm.translate(gm.box(8.4, 24.0, 0.35), (-26.0, -4.5, z_w + 0.18)), pool_mat, level=5, semantic_class="window")
    b.attach("oth_teaching_pool", gm.translate(gm.box(8.4, 11.0, 0.35), (-26.0, 14.5, z_w + 0.18)), pool_mat, level=5, semantic_class="window")
    lane_lines = [gm.translate(gm.box(0.14, 23.4, 0.10), (-29.0 + i * 1.5, -4.5, z_w + 0.38)) for i in range(5)]
    b.attach("oth_pool_lanes", gm.merge(*lane_lines), white, level=5, semantic_class="sign")
    # Undulating translucent ETFE + aluminum aquatic roof shelter arching over the rooftop swimming complex
    aq_canopy = gm.merge(
        gm.translate(gm.rotate_y(gm.box(13.5, 39.0, 0.42), -0.08), (-26.0, 2.0, z_w + 4.8)),
        *[gm.translate(gm.cylinder(0.28, 4.7, sections=8, center=False), (-31.8 if k % 2 == 0 else -20.2, -14.0 + (k // 2) * 10.5, z_w)) for k in range(8)],
    )
    b.attach("oth_aquatic_canopy", aq_canopy, etfe, level=4, semantic_class="awning")

    # Continuous terracotta-red elevated rooftop jogging track wrapping South, East & North terraces!
    track_segs = [
        gm.translate(gm.box(64.0, 3.4, 0.24), (0.0, 29.5, 22.12)),
        gm.translate(gm.box(3.4, 42.0, 0.24), (29.0, 0.0, 18.12)),
        gm.translate(gm.box(62.0, 3.4, 0.24), (0.0, -32.0, 18.12)),
    ]
    b.attach("oth_rooftop_jogging_track", gm.merge(*track_segs), track_mat, level=4, semantic_class="slab")

    # Eco-community rooftop gardens & cascading lush green sky-terraces around the 4 wings
    gardens = [
        gm.translate(gm.box(24.0, 8.2, 0.55), (16.0, 29.5, 22.28)),
        gm.translate(gm.box(22.0, 7.6, 0.55), (-18.0, 29.5, 22.28)),
        gm.translate(gm.box(8.8, 36.0, 0.55), (22.5, 0.0, 18.28)),
        gm.translate(gm.box(48.0, 5.2, 0.55), (0.0, -25.0, 18.28)),
    ]
    trees = []
    for tx, ty, tz in (
        (-24.0, 29.5, 23.6), (-12.0, 29.5, 23.6), (12.0, 29.5, 23.6), (24.0, 29.5, 23.6),
        (23.0, -12.0, 19.6), (23.0, 0.0, 19.6), (23.0, 12.0, 19.6),
        (-16.0, -25.0, 19.6), (0.0, -25.0, 19.6), (16.0, -25.0, 19.6),
    ):
        trees.append(gm.translate(gm.scale(gm.icosphere(2.4, subdivisions=1), (1.0, 1.0, 0.55)), (tx, ty, tz)))
    b.attach("oth_green_terraces", gm.merge(*gardens, *trees), foliage, level=4, semantic_class="ornament")


def add_tropical_louvres_and_festive_plaza(b: Building) -> None:
    """Signature warm-timber vertical brise-soleil louvre fins & North Festive Plaza ETFE entry canopy."""
    timber = SG_MATERIALS["teak_wood"]
    etfe = SG_MATERIALS["etfe_canopy"]
    silver = SG_MATERIALS["aluminum_silver"]

    # Vertical warm-timber tropical louvre screens on North Festive Walk & East Sports facade
    for zn, side, count in (("north_festive", "front", 32), ("east_sports", "right", 22)):
        for st in b.storeys_by_zone(zn)[1:]:
            edge = st.primary_edge(side)
            fins = []
            for i in range(count):
                u = 0.03 + 0.94 * (i / max(1, count - 1))
                sl = wall_slot(st, side, u, st.floor_z, 0.16, st.height, "fin", edge=edge)
                fins.append(place_into(sl, gm.translate(gm.box(0.14, 0.72, st.height - 0.08), (0, 0.40, st.height * 0.5))))
            b.attach(f"oth_timber_fins_{zn}_s{st.index}", gm.merge(*fins), timber, level=4, semantic_class="curtain_wall", storey_index=st.index)

    # Grand North Festive Plaza vaulted ETFE entrance canopy welcoming Tampines Walk pedestrians
    plaza_canopy = gm.merge(
        gm.translate(gm.rotate_x(gm.box(32.0, 7.5, 0.35), 0.12), (0.0, -40.2, 6.4)),
        *[gm.translate(gm.cylinder(0.32, 6.2, sections=10, center=False), (px, -43.2, 0.0)) for px in (-14.0, -4.8, 4.8, 14.0)],
    )
    b.attach("oth_festive_plaza_canopy", plaza_canopy, etfe, level=4, semantic_class="awning")
    b.attach("oth_sign_fascia", gm.translate(gm.box(16.0, 0.35, 1.4), (0.0, -37.2, 6.8)), SG_MATERIALS["sign_red"], level=5, semantic_class="sign")


def build_building() -> Building:
    b = assemble(load_spec(HERE / "spec.json"))
    for st in b.storeys:
        st.set_wall_material(SG_MATERIALS["colonial_white"])
    add_curtain_wall_system(b, storeys=b.storeys_by_zone("south_library"), sides=("back", "left", "right"), mullion_spacing=3.2, fin_depth=0.38, glass_material=SG_MATERIALS["glass_curtain_emerald"], name_prefix="lib_cw")
    add_curtain_wall_system(b, storeys=b.storeys_by_zone("west_aquatic"), sides=("left",), mullion_spacing=3.2, fin_depth=0.38, glass_material=SG_MATERIALS["glass_curtain_blue"], name_prefix="aq_cw")
    add_tropical_sunshade(b, storeys=b.storeys_by_zone("south_library")[1:], side="back", bays=8, projection=1.2, material=SG_MATERIALS["aluminum_silver"], name_prefix="lib_hood")
    add_central_town_square_stadium(b)
    add_rooftop_aquatic_complex_and_track(b)
    add_tropical_louvres_and_festive_plaza(b)
    add_rooftop_water_tank(b, zone_name="south_library", tank_count=1, tank_radius=1.4, with_solar=True)
    # Grand Festive Plaza operable double glass doors (6 leaves)
    st_n0 = b.storeys_by_zone("north_festive")[0]
    for idx, u in enumerate((0.38, 0.43, 0.48, 0.52, 0.57, 0.62)):
        dsl = wall_slot(st_n0, "front", u, 0.15, 1.6, 3.8, "door")
        b.attach_movable(
            f"oth_plaza_door_{idx}",
            place_into(dsl, gm.translate(gm.box(1.6, 0.08, 3.8), (0.8, 0.12, 1.9))),
            SG_MATERIALS["glass_clear"],
            joint_type=JointType.REVOLUTE, origin=dsl.center, axis=(0.0, 0.0, 1.0),
            lower=0.0, upper=1.5, level=4, semantic_class="door", storey_index=st_n0.index,
        )
    b.add_elevator(xy=(0.0, 29.5), width=2.4, depth=2.4)
    return b


def run_tests() -> TestReport:
    ctx = TestContext(building)
    ctx.expect_storeys(18)
    ctx.expect_articulated(min_count=6)
    ctx.expect_part_pattern("oth_stadium_canopy")
    ctx.expect_part_pattern("oth_fifa_pitch")
    ctx.expect_part_pattern("oth_olympic_pool")
    ctx.expect_part_pattern("oth_rooftop_jogging_track")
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
            if rec.get("tags"):
                spec.site.tags = rec["tags"]
        bdir = root / bid
        bdir.mkdir(parents=True, exist_ok=True)
        save_spec(spec, bdir / "spec.json")
        prog_path = bdir / "building.py"
        prog_path.write_text(code, encoding="utf-8")
        written.append(prog_path)
    return written
