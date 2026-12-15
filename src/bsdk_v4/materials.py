"""Materials, PBR texture identifiers, and semantic class inference for bsdk_v4.

Semantic classes match the 17-class legend in kyleleey.github.io/city_agent_web:
sign, awning, storefront, rooftop_mech, door, curtain_wall, window_trim, window,
balcony, column_arch, cornice, ornament, parapet, roof, slab, wall, other.
"""

from __future__ import annotations

from dataclasses import dataclass

TEXTURE_IDS: tuple[str, ...] = (
    "plaster_white",
    "plaster_pastel",
    "concrete",
    "brick",
    "brick_glazed",
    "stone_limestone",
    "stone_sandstone",
    "granite",
    "stucco",
    "roof_terracotta",
    "roof_slate",
    "roof_metal",
    "metal_dark",
    "metal_light",
    "metal_copper",
    "metal_gold",
    "wood_teak",
    "wood_painted",
    "glass",
    "glass_tinted",
)

TEXTURE_INDEX: dict[str, int] = {name: i for i, name in enumerate(TEXTURE_IDS)}

SEMANTIC_CLASSES: tuple[str, ...] = (
    "sign",
    "awning",
    "storefront",
    "rooftop_mech",
    "door",
    "curtain_wall",
    "window_trim",
    "window",
    "balcony",
    "column_arch",
    "cornice",
    "ornament",
    "parapet",
    "roof",
    "slab",
    "wall",
    "other",
)

SEMANTIC_COLORS: dict[str, tuple[float, float, float]] = {
    "sign": (0.93, 0.34, 0.24),
    "awning": (0.95, 0.56, 0.20),
    "storefront": (0.85, 0.45, 0.65),
    "rooftop_mech": (0.55, 0.52, 0.72),
    "door": (0.72, 0.38, 0.18),
    "curtain_wall": (0.28, 0.62, 0.85),
    "window_trim": (0.92, 0.78, 0.32),
    "window": (0.45, 0.78, 0.92),
    "balcony": (0.36, 0.72, 0.52),
    "column_arch": (0.76, 0.62, 0.44),
    "cornice": (0.88, 0.64, 0.36),
    "ornament": (0.84, 0.36, 0.52),
    "parapet": (0.64, 0.66, 0.52),
    "roof": (0.72, 0.32, 0.28),
    "slab": (0.58, 0.58, 0.60),
    "wall": (0.82, 0.80, 0.74),
    "other": (0.68, 0.68, 0.68),
}


@dataclass(frozen=True)
class Material:
    name: str
    rgb: tuple[float, float, float]
    opacity: float = 1.0
    roughness: float = 0.72
    metalness: float = 0.05
    texture: str = "concrete"

    @property
    def is_glass(self) -> bool:
        return self.opacity < 0.98 or self.texture in ("glass", "glass_tinted")

    @property
    def texture_index(self) -> int:
        return TEXTURE_INDEX.get(self.texture, TEXTURE_INDEX["concrete"])

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "rgb": [round(c, 4) for c in self.rgb],
            "opacity": round(self.opacity, 3),
            "roughness": round(self.roughness, 3),
            "metalness": round(self.metalness, 3),
            "texture": self.texture,
            "tex_id": self.texture_index,
        }


# Curated Singapore architectural material presets
SG_MATERIALS: dict[str, Material] = {
    "colonial_white": Material("colonial_white", (0.94, 0.93, 0.89), roughness=0.78, texture="plaster_white"),
    "colonial_cream": Material("colonial_cream", (0.92, 0.88, 0.78), roughness=0.78, texture="stucco"),
    "shophouse_teal": Material("shophouse_teal", (0.48, 0.74, 0.72), roughness=0.76, texture="plaster_pastel"),
    "shophouse_ochre": Material("shophouse_ochre", (0.88, 0.71, 0.44), roughness=0.76, texture="plaster_pastel"),
    "shophouse_pink": Material("shophouse_pink", (0.88, 0.67, 0.66), roughness=0.76, texture="plaster_pastel"),
    "shophouse_blue": Material("shophouse_blue", (0.56, 0.72, 0.84), roughness=0.76, texture="plaster_pastel"),
    "shophouse_mint": Material("shophouse_mint", (0.64, 0.82, 0.70), roughness=0.76, texture="plaster_pastel"),
    "terracotta_tile": Material("terracotta_tile", (0.71, 0.34, 0.22), roughness=0.74, texture="roof_terracotta"),
    "shutter_green": Material("shutter_green", (0.20, 0.44, 0.32), roughness=0.65, texture="wood_painted"),
    "shutter_blue": Material("shutter_blue", (0.20, 0.35, 0.56), roughness=0.65, texture="wood_painted"),
    "teak_wood": Material("teak_wood", (0.42, 0.26, 0.16), roughness=0.64, texture="wood_teak"),
    "hdb_concrete": Material("hdb_concrete", (0.87, 0.86, 0.83), roughness=0.82, texture="concrete"),
    "hdb_terracotta_band": Material("hdb_terracotta_band", (0.78, 0.42, 0.28), roughness=0.78, texture="plaster_pastel"),
    "hdb_blue_band": Material("hdb_blue_band", (0.26, 0.46, 0.68), roughness=0.78, texture="plaster_pastel"),
    "hdb_sage_band": Material("hdb_sage_band", (0.48, 0.62, 0.54), roughness=0.78, texture="plaster_pastel"),
    "hdb_maroon_band": Material("hdb_maroon_band", (0.58, 0.24, 0.26), roughness=0.78, texture="plaster_pastel"),
    "brutalist_concrete": Material("brutalist_concrete", (0.66, 0.64, 0.59), roughness=0.88, texture="concrete"),
    "granite_base": Material("granite_base", (0.46, 0.45, 0.43), roughness=0.68, texture="granite"),
    "limestone": Material("limestone", (0.84, 0.80, 0.72), roughness=0.76, texture="stone_limestone"),
    "sandstone": Material("sandstone", (0.80, 0.70, 0.54), roughness=0.78, texture="stone_sandstone"),
    "gold_dome": Material("gold_dome", (0.86, 0.69, 0.24), roughness=0.30, metalness=0.78, texture="metal_gold"),
    "copper_patina": Material("copper_patina", (0.42, 0.62, 0.55), roughness=0.52, metalness=0.45, texture="metal_copper"),
    "steel_dark": Material("steel_dark", (0.24, 0.26, 0.28), roughness=0.42, metalness=0.65, texture="metal_dark"),
    "aluminum_silver": Material("aluminum_silver", (0.76, 0.79, 0.82), roughness=0.34, metalness=0.72, texture="metal_light"),
    "roof_slate": Material("roof_slate", (0.34, 0.36, 0.40), roughness=0.76, texture="roof_slate"),
    "roof_metal": Material("roof_metal", (0.64, 0.67, 0.70), roughness=0.45, metalness=0.55, texture="roof_metal"),
    "glass_clear": Material("glass_clear", (0.58, 0.74, 0.82), opacity=0.48, roughness=0.10, metalness=0.15, texture="glass"),
    "glass_curtain_blue": Material("glass_curtain_blue", (0.28, 0.48, 0.64), opacity=0.62, roughness=0.08, metalness=0.28, texture="glass_tinted"),
    "glass_curtain_emerald": Material("glass_curtain_emerald", (0.24, 0.50, 0.48), opacity=0.62, roughness=0.08, metalness=0.28, texture="glass_tinted"),
    "foliage_green": Material("foliage_green", (0.26, 0.50, 0.24), roughness=0.86, texture="stucco"),
    "asphalt": Material("asphalt", (0.25, 0.26, 0.28), roughness=0.92, texture="concrete"),
    "sidewalk": Material("sidewalk", (0.74, 0.73, 0.69), roughness=0.86, texture="concrete"),
    "road_marking": Material("road_marking", (0.94, 0.93, 0.88), roughness=0.80, texture="plaster_white"),
    "brick_red": Material("brick_red", (0.66, 0.30, 0.22), roughness=0.80, texture="brick"),
    "tile_ceramic": Material("tile_ceramic", (0.24, 0.52, 0.56), roughness=0.32, texture="brick_glazed"),
    "sign_red": Material("sign_red", (0.82, 0.20, 0.18), roughness=0.45, texture="metal_light"),
    "sign_green": Material("sign_green", (0.14, 0.54, 0.30), roughness=0.45, texture="metal_light"),
    "sign_yellow": Material("sign_yellow", (0.92, 0.74, 0.16), roughness=0.45, texture="metal_light"),
    "sign_blue": Material("sign_blue", (0.16, 0.42, 0.74), roughness=0.45, texture="metal_light"),
    "stadium_turf": Material("stadium_turf", (0.20, 0.56, 0.24), roughness=0.88, texture="stucco"),
    "stadium_turf_alt": Material("stadium_turf_alt", (0.26, 0.62, 0.28), roughness=0.88, texture="stucco"),
    "track_red": Material("track_red", (0.76, 0.31, 0.22), roughness=0.80, texture="concrete"),
    "pool_azure": Material("pool_azure", (0.14, 0.66, 0.84), opacity=0.86, roughness=0.12, metalness=0.18, texture="glass_tinted"),
    "etfe_canopy": Material("etfe_canopy", (0.90, 0.93, 0.95), opacity=0.68, roughness=0.18, metalness=0.15, texture="glass"),
    "ppc_red": Material("ppc_red", (0.76, 0.24, 0.20), roughness=0.76, texture="concrete"),
    "gold_filigree": Material("gold_filigree", (0.82, 0.68, 0.36), roughness=0.34, metalness=0.74, texture="metal_gold"),
    "white_line": Material("white_line", (0.97, 0.97, 0.95), roughness=0.72, texture="plaster_white"),
    "terracotta_stripe": Material("terracotta_stripe", (0.78, 0.26, 0.18), roughness=0.76, texture="plaster_pastel"),
    "water_lily_green": Material("water_lily_green", (0.18, 0.46, 0.28), roughness=0.62, texture="stucco"),
}


_NAME_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("sign", ("sign", "signboard", "plaque", "logo", "totem", "flag", "banner", "clock")),
    ("awning", ("awning", "canopy", "sunshade", "brise", "louvre_hood", "linkway_roof", "visor", "shelter_roof")),
    ("storefront", ("storefront", "shopfront", "five_foot", "bulkhead", "display_case", "hawker_stall")),
    ("rooftop_mech", ("hvac", "chiller", "water_tank", "tank", "cooling", "solar", "antenna", "mast", "mech", "ac_unit", "ac_ledge", "elevator_machine", "stair_head")),
    ("door", ("door", "gate", "shutter", "pintu", "portal", "entry_leaf", "revolving", "elevator_cab")),
    ("curtain_wall", ("curtain", "mullion", "transom", "spandrel", "diagrid", "louvre_screen", "fin_facade")),
    ("window_trim", ("sill", "lintel", "jamb", "surround", "pediment", "architrave", "fanlight", "hood_mould")),
    ("window", ("window", "sash", "glazing", "glass", "pane", "casement", "skylight", "oculus", "vent_block")),
    ("balcony", ("balcony", "veranda", "verandah", "balustrade", "baluster", "railing", "corridor_rail", "skybridge", "skypark", "terrace_rail", "loggia")),
    ("column_arch", ("column", "pillar", "pilaster", "arcade", "arch", "pier", "colonnade", "void_deck_col", "portico")),
    ("cornice", ("cornice", "frieze", "dentil", "corbel", "bracket", "stringcourse", "moulding", "molding", "eave", "soffit")),
    ("ornament", ("ornament", "finial", "crest", "cartouche", "gopuram", "minaret", "crescent", "lotus", "petal", "spike", "statue", "relief", "sculpture", "tree", "planter")),
    ("parapet", ("parapet", "coping", "attic_wall", "battlement", "gable_wall")),
    ("roof", ("roof", "dome", "cupola", "gable", "ridge", "hip", "spire", "shell", "vault", "deck_boat")),
    ("slab", ("slab", "floor", "ceiling", "plinth", "site_base", "podium_deck", "stair", "step", "ramp", "road", "sidewalk", "kerb", "marking")),
    ("wall", ("wall", "facade", "mass", "core", "shaft", "tower", "wing", "body")),
)


def infer_semantic_class(part_name: str, explicit: str | None = None) -> str:
    """Infer one of the 17 semantic classes from a part's name (Sec. C.2)."""
    if explicit and explicit in SEMANTIC_CLASSES:
        return explicit
    low = part_name.lower()
    for cls, tokens in _NAME_PATTERNS:
        if any(tok in low for tok in tokens):
            return cls
    return "other"
