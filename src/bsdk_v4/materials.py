"""Materials, CIE D65 wide-gamut (Rec. 2020 / Display P3) colourimetry, and semantic classes for bsdk_v4.

Semantic classes match the 17-class legend in kyleleey.github.io/city_agent_web:
sign, awning, storefront, rooftop_mech, door, curtain_wall, window_trim, window,
balcony, column_arch, cornice, ornament, parapet, roof, slab, wall, other.

Colour pipeline:
  - Authoring: CIE L*a*b* (D65, 2-deg observer) or IEC 61966-2-1 sRGB swatches
  - Working space: Scene-referred linear ITU-R BT.2020 (D65)
  - Display output: Negotiated Display P3 (wide gamut) or sRGB fallback via Khronos PBR Neutral + gamut mapping
"""

from __future__ import annotations

import math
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

# ---------------------------------------------------------------------------
# Exact CIE 1931 2-deg D65 Colourimetry (Lab <-> XYZ <-> Linear Rec.2020 <-> P3/sRGB)
# ---------------------------------------------------------------------------

_D65_XN = 0.95047
_D65_YN = 1.00000
_D65_ZN = 1.08883


def _mat3_vec3(m: tuple[tuple[float, float, float], ...], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


# Exact D65 primary matrices (ITU-R BT.2020, SMPTE EG 432-1 Display P3, IEC 61966-2-1 sRGB)
_XYZ_TO_REC2020 = (
    (1.7166511880, -0.3556707838, -0.2533662814),
    (-0.6666843518, 1.6164812366, 0.0157685458),
    (0.0176398574, -0.0427706133, 0.9421031212),
)
_SRGB_TO_REC2020 = (
    (0.6274038959, 0.3292830384, 0.0433130657),
    (0.0690972894, 0.9195403951, 0.0113623156),
    (0.0163914389, 0.0880133079, 0.8955952532),
)
_REC2020_TO_P3 = (
    (1.3435782501, -0.2821796718, -0.0613985783),
    (-0.0652974542, 1.0757879174, -0.0104904632),
    (0.0028217874, -0.0195984946, 1.0167767072),
)
_REC2020_TO_SRGB = (
    (1.6604910021, -0.5876411388, -0.0728498633),
    (-0.1245504745, 1.1328998971, -0.0083494226),
    (-0.0181507634, -0.1005788980, 1.1187296614),
)
_REC2020_TO_XYZ = (
    (0.6369580483, 0.1446169036, 0.1688809752),
    (0.2627002120, 0.6779980715, 0.0593017165),
    (0.0000000000, 0.0280726930, 1.0609850577),
)


def srgb_eotf(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def srgb_oetf(c: float) -> float:
    c = max(0.0, min(1.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


def lab_d65_to_xyz(lab: tuple[float, float, float]) -> tuple[float, float, float]:
    L, a, b = lab
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    xr = fx ** 3 if fx ** 3 > eps else (116.0 * fx - 16.0) / kappa
    yr = ((L + 16.0) / 116.0) ** 3 if L > kappa * eps else L / kappa
    zr = fz ** 3 if fz ** 3 > eps else (116.0 * fz - 16.0) / kappa
    return (xr * _D65_XN, yr * _D65_YN, zr * _D65_ZN)


def lab_d65_to_linear_rec2020(lab: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert physical CIE L*a*b* (D65) pigment reflectance into linear Rec. 2020 (clamped inside Display P3)."""
    xyz = lab_d65_to_xyz(lab)
    r2020 = _mat3_vec3(_XYZ_TO_REC2020, xyz)
    # Soft luminance-preserving pull into Display P3 gamut if Lab exceeds P3 boundary
    p3 = _mat3_vec3(_REC2020_TO_P3, r2020)
    mn = min(p3)
    if mn < 0.0:
        lum = 0.2627002 * r2020[0] + 0.6779981 * r2020[1] + 0.0593017 * r2020[2]
        if lum > 1e-6:
            t = lum / (lum - mn)
            r2020 = (
                lum + (r2020[0] - lum) * t,
                lum + (r2020[1] - lum) * t,
                lum + (r2020[2] - lum) * t,
            )
    return (max(0.0, r2020[0]), max(0.0, r2020[1]), max(0.0, r2020[2]))


def srgb_to_linear_rec2020(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    lin = (srgb_eotf(rgb[0]), srgb_eotf(rgb[1]), srgb_eotf(rgb[2]))
    return _mat3_vec3(_SRGB_TO_REC2020, lin)


def linear_rec2020_to_linear_p3(r2020: tuple[float, float, float]) -> tuple[float, float, float]:
    return _mat3_vec3(_REC2020_TO_P3, r2020)


def linear_rec2020_to_linear_srgb(r2020: tuple[float, float, float]) -> tuple[float, float, float]:
    return _mat3_vec3(_REC2020_TO_SRGB, r2020)


def is_wide_gamut_p3_only(r2020: tuple[float, float, float]) -> bool:
    """Return True if a linear Rec. 2020 colour lies inside Display P3 [0,1] but outside sRGB [0,1]."""
    p3 = linear_rec2020_to_linear_p3(r2020)
    srgb = linear_rec2020_to_linear_srgb(r2020)
    in_p3 = all(-1e-4 <= c <= 1.0001 for c in p3)
    out_srgb = any(c < -0.002 or c > 1.002 for c in srgb)
    return in_p3 and out_srgb


@dataclass(frozen=True)
class Material:
    name: str
    rgb: tuple[float, float, float]
    opacity: float = 1.0
    roughness: float = 0.72
    metalness: float = 0.05
    texture: str = "concrete"
    lab_d65: tuple[float, float, float] | None = None

    @property
    def is_glass(self) -> bool:
        return self.opacity < 0.98 or self.texture in ("glass", "glass_tinted")

    @property
    def texture_index(self) -> int:
        return TEXTURE_INDEX.get(self.texture, TEXTURE_INDEX["concrete"])

    @property
    def linear_rec2020(self) -> tuple[float, float, float]:
        """Scene-referred linear ITU-R BT.2020 reflectance (D65)."""
        if self.lab_d65 is not None:
            return lab_d65_to_linear_rec2020(self.lab_d65)
        return srgb_to_linear_rec2020(self.rgb)

    def to_dict(self) -> dict[str, object]:
        r2020 = self.linear_rec2020
        return {
            "name": self.name,
            "rgb": [round(c, 4) for c in self.rgb],
            "rgb2020": [round(c, 5) for c in r2020],
            "opacity": round(self.opacity, 3),
            "roughness": round(self.roughness, 3),
            "metalness": round(self.metalness, 3),
            "texture": self.texture,
            "tex_id": self.texture_index,
        }


# Curated Singapore architectural material presets:
# Neutral stone/plaster/concrete use colourimetrically exact D65 neutral reflectance;
# High-chroma heritage, aquatic, metallic, and tropical botanical materials use physical
# CIE L*a*b* (D65) reflectance targets spanning the full Display P3 wide gamut!
SG_MATERIALS: dict[str, Material] = {
    "colonial_white": Material("colonial_white", (0.94, 0.93, 0.89), roughness=0.78, texture="plaster_white"),
    "colonial_cream": Material("colonial_cream", (0.92, 0.88, 0.78), roughness=0.78, texture="stucco"),
    "shophouse_teal": Material("shophouse_teal", (0.48, 0.74, 0.72), roughness=0.76, texture="plaster_pastel", lab_d65=(70.0, -32.0, -7.0)),
    "shophouse_ochre": Material("shophouse_ochre", (0.88, 0.71, 0.44), roughness=0.76, texture="plaster_pastel", lab_d65=(75.0, 12.0, 48.0)),
    "shophouse_pink": Material("shophouse_pink", (0.88, 0.67, 0.66), roughness=0.76, texture="plaster_pastel", lab_d65=(73.0, 26.0, 10.0)),
    "shophouse_blue": Material("shophouse_blue", (0.56, 0.72, 0.84), roughness=0.76, texture="plaster_pastel", lab_d65=(72.0, -10.0, -24.0)),
    "shophouse_mint": Material("shophouse_mint", (0.64, 0.82, 0.70), roughness=0.76, texture="plaster_pastel", lab_d65=(79.0, -28.0, 14.0)),
    "terracotta_tile": Material("terracotta_tile", (0.71, 0.34, 0.22), roughness=0.74, texture="roof_terracotta", lab_d65=(48.0, 46.0, 38.0)),
    "shutter_green": Material("shutter_green", (0.20, 0.44, 0.32), roughness=0.65, texture="wood_painted", lab_d65=(42.0, -36.0, 16.0)),
    "shutter_blue": Material("shutter_blue", (0.20, 0.35, 0.56), roughness=0.65, texture="wood_painted", lab_d65=(37.0, -2.0, -34.0)),
    "teak_wood": Material("teak_wood", (0.42, 0.26, 0.16), roughness=0.64, texture="wood_teak"),
    "hdb_concrete": Material("hdb_concrete", (0.87, 0.86, 0.83), roughness=0.82, texture="concrete"),
    "hdb_terracotta_band": Material("hdb_terracotta_band", (0.78, 0.42, 0.28), roughness=0.78, texture="plaster_pastel", lab_d65=(55.0, 42.0, 38.0)),
    "hdb_blue_band": Material("hdb_blue_band", (0.26, 0.46, 0.68), roughness=0.78, texture="plaster_pastel", lab_d65=(48.0, -6.0, -34.0)),
    "hdb_sage_band": Material("hdb_sage_band", (0.48, 0.62, 0.54), roughness=0.78, texture="plaster_pastel"),
    "hdb_maroon_band": Material("hdb_maroon_band", (0.58, 0.24, 0.26), roughness=0.78, texture="plaster_pastel", lab_d65=(36.0, 44.0, 16.0)),
    "brutalist_concrete": Material("brutalist_concrete", (0.66, 0.64, 0.59), roughness=0.88, texture="concrete"),
    "granite_base": Material("granite_base", (0.46, 0.45, 0.43), roughness=0.68, texture="granite"),
    "limestone": Material("limestone", (0.84, 0.80, 0.72), roughness=0.76, texture="stone_limestone"),
    "sandstone": Material("sandstone", (0.80, 0.70, 0.54), roughness=0.78, texture="stone_sandstone"),
    "gold_dome": Material("gold_dome", (0.86, 0.69, 0.24), roughness=0.30, metalness=0.78, texture="metal_gold", lab_d65=(77.0, 12.0, 86.0)),
    "copper_patina": Material("copper_patina", (0.42, 0.62, 0.55), roughness=0.52, metalness=0.45, texture="metal_copper", lab_d65=(61.0, -28.0, 4.0)),
    "steel_dark": Material("steel_dark", (0.24, 0.26, 0.28), roughness=0.42, metalness=0.65, texture="metal_dark"),
    "aluminum_silver": Material("aluminum_silver", (0.76, 0.79, 0.82), roughness=0.34, metalness=0.72, texture="metal_light"),
    "roof_slate": Material("roof_slate", (0.34, 0.36, 0.40), roughness=0.76, texture="roof_slate"),
    "roof_metal": Material("roof_metal", (0.64, 0.67, 0.70), roughness=0.45, metalness=0.55, texture="roof_metal"),
    "glass_clear": Material("glass_clear", (0.58, 0.74, 0.82), opacity=0.48, roughness=0.10, metalness=0.15, texture="glass"),
    "glass_curtain_blue": Material("glass_curtain_blue", (0.28, 0.48, 0.64), opacity=0.62, roughness=0.08, metalness=0.28, texture="glass_tinted", lab_d65=(48.0, -14.0, -32.0)),
    "glass_curtain_emerald": Material("glass_curtain_emerald", (0.24, 0.50, 0.48), opacity=0.62, roughness=0.08, metalness=0.28, texture="glass_tinted", lab_d65=(48.0, -34.0, -6.0)),
    "foliage_green": Material("foliage_green", (0.26, 0.50, 0.24), roughness=0.86, texture="stucco", lab_d65=(48.0, -56.0, 42.0)),
    "asphalt": Material("asphalt", (0.25, 0.26, 0.28), roughness=0.92, texture="concrete"),
    "sidewalk": Material("sidewalk", (0.74, 0.73, 0.69), roughness=0.86, texture="concrete"),
    "road_marking": Material("road_marking", (0.94, 0.93, 0.88), roughness=0.80, texture="plaster_white"),
    "brick_red": Material("brick_red", (0.66, 0.30, 0.22), roughness=0.80, texture="brick", lab_d65=(44.0, 44.0, 30.0)),
    "tile_ceramic": Material("tile_ceramic", (0.24, 0.52, 0.56), roughness=0.32, texture="brick_glazed", lab_d65=(54.0, -42.0, -16.0)),
    "sign_red": Material("sign_red", (0.82, 0.20, 0.18), roughness=0.45, texture="metal_light", lab_d65=(48.0, 74.0, 52.0)),
    "sign_green": Material("sign_green", (0.14, 0.54, 0.30), roughness=0.45, texture="metal_light", lab_d65=(50.0, -56.0, 28.0)),
    "sign_yellow": Material("sign_yellow", (0.92, 0.74, 0.16), roughness=0.45, texture="metal_light", lab_d65=(80.0, 8.0, 84.0)),
    "sign_blue": Material("sign_blue", (0.16, 0.42, 0.74), roughness=0.45, texture="metal_light", lab_d65=(44.0, 2.0, -50.0)),
    "stadium_turf": Material("stadium_turf", (0.20, 0.56, 0.24), roughness=0.88, texture="stucco", lab_d65=(52.0, -56.0, 42.0)),
    "stadium_turf_alt": Material("stadium_turf_alt", (0.26, 0.62, 0.28), roughness=0.88, texture="stucco", lab_d65=(58.0, -54.0, 44.0)),
    "track_red": Material("track_red", (0.76, 0.31, 0.22), roughness=0.80, texture="concrete", lab_d65=(48.0, 56.0, 40.0)),
    "pool_azure": Material("pool_azure", (0.14, 0.66, 0.84), opacity=0.86, roughness=0.12, metalness=0.18, texture="glass_tinted", lab_d65=(64.0, -38.0, -34.0)),
    "etfe_canopy": Material("etfe_canopy", (0.90, 0.93, 0.95), opacity=0.68, roughness=0.18, metalness=0.15, texture="glass"),
    "ppc_red": Material("ppc_red", (0.76, 0.24, 0.20), roughness=0.76, texture="concrete", lab_d65=(46.0, 76.0, 56.0)),
    "gold_filigree": Material("gold_filigree", (0.82, 0.68, 0.36), roughness=0.34, metalness=0.74, texture="metal_gold", lab_d65=(74.0, 10.0, 58.0)),
    "white_line": Material("white_line", (0.97, 0.97, 0.95), roughness=0.72, texture="plaster_white"),
    "terracotta_stripe": Material("terracotta_stripe", (0.78, 0.26, 0.18), roughness=0.76, texture="plaster_pastel", lab_d65=(48.0, 72.0, 58.0)),
    "water_lily_green": Material("water_lily_green", (0.18, 0.46, 0.28), roughness=0.62, texture="stucco", lab_d65=(44.0, -44.0, 22.0)),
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
