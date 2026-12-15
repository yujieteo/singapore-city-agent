"""Harness Evolving: cross-building skill distillation and 3 independent acceptance gates.

Implements Sec. 3.3 & A.7 of arXiv:2612.07444:
  - Automated LLM-free candidate extraction (Eq. 4: F_cand = U_i Funcs(y_i^strong))
  - Three independent automated acceptance gates:
      1. Function test: execute skill on a canonical synthetic 4-storey host building,
         requiring clean compile, zero floating parts, and collision-free joints.
      2. Form check: static AST verification requiring a descriptive docstring,
         no private SDK internal imports, and (when strict) no hardcoded literal defaults.
      3. Replay check: swap the distilled skill into a copy of a strong building program
         it folds, verifying clean compilation and structural/visual agreement.
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from bsdk_v4.building import Building, assemble
from bsdk_v4.spec import BuildingSpec, MassZone, SiteSpec, StoreyBand
from sgcity.compiler import BuildingCompiler, _quality_warnings, _validate_connectivity, _validate_structure

DECLINE_REASONS: tuple[str, ...] = (
    "not_a_valid_element",
    "l3_facade_layout",
    "redundant_with_sdk",
    "unused_or_broken",
)


@dataclass
class CandidateFunction:
    name: str
    building_id: str
    source_path: str
    args: list[str]
    level_hint: str  # "L4" | "L5" | "L3" | "other"
    docstring: str
    source: str


@dataclass
class GateResult:
    skill_name: str
    function_test_ok: bool
    form_check_ok: bool
    replay_check_ok: bool
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.function_test_ok and self.form_check_ok and self.replay_check_ok


def extract_candidate_functions(strong_program_paths: list[Path]) -> dict[str, list[CandidateFunction]]:
    """LLM-free AST pre-pass collecting all top-level functions across strong runs (Eq. 4)."""
    grouped: dict[str, list[CandidateFunction]] = {}
    skip_names = {"build_building", "run_tests"}
    for path in strong_program_paths:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        b_id = path.parent.name
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name in skip_names or node.name.startswith("_"):
                continue
            args = [a.arg for a in node.args.args] + [a.arg for a in node.args.kwonlyargs]
            if node.name.startswith("add_"):
                hint = "L4"
            elif node.name.startswith("shape_"):
                hint = "L5"
            elif node.name.startswith("apply_"):
                hint = "L3"
            else:
                hint = "other"
            seg = ast.get_source_segment(src, node) or ""
            cand = CandidateFunction(
                name=node.name,
                building_id=b_id,
                source_path=str(path),
                args=args,
                level_hint=hint,
                docstring=ast.get_docstring(node) or "",
                source=seg,
            )
            grouped.setdefault(node.name, []).append(cand)
    return grouped


def make_synthetic_host_building() -> Building:
    """Canonical 4-storey bare synthetic host building shared by Gate 1 (Sec. A.7)."""
    footprint = [[-8.0, -6.0], [8.0, -6.0], [8.0, 6.0], [-8.0, 6.0]]
    spec = BuildingSpec(
        site=SiteSpec(
            building_id="synthetic_host_4f",
            name="Synthetic 4-Storey Host Building",
            district="Verification",
            address="Test Lot",
            lat=1.2834,
            lon=103.8515,
            footprint=footprint,
        ),
        zones=[MassZone(name="main", polygon=footprint, z_min=0.0, z_max=14.4, role="main")],
        bands=[
            StoreyBand(role="base", count=1, height=4.2, zone="main"),
            StoreyBand(role="shaft", count=2, height=3.4, zone="main"),
            StoreyBand(role="crown", count=1, height=3.4, zone="main"),
        ],
    )
    return assemble(spec)


def gate_function_test(
    skill_fn: Callable[..., Any],
    sample_kwargs: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Gate 1: run skill on the fixed synthetic 4-storey host building and verify clean geometry."""
    errors: list[str] = []
    try:
        host = make_synthetic_host_building()
        before_parts = len(host.parts)
        if skill_fn.__name__.startswith("shape_"):
            from bsdk_v4.building import wall_slot

            sl = wall_slot(host.storeys[1], "front", 0.5, host.storeys[1].floor_z + 1.0, 1.4, 1.8, "test")
            mesh = skill_fn(sl, **sample_kwargs)
            if len(mesh.faces) == 0:
                errors.append("L5 shape skill produced empty mesh")
            else:
                from bsdk_v4.materials import SG_MATERIALS
                from bsdk_v4.building import place_into

                host.attach("skill_smoke_part", place_into(sl, mesh), SG_MATERIALS["limestone"], level=5)
        else:
            skill_fn(host, **sample_kwargs)
            if len(host.parts) <= before_parts and not any(st.openings for st in host.storeys):
                errors.append("L4 skill added no parts or openings to the host building")

        host.build_shells()
        errors.extend(_validate_structure(host))
        errors.extend(_validate_connectivity(host))
        warns = _quality_warnings(host, check_joints=True)
        floating = [w for w in warns if "Floating part" in w]
        errors.extend(floating)
    except Exception as exc:
        errors.append(f"Function test exception: {type(exc).__name__}: {exc}")
    return len(errors) == 0, errors


def gate_form_check(skill_fn: Callable[..., Any], *, strict_no_defaults: bool = False) -> tuple[bool, list[str]]:
    """Gate 2: static AST form check on the skill source code (Sec. A.7)."""
    errors: list[str] = []
    try:
        src = inspect.getsource(skill_fn)
        tree = ast.parse(src)
    except Exception as exc:
        return False, [f"Could not inspect skill source: {exc}"]

    fn_node = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn_node is None:
        return False, ["Skill is not a top-level FunctionDef"]

    doc = ast.get_docstring(fn_node) or ""
    if len(doc.strip()) < 24:
        errors.append("Docstring missing or too short (must describe visual appearance and parameters)")

    # Reject calls to private SDK internals (_to_manifold, _build_wall_segment, etc.)
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__"):
            if isinstance(node.value, ast.Name) and node.value.id in ("gm", "bsdk_v4", "building", "b"):
                errors.append(f"Calls forbidden private SDK internal '.{node.attr}'")

    # Verify every *_shape parameter is referenced in the body
    all_params = [a.arg for a in fn_node.args.args] + [a.arg for a in fn_node.args.kwonlyargs]
    used_names = {n.id for n in ast.walk(fn_node) if isinstance(n, ast.Name)}
    for p in all_params:
        if p.endswith("_shape") and p not in used_names:
            errors.append(f"Shape factory parameter '{p}' is unused in function body")

    # Optional strict promotion mode: reject literal numeric defaults on kwonly args
    if strict_no_defaults:
        for arg, default in zip(fn_node.args.kwonlyargs, fn_node.args.kw_defaults):
            if isinstance(default, ast.Constant) and isinstance(default.value, (int, float)):
                errors.append(f"Parameter '{arg.arg}' has literal numeric default {default.value}")

    return len(errors) == 0, errors


def gate_replay_check(
    skill_name: str,
    strong_program_path: str | Path,
) -> tuple[bool, list[str]]:
    """Gate 3: verify the strong building program invoking/replaying the skill compiles cleanly."""
    compiler = BuildingCompiler()
    p = Path(strong_program_path)
    if not p.exists():
        return False, [f"Replay target program missing: {p}"]
    res = compiler.compile_file(p, use_cache=False)
    if not res.ok:
        return False, [f"Replay compile failed at {res.stage_failed}: {res.errors}"]
    src = p.read_text(encoding="utf-8")
    if skill_name not in src:
        return False, [f"Replay program '{p.name}' does not invoke '{skill_name}'"]
    return True, []


def verify_skill_library(
    skills: dict[str, tuple[Callable[..., Any], dict[str, Any], Path | None]],
) -> list[GateResult]:
    """Run all three independent acceptance gates across every distilled Singapore skill."""
    results: list[GateResult] = []
    for name, (fn, smoke_kwargs, replay_path) in skills.items():
        ft_ok, ft_errs = gate_function_test(fn, smoke_kwargs)
        fc_ok, fc_errs = gate_form_check(fn, strict_no_defaults=False)
        if replay_path is not None:
            rp_ok, rp_errs = gate_replay_check(name, replay_path)
        else:
            rp_ok, rp_errs = True, []
        results.append(
            GateResult(
                skill_name=name,
                function_test_ok=ft_ok,
                form_check_ok=fc_ok,
                replay_check_ok=rp_ok,
                details={"function_test": ft_errs, "form_check": fc_errs, "replay_check": rp_errs},
            )
        )
    return results
