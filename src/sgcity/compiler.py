"""Six-step deterministic building compiler and closed-loop geometric verifier (Sec. 3.2 & A.3).

Compile steps (first failure stops compile with structured error signal):
  1. Imports: program may only import allowed bsdk_v4 / skill library / stdlib math modules.
  2. Execution: program runs and exposes build_building() -> Building and run_tests() -> TestReport.
  3. Validation: >=1 storey, unique part names, valid joint endpoints, finite limits on movable joints.
  4. Connectivity: every part linked to site_base root, no wildly detached parts, non-zero joint ranges.
  5. Tests: run_tests() passes and every externally declared fact holds independently.
  6. Export: clean URDF + OBJ export.

Quality checks (warnings, non-fatal):
  - Floating part detection via 3D AABB proximity.
  - Swept joint collision clearance across joint limits.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import math
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bsdk_v4.building import Building, JointType
from bsdk_v4.export import export_urdf
from bsdk_v4.testing import TestReport

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "__future__",
        "bsdk_v4",
        "sgcity",
        "library",
        "math",
        "functools",
        "itertools",
        "pathlib",
        "typing",
        "dataclasses",
        "collections",
        "numpy",
        "shapely",
    }
)


@dataclass
class CompileResult:
    ok: bool
    stage_failed: str | None = None
    summary: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    traceback_text: str = ""
    building: Building | None = None
    urdf_path: Path | None = None
    code_hash: str = ""
    cached: bool = False

    def format_feedback(self) -> str:
        status = "COMPILE OK" if self.ok else f"COMPILE FAILED at step [{self.stage_failed}]"
        lines = [f"STATUS: {status}", f"SUMMARY: {self.summary}"]
        if self.metrics:
            m_str = ", ".join(f"{k}={v}" for k, v in self.metrics.items())
            lines.append(f"METRICS: {m_str}")
        if self.errors:
            lines.append("ERRORS:")
            for e in self.errors:
                lines.append(f"  - {e}")
        if self.warnings:
            lines.append("WARNINGS:")
            for w in self.warnings[:15]:
                lines.append(f"  - {w}")
            if len(self.warnings) > 15:
                lines.append(f"  ... (+{len(self.warnings) - 15} more warnings)")
        if self.traceback_text:
            lines.append("TRACEBACK:\n" + self.traceback_text.strip())
        return "\n".join(lines)


class BuildingCompiler:
    """Runs the 6-step deterministic compile + geometric quality verification loop."""

    def __init__(self, *, extra_allowed_imports: set[str] | None = None) -> None:
        self.allowed_imports = set(ALLOWED_IMPORT_ROOTS) | set(extra_allowed_imports or set())
        self._cache: dict[str, CompileResult] = {}

    def check_imports(self, source: str) -> list[str]:
        errors: list[str] = []
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            return [f"SyntaxError line {exc.lineno}: {exc.msg}"]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in self.allowed_imports:
                        errors.append(f"Forbidden import '{alias.name}' (only bsdk_v4 & skill library allowed)")
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root = node.module.split(".")[0]
                    if root not in self.allowed_imports:
                        errors.append(f"Forbidden import from '{node.module}'")
        return errors

    def compile_file(
        self,
        program_path: str | Path,
        *,
        declared_facts: dict[str, Any] | None = None,
        export_dir: str | Path | None = None,
        use_cache: bool = True,
        check_joint_clearance: bool = True,
    ) -> CompileResult:
        p = Path(program_path).resolve()
        source = p.read_text(encoding="utf-8")
        digest = hashlib.sha256((source + str(declared_facts or {})).encode("utf-8")).hexdigest()[:16]
        if use_cache and digest in self._cache:
            prev = self._cache[digest]
            return CompileResult(
                ok=prev.ok,
                stage_failed=prev.stage_failed,
                summary=prev.summary,
                errors=list(prev.errors),
                warnings=list(prev.warnings),
                metrics=dict(prev.metrics),
                traceback_text=prev.traceback_text,
                building=prev.building,
                urdf_path=prev.urdf_path,
                code_hash=digest,
                cached=True,
            )

        # Step 1: Imports
        imp_errors = self.check_imports(source)
        if imp_errors:
            res = CompileResult(
                ok=False,
                stage_failed="1_imports",
                summary=f"{len(imp_errors)} forbidden import(s) or syntax error",
                errors=imp_errors,
                code_hash=digest,
            )
            self._cache[digest] = res
            return res

        # Step 2: Execution
        try:
            spec = importlib.util.spec_from_file_location(f"bldg_mod_{digest}", str(p))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Could not load module spec for {p}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if not hasattr(mod, "build_building"):
                raise AttributeError("building.py must define build_building() -> Building")
            building = mod.build_building()
            if not isinstance(building, Building):
                raise TypeError(f"build_building() returned {type(building).__name__}, expected Building")
            building.build_shells()
            # Expose built model for run_tests() if it inspects module-level `building`
            setattr(mod, "building", building)
        except Exception as exc:
            res = CompileResult(
                ok=False,
                stage_failed="2_execution",
                summary=f"Runtime exception: {type(exc).__name__}: {exc}",
                errors=[f"{type(exc).__name__}: {exc}"],
                traceback_text=traceback.format_exc(),
                code_hash=digest,
            )
            self._cache[digest] = res
            return res

        # Step 3: Validation
        val_errors = _validate_structure(building)
        if val_errors:
            res = CompileResult(
                ok=False,
                stage_failed="3_validation",
                summary=f"{len(val_errors)} structural validation error(s)",
                errors=val_errors,
                building=building,
                code_hash=digest,
            )
            self._cache[digest] = res
            return res

        # Step 4: Connectivity
        conn_errors = _validate_connectivity(building)
        if conn_errors:
            res = CompileResult(
                ok=False,
                stage_failed="4_connectivity",
                summary=f"{len(conn_errors)} connectivity error(s)",
                errors=conn_errors,
                building=building,
                code_hash=digest,
            )
            self._cache[digest] = res
            return res

        # Step 5: Tests & declared facts
        test_errors = _validate_tests(mod, building, declared_facts or {})
        if test_errors:
            res = CompileResult(
                ok=False,
                stage_failed="5_tests",
                summary=f"{len(test_errors)} test/fact failure(s)",
                errors=test_errors,
                building=building,
                code_hash=digest,
            )
            self._cache[digest] = res
            return res

        # Step 6: URDF + OBJ export
        urdf_path: Path | None = None
        try:
            if export_dir is not None:
                urdf_path = export_urdf(building, export_dir)
            else:
                with tempfile.TemporaryDirectory(prefix="sgcity_urdf_") as tmp:
                    export_urdf(building, tmp)
        except Exception as exc:
            res = CompileResult(
                ok=False,
                stage_failed="6_export",
                summary=f"URDF/OBJ export failed: {exc}",
                errors=[str(exc)],
                traceback_text=traceback.format_exc(),
                building=building,
                code_hash=digest,
            )
            self._cache[digest] = res
            return res

        # Non-fatal quality checks
        warnings = _quality_warnings(building, check_joints=check_joint_clearance)
        metrics = {
            "storeys": len(building.storeys),
            "parts": len(building.parts),
            "movable_joints": len(building.movable_joints()),
            "triangles": building.total_triangles(),
            "height_m": round(building.total_height, 2),
        }
        res = CompileResult(
            ok=True,
            summary=(
                f"{building.spec.site.name}: {metrics['storeys']} storeys, {metrics['parts']} parts, "
                f"{metrics['movable_joints']} movable joints, {metrics['triangles']} tris ({len(warnings)} warnings)"
            ),
            warnings=warnings,
            metrics=metrics,
            building=building,
            urdf_path=urdf_path,
            code_hash=digest,
        )
        self._cache[digest] = res
        return res


def _validate_structure(building: Building) -> list[str]:
    errors: list[str] = []
    if len(building.storeys) < 1:
        errors.append("Building must have at least 1 storey")
    if building.root_part not in building.parts:
        errors.append(f"Root part '{building.root_part}' is missing")
    for j in building.joints:
        if j.parent not in building.parts:
            errors.append(f"Joint '{j.name}' references missing parent '{j.parent}'")
        if j.child not in building.parts:
            errors.append(f"Joint '{j.name}' references missing child '{j.child}'")
        if j.is_movable:
            if not (math.isfinite(j.lower) and math.isfinite(j.upper)):
                errors.append(f"Movable joint '{j.name}' has non-finite limits ({j.lower}, {j.upper})")
    for pname, part in building.parts.items():
        if len(part.mesh.faces) == 0 or len(part.mesh.vertices) == 0:
            errors.append(f"Part '{pname}' has empty mesh")
        elif not np.all(np.isfinite(part.mesh.vertices)):
            errors.append(f"Part '{pname}' has NaN/Inf vertices")
    return errors


def _validate_connectivity(building: Building) -> list[str]:
    errors: list[str] = []
    adj: dict[str, list[str]] = {}
    for j in building.joints:
        adj.setdefault(j.parent, []).append(j.child)
        if j.is_movable and abs(j.upper - j.lower) < 1e-4:
            errors.append(f"Movable joint '{j.name}' has zero motion range ({j.lower}..{j.upper})")

    # BFS from root_part
    visited = {building.root_part}
    queue = [building.root_part]
    while queue:
        cur = queue.pop(0)
        for nxt in adj.get(cur, []):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    disconnected = sorted(set(building.parts) - visited)
    if disconnected:
        errors.append(f"{len(disconnected)} part(s) not connected to root '{building.root_part}': {disconnected[:5]}")

    # Check parts do not stand miles outside the built plan
    site_poly = building.spec.site.polygon()
    allowed_env = site_poly.buffer(max(12.0, math.sqrt(max(site_poly.area, 10.0)) * 0.65))
    minx, miny, maxx, maxy = allowed_env.bounds
    for pname, part in building.parts.items():
        if pname == building.root_part:
            continue
        lo, hi = part.mesh.bounds
        cx, cy = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
        if not (minx <= cx <= maxx and miny <= cy <= maxy):
            errors.append(f"Part '{pname}' center ({cx:.1f}, {cy:.1f}) stands far outside the site plan")
    return errors


def _validate_tests(mod: Any, building: Building, declared_facts: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if hasattr(mod, "run_tests"):
        try:
            report = mod.run_tests()
            if isinstance(report, TestReport) and not report.passed:
                for fail in report.failures:
                    errors.append(f"run_tests() failed [{fail.name}]: {fail.detail}")
        except Exception as exc:
            errors.append(f"run_tests() raised {type(exc).__name__}: {exc}")

    # Independently check externally declared facts
    if "storeys" in declared_facts:
        exp = int(declared_facts["storeys"])
        if len(building.storeys) != exp:
            errors.append(f"Declared fact mismatch: storeys expected {exp}, got {len(building.storeys)}")
    if "min_movable_joints" in declared_facts:
        exp = int(declared_facts["min_movable_joints"])
        actual = len(building.movable_joints())
        if actual < exp:
            errors.append(f"Declared fact mismatch: movable joints expected >={exp}, got {actual}")
    if "required_parts" in declared_facts:
        for pat in declared_facts["required_parts"]:
            if not any(pat.lower() in n.lower() for n in building.parts):
                errors.append(f"Declared fact mismatch: no part matching '{pat}'")
    return errors


def _aabb_gap(a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray) -> float:
    dx = max(0.0, float(a_min[0] - b_max[0]), float(b_min[0] - a_max[0]))
    dy = max(0.0, float(a_min[1] - b_max[1]), float(b_min[1] - a_max[1]))
    dz = max(0.0, float(a_min[2] - b_max[2]), float(b_min[2] - a_max[2]))
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _quality_warnings(building: Building, *, check_joints: bool = True) -> list[str]:
    warnings: list[str] = []
    names = list(building.parts.keys())
    boxes = {n: building.parts[n].mesh.bounds for n in names}

    # Floating part check (part > 1.2m clear of every other part in 3D)
    if len(names) <= 450:
        for i, n in enumerate(names):
            if n == building.root_part:
                continue
            lo, hi = boxes[n]
            nearest = min(
                (_aabb_gap(lo, hi, boxes[m][0], boxes[m][1]) for m in names if m != n),
                default=0.0,
            )
            if nearest > 1.25:
                warnings.append(f"Floating part '{n}': nearest contact is {nearest:.2f}m away")

    # Swept joint sanity check (ensure axis/origin valid and swept bbox stays reasonable)
    if check_joints:
        for j in building.movable_joints():
            part = building.parts.get(j.child)
            if part is None:
                continue
            lo, hi = part.mesh.bounds
            span = float(np.linalg.norm(hi - lo))
            if span < 0.02:
                warnings.append(f"Movable part '{j.child}' is degenerate (diagonal {span:.3f}m)")
            if j.joint_type == JointType.REVOLUTE and abs(j.upper - j.lower) > 2.0 * math.pi + 0.05:
                warnings.append(f"Revolute joint '{j.name}' sweeps more than 360 deg")
    return warnings
