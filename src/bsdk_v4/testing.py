"""Building-specific assertion context (run_tests) for bsdk_v4 (Sec. A.3 & E)."""

from __future__ import annotations

from dataclasses import dataclass, field

from bsdk_v4.building import Building


@dataclass
class TestAssertion:
    name: str
    passed: bool
    detail: str


@dataclass
class TestReport:
    assertions: list[TestAssertion] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(a.passed for a in self.assertions)

    @property
    def failures(self) -> list[TestAssertion]:
        return [a for a in self.assertions if not a.passed]

    def summary(self) -> str:
        n_ok = sum(1 for a in self.assertions if a.passed)
        return f"{n_ok}/{len(self.assertions)} tests passed"


class TestContext:
    """Declarative verification helper used inside building.py::run_tests()."""

    def __init__(self, building: Building) -> None:
        self.building = building
        self._assertions: list[TestAssertion] = []

    def check(self, name: str, condition: bool, detail: str = "") -> None:
        self._assertions.append(TestAssertion(name=name, passed=bool(condition), detail=detail))

    def expect_storeys(self, expected: int, *, tolerance: int = 0) -> None:
        actual = len(self.building.storeys)
        ok = abs(actual - expected) <= tolerance
        self.check("storeys", ok, f"expected {expected}±{tolerance}, got {actual}")

    def expect_height_range(self, min_h: float, max_h: float) -> None:
        actual = self.building.total_height
        ok = min_h <= actual <= max_h
        self.check("height_range", ok, f"expected [{min_h:.1f}, {max_h:.1f}]m, got {actual:.2f}m")

    def expect_articulated(self, min_count: int = 1) -> None:
        actual = len(self.building.movable_joints())
        self.check("articulated_joints", actual >= min_count, f"expected >={min_count} movable joints, got {actual}")

    def expect_elevator(self) -> None:
        has_el = any("elevator" in name.lower() for name in self.building.parts)
        self.check("elevator", has_el, "elevator part present" if has_el else "no elevator part found")

    def expect_part_pattern(self, substring: str, *, min_count: int = 1) -> None:
        low = substring.lower()
        hits = [n for n in self.building.parts if low in n.lower()]
        self.check(
            f"part_pattern:{substring}",
            len(hits) >= min_count,
            f"expected >={min_count} parts matching '{substring}', got {len(hits)}",
        )

    def expect_semantic_class(self, sem_class: str, *, min_count: int = 1) -> None:
        hits = [p for p in self.building.parts.values() if p.semantic_class == sem_class]
        self.check(
            f"semantic:{sem_class}",
            len(hits) >= min_count,
            f"expected >={min_count} parts of class '{sem_class}', got {len(hits)}",
        )

    def report(self) -> TestReport:
        return TestReport(assertions=list(self._assertions))
