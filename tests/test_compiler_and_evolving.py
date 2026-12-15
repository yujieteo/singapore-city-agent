"""Unit tests for the 6-step compiler, 3 acceptance gates, and mocked Gemini API agent loop."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from bsdk_v4.spec import BuildingSpec, MassZone, SiteSpec, StoreyBand, save_spec
from sgcity.agents import GeminiBuilderAgent
from sgcity.compiler import BuildingCompiler
from sgcity.evolving import gate_form_check, gate_function_test
from sgcity.library.skills import EVOLVED_SKILL_CATALOG


def _write_sample_spec(path: Path) -> None:
    fp = [[-5.0, -4.0], [5.0, -4.0], [5.0, 4.0], [-5.0, 4.0]]
    spec = BuildingSpec(
        site=SiteSpec(
            building_id="mock_bldg",
            name="Mock SG Building",
            district="Civic District",
            address="1 Coleman St",
            lat=1.290,
            lon=103.851,
            footprint=fp,
        ),
        zones=[MassZone(name="main", polygon=fp, z_min=0.0, z_max=11.0)],
        bands=[
            StoreyBand(role="base", count=1, height=4.2, zone="main"),
            StoreyBand(role="shaft", count=2, height=3.4, zone="main"),
        ],
    )
    save_spec(spec, path)


def test_compiler_blocks_forbidden_imports(tmp_path: Path) -> None:
    prog = tmp_path / "building.py"
    prog.write_text("import os\ndef build_building(): return None\n", encoding="utf-8")
    res = BuildingCompiler().compile_file(prog)
    assert not res.ok
    assert res.stage_failed == "1_imports"


def test_all_evolved_skills_pass_function_and_form_gates() -> None:
    for name, meta in EVOLVED_SKILL_CATALOG.items():
        ft_ok, ft_errs = gate_function_test(meta["fn"], meta["smoke_kwargs"])
        assert ft_ok, f"{name} failed Gate 1: {ft_errs}"
        fc_ok, fc_errs = gate_form_check(meta["fn"])
        assert fc_ok, f"{name} failed Gate 2: {fc_errs}"


def test_gemini_api_builder_loop_with_plan_gate(tmp_path: Path) -> None:
    _write_sample_spec(tmp_path / "spec.json")
    valid_program = """from pathlib import Path
from bsdk_v4 import assemble, load_spec, TestContext
from sgcity.library import add_five_foot_way, add_louvered_shutters

HERE = Path(__file__).parent

def build_building():
    b = assemble(load_spec(HERE / "spec.json"))
    add_five_foot_way(b, side="front", bays=3, arcade_depth=1.5)
    add_louvered_shutters(b, side="front", bays=3)
    return b

def run_tests():
    ctx = TestContext(building)
    ctx.expect_storeys(3)
    ctx.expect_articulated(min_count=4)
    return ctx.report()
"""

    turns = [
        # Turn 1: declare_concepts + submit_plan
        SimpleNamespace(
            id="int_1",
            usage=SimpleNamespace(total_input_tokens=1000, total_output_tokens=200),
            steps=[
                SimpleNamespace(type="function_call", id="c1", name="declare_concepts", arguments={"storeys": 3, "min_movable_joints": 4}),
                SimpleNamespace(
                    type="function_call",
                    id="c2",
                    name="submit_plan",
                    arguments={
                        "observations": "3-storey shophouse",
                        "facade_system": "3 front bays",
                        "element_families": "five_foot_way, louvered_shutters",
                        "shapes": "louvered shutter leaves + arches",
                        "articulation": "revolute doors and shutters",
                    },
                ),
            ],
        ),
        # Turn 2: write_file + compile_model
        SimpleNamespace(
            id="int_2",
            usage=SimpleNamespace(total_input_tokens=1500, total_output_tokens=400),
            steps=[
                SimpleNamespace(type="function_call", id="c3", name="write_file", arguments={"content": valid_program}),
                SimpleNamespace(type="function_call", id="c4", name="compile_model", arguments={}),
            ],
        ),
        # Turn 3: final text conclusion
        SimpleNamespace(
            id="int_3",
            usage=SimpleNamespace(total_input_tokens=1600, total_output_tokens=100),
            steps=[],
            output_text="Building compiled cleanly and matches all visual checks.",
        ),
    ]

    class _MockClient:
        def __init__(self) -> None:
            self.idx = 0
            self.interactions = self

        def create(self, **kwargs):
            out = turns[self.idx]
            self.idx += 1
            return out

    agent = GeminiBuilderAgent(config_name="evolve-hydrogen", max_turns=5)
    res, trace = agent.run(tmp_path, client=_MockClient())
    assert res is not None and res.ok
    assert trace.final_ok
    assert trace.plan_submitted
    assert trace.compile_attempts == 1
    assert (tmp_path / "trace.json").exists()
    assert (tmp_path / "urdf" / "building.urdf").exists()
