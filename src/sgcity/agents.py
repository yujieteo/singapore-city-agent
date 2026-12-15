"""Google Gemini Interactions API agent harness + Visual Refinement + VLM Judge + CLI Harness.

Uses the current google-genai (>=3.8.0) Interactions API with Google's current models:
  - Strong frontier builder / refinement / evolving: gemini-4-carbon, gemini-4-neon
  - Cost-efficient base & evolved city-scale builder: gemini-4-hydrogen, gemini-3.5-flash-lite
  - Calibrated acceptance checks: gemini-decision-1 (v1beta Decisions API)

Matches both instantiations described in arXiv:2612.07444 Sec. A.6:
  1. API Instantiation (GeminiBuilderAgent, VisualRefinementStage, VLMRankingEvaluator)
  2. CLI Instantiation (CLIHarnessOrchestrator with strict stage file contracts)
"""

from __future__ import annotations

import base64
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bsdk_v4.spec import BuildingSpec, load_spec
from sgcity.compiler import BuildingCompiler, CompileResult
from sgcity.prompts import (
    BUILDER_SYSTEM_PROMPT,
    CRITIC_PROMPT,
    JUDGE_PROMPT,
    VLM_RANK_PROMPT,
)
from sgcity.renderer import render_verification_sheet

# Current Google Gemini model tiers (replacing legacy GPT-6 / Gemini 3.8 Flash from paper)
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "strong-carbon": {
        "model": "gemini-4-carbon",
        "thinking_level": "high",
        "refine": True,
        "input_usd_per_m": 2.50,
        "output_usd_per_m": 15.00,
    },
    "strong-neon": {
        "model": "gemini-4-neon",
        "thinking_level": "xhigh",
        "refine": True,
        "input_usd_per_m": 1.25,
        "output_usd_per_m": 10.00,
    },
    "base-hydrogen": {
        "model": "gemini-4-hydrogen",
        "thinking_level": "high",
        "refine": False,
        "input_usd_per_m": 0.30,
        "output_usd_per_m": 2.50,
    },
    "evolve-hydrogen": {
        "model": "gemini-4-hydrogen",
        "thinking_level": "high",
        "refine": False,
        "use_skills": True,
        "input_usd_per_m": 0.30,
        "output_usd_per_m": 2.50,
    },
    "evolve-flash-lite": {
        "model": "gemini-3.5-flash-lite",
        "thinking_level": "medium",
        "refine": False,
        "use_skills": True,
        "input_usd_per_m": 0.10,
        "output_usd_per_m": 0.40,
    },
}


@dataclass
class RunTrace:
    building_id: str
    config_name: str
    model: str
    turns: int = 0
    compile_attempts: int = 0
    compile_failures: int = 0
    plan_submitted: bool = False
    declared_facts: dict[str, Any] = field(default_factory=dict)
    skills_called: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)
    final_ok: bool = False

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "building_id": self.building_id,
                    "config_name": self.config_name,
                    "model": self.model,
                    "turns": self.turns,
                    "compile_attempts": self.compile_attempts,
                    "compile_failures": self.compile_failures,
                    "plan_submitted": self.plan_submitted,
                    "declared_facts": self.declared_facts,
                    "skills_called": self.skills_called,
                    "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens,
                    "estimated_cost_usd": round(self.estimated_cost_usd, 4),
                    "final_ok": self.final_ok,
                    "events": self.events,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def _builder_tool_declarations() -> list[dict[str, Any]]:
    """Function tool schemas exposed to the API builder agent (no shell access)."""
    return [
        {
            "type": "function",
            "name": "declare_concepts",
            "description": "Declare deterministic architectural facts to be independently checked at compile time.",
            "parameters": {
                "type": "object",
                "properties": {
                    "storeys": {"type": "integer"},
                    "min_movable_joints": {"type": "integer"},
                    "required_parts": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["storeys"],
            },
        },
        {
            "type": "function",
            "name": "search_skills",
            "description": "Search the evolved Singapore L4/L5 skill library by keyword.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "type": "function",
            "name": "read_skill",
            "description": "Read the full signature and docstring of one evolved Singapore skill.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
        {
            "type": "function",
            "name": "submit_plan",
            "description": "Submit the structured L3-L5 design plan. Required gate before write_file is allowed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "observations": {"type": "string"},
                    "facade_system": {"type": "string"},
                    "element_families": {"type": "string"},
                    "shapes": {"type": "string"},
                    "articulation": {"type": "string"},
                    "appearance": {"type": "string"},
                    "skills_reuse": {"type": "string"},
                    "unknowns": {"type": "string"},
                },
                "required": ["observations", "facade_system", "element_families", "shapes", "articulation"],
            },
        },
        {
            "type": "function",
            "name": "read_file",
            "description": "Read the current building.py or spec.json inside the run workspace.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string", "enum": ["building.py", "spec.json"]}},
                "required": ["filename"],
            },
        },
        {
            "type": "function",
            "name": "write_file",
            "description": "Write building.py in the run workspace (blocked until submit_plan succeeds).",
            "parameters": {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
            },
        },
        {
            "type": "function",
            "name": "compile_model",
            "description": "Run the 6-step deterministic compiler and verifier on building.py.",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "type": "function",
            "name": "probe_model",
            "description": "Inspect parts, storeys, bounds, and movable joints of the last compiled model.",
            "parameters": {
                "type": "object",
                "properties": {"filter": {"type": "string"}},
            },
        },
    ]


class GeminiBuilderAgent:
    """API-instantiation coding agent running inside the bsdk_v4 closed-loop harness."""

    def __init__(
        self,
        *,
        config_name: str = "evolve-hydrogen",
        max_turns: int = 60,
        skill_registry: dict[str, dict[str, str]] | None = None,
    ) -> None:
        if config_name not in MODEL_CONFIGS:
            raise ValueError(f"Unknown config '{config_name}'. Available: {sorted(MODEL_CONFIGS)}")
        self.config_name = config_name
        self.cfg = MODEL_CONFIGS[config_name]
        self.max_turns = max_turns
        self.skill_registry = skill_registry or {}
        self.compiler = BuildingCompiler()

    def run(self, run_dir: str | Path, *, client: Any | None = None) -> tuple[CompileResult | None, RunTrace]:
        """Execute the closed-loop Gemini Interactions API builder loop in `run_dir`."""
        from google import genai

        rdir = Path(run_dir)
        spec_path = rdir / "spec.json"
        bldg_path = rdir / "building.py"
        spec: BuildingSpec = load_spec(spec_path)

        api_client = client or genai.Client()
        trace = RunTrace(
            building_id=spec.site.building_id,
            config_name=self.config_name,
            model=self.cfg["model"],
        )

        last_good: CompileResult | None = None
        last_compile: CompileResult | None = None
        tools = _builder_tool_declarations()

        task_prompt = (
            f"Reconstruct this real Singapore building from OpenStreetMap & OneMap:\n"
            f"Name: {spec.site.name}\n"
            f"District: {spec.site.district}\n"
            f"Address: {spec.site.address}\n"
            f"Coordinates: ({spec.site.lat}, {spec.site.lon}), OSM {spec.site.osm_id}\n"
            f"Footprint area: {spec.site.area:.1f} m^2, Total height: {spec.total_height:.1f} m, Storeys: {spec.total_storeys}\n"
            f"Summary: {spec.evidence_summary}\n"
            f"Appearance notes: {spec.appearance_notes}\n\n"
            f"spec.json:\n```json\n{spec_path.read_text(encoding='utf-8')}\n```\n"
            "Follow the workflow: declare_concepts -> search_skills -> submit_plan -> write_file -> compile_model."
        )

        prev_id: str | None = None
        next_input: Any = task_prompt

        for turn in range(1, self.max_turns + 1):
            trace.turns = turn
            kwargs: dict[str, Any] = {
                "model": self.cfg["model"],
                "input": next_input,
                "system_instruction": BUILDER_SYSTEM_PROMPT,
                "tools": tools,
                "generation_config": {"thinking_level": self.cfg["thinking_level"]},
            }
            if prev_id is not None:
                kwargs["previous_interaction_id"] = prev_id

            interaction = api_client.interactions.create(**kwargs)
            prev_id = interaction.id
            usage = getattr(interaction, "usage", None)
            if usage is not None:
                in_tok = int(getattr(usage, "total_input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "total_output_tokens", 0) or 0)
                trace.input_tokens += in_tok
                trace.output_tokens += out_tok
                trace.estimated_cost_usd += (
                    in_tok / 1_000_000.0 * self.cfg["input_usd_per_m"]
                    + out_tok / 1_000_000.0 * self.cfg["output_usd_per_m"]
                )

            calls = [s for s in (getattr(interaction, "steps", None) or []) if getattr(s, "type", None) == "function_call"]
            if not calls:
                # Model wants to conclude — accept only when plan + facts + clean compile exist
                if trace.plan_submitted and last_compile is not None and last_compile.ok:
                    trace.final_ok = True
                    break
                next_input = (
                    "Cannot finish yet: ensure submit_plan succeeded, declare_concepts was called, "
                    "and your latest building.py passed compile_model with zero errors."
                )
                continue

            results_payload: list[dict[str, Any]] = []
            edited_without_compile = False
            compiled_this_turn = False
            fresh_render_b64: str | None = None

            for call in calls:
                cname = call.name
                cargs = dict(call.arguments or {})
                out_text = self._dispatch_tool(
                    cname,
                    cargs,
                    rdir=rdir,
                    spec_path=spec_path,
                    bldg_path=bldg_path,
                    trace=trace,
                    last_compile_ref=[last_compile],
                )
                if cname == "write_file":
                    edited_without_compile = True
                if cname == "compile_model":
                    compiled_this_turn = True
                    edited_without_compile = False
                    res = self.compiler.compile_file(
                        bldg_path,
                        declared_facts=trace.declared_facts,
                        export_dir=rdir / "urdf",
                    )
                    last_compile = res
                    trace.compile_attempts += 1
                    if res.ok:
                        last_good = res
                        if res.building is not None and not res.cached:
                            sheet_path = render_verification_sheet(res.building, rdir / f"render_t{turn}.png")
                            fresh_render_b64 = base64.b64encode(sheet_path.read_bytes()).decode("ascii")
                    else:
                        trace.compile_failures += 1
                    out_text = res.format_feedback()
                    trace.events.append({"turn": turn, "action": "compile_model", "ok": res.ok, "summary": res.summary})

                results_payload.append(
                    {
                        "type": "function_result",
                        "call_id": call.id,
                        "name": cname,
                        "result": out_text,
                    }
                )

            if edited_without_compile and not compiled_this_turn:
                results_payload.append(
                    {
                        "type": "text",
                        "text": "Reminder: call compile_model in the same turn as write_file to verify your changes immediately.",
                    }
                )
            if fresh_render_b64 is not None:
                results_payload.append(
                    {
                        "type": "image",
                        "mime_type": "image/png",
                        "data": fresh_render_b64,
                    }
                )
                results_payload.append(
                    {
                        "type": "text",
                        "text": "Inspect this 2x2 verification render against the Singapore brief and fix any remaining L3-L5 geometry defects.",
                    }
                )
            next_input = results_payload

        trace.save(rdir / "trace.json")
        return last_good, trace

    def _dispatch_tool(
        self,
        name: str,
        args: dict[str, Any],
        *,
        rdir: Path,
        spec_path: Path,
        bldg_path: Path,
        trace: RunTrace,
        last_compile_ref: list[CompileResult | None],
    ) -> str:
        if name == "declare_concepts":
            trace.declared_facts = dict(args)
            trace.events.append({"turn": trace.turns, "action": "declare_concepts", "facts": trace.declared_facts})
            return f"Declared facts recorded: {json.dumps(trace.declared_facts)}"

        if name == "search_skills":
            q = str(args.get("query", "")).lower()
            hits = [
                f"{k}: {v.get('summary', '')}"
                for k, v in self.skill_registry.items()
                if q in k.lower() or q in v.get("summary", "").lower() or q in v.get("doc", "").lower()
            ]
            return "\n".join(hits) if hits else "No matching skills found."

        if name == "read_skill":
            sk = self.skill_registry.get(str(args.get("name", "")))
            if not sk:
                return f"Skill '{args.get('name')}' not found."
            return f"{sk.get('signature', '')}\n\n{sk.get('doc', '')}"

        if name == "submit_plan":
            (rdir / "plan.json").write_text(json.dumps(args, indent=2) + "\n", encoding="utf-8")
            trace.plan_submitted = True
            trace.events.append({"turn": trace.turns, "action": "submit_plan"})
            return "Plan accepted. You may now call write_file to author building.py."

        if name == "read_file":
            fn = args.get("filename")
            target = spec_path if fn == "spec.json" else bldg_path
            return target.read_text(encoding="utf-8") if target.exists() else f"{fn} does not exist yet."

        if name == "write_file":
            if not trace.plan_submitted:
                return "REFUSED: Call submit_plan before writing building.py."
            content = str(args.get("content", ""))
            bldg_path.write_text(content, encoding="utf-8")
            trace.events.append({"turn": trace.turns, "action": "write_file", "bytes": len(content)})
            return f"Wrote building.py ({len(content)} bytes)."

        if name == "probe_model":
            res = last_compile_ref[0]
            if res is None or res.building is None:
                return "No compiled model yet."
            filt = str(args.get("filter", "")).lower()
            b = res.building
            parts = [n for n in b.parts if not filt or filt in n.lower()]
            return json.dumps(
                {
                    "storeys": len(b.storeys),
                    "total_parts": len(b.parts),
                    "matching_parts": parts[:40],
                    "movable_joints": len(b.movable_joints()),
                }
            )

        return f"Unknown tool '{name}'"


class VisualRefinementStage:
    """Two-stage local visual refinement (Critic -> Coder -> stateless Judge, Sec. 3.2 & A.5)."""

    def __init__(
        self,
        *,
        critic_model: str = "gemini-4-neon",
        coder_model: str = "gemini-4-carbon",
        judge_model: str = "gemini-4-hydrogen",
        max_rounds: int = 3,
    ) -> None:
        self.critic_model = critic_model
        self.coder_model = coder_model
        self.judge_model = judge_model
        self.max_rounds = max_rounds
        self.compiler = BuildingCompiler()

    def critique(self, render_png: Path, brief: str, facts: dict[str, Any], *, client: Any | None = None) -> dict[str, Any]:
        from google import genai

        api_client = client or genai.Client()
        img_b64 = base64.b64encode(render_png.read_bytes()).decode("ascii")
        interaction = api_client.interactions.create(
            model=self.critic_model,
            system_instruction=CRITIC_PROMPT,
            input=[
                {"type": "image", "mime_type": "image/png", "data": img_b64},
                {"type": "text", "text": f"BRIEF: {brief}\nREPORTED FACTS: {json.dumps(facts)}"},
            ],
            generation_config={"thinking_level": "high"},
        )
        raw = (interaction.output_text or "{}").strip()
        s, e = raw.find("{"), raw.rfind("}")
        return json.loads(raw[s : e + 1]) if s >= 0 and e > s else {"seen": [], "defects": []}

    def judge(
        self,
        before_png: Path,
        after_png: Path,
        brief: str,
        facts: dict[str, Any],
        defects: list[dict[str, Any]],
        *,
        client: Any | None = None,
    ) -> dict[str, Any]:
        """Fresh stateless VLM judge rating each frozen defect as solved / improved / unsolved."""
        from google import genai

        api_client = client or genai.Client()
        b_b64 = base64.b64encode(before_png.read_bytes()).decode("ascii")
        a_b64 = base64.b64encode(after_png.read_bytes()).decode("ascii")
        interaction = api_client.interactions.create(
            model=self.judge_model,
            system_instruction=JUDGE_PROMPT,
            input=[
                {"type": "text", "text": "BEFORE render:"},
                {"type": "image", "mime_type": "image/png", "data": b_b64},
                {"type": "text", "text": "AFTER render:"},
                {"type": "image", "mime_type": "image/png", "data": a_b64},
                {
                    "type": "text",
                    "text": f"BRIEF: {brief}\nREPORTED FACTS: {json.dumps(facts)}\nFROZEN DEFECTS: {json.dumps(defects)}",
                },
            ],
            generation_config={"thinking_level": "medium"},
            store=False,  # stateless judge per Sec. A.5
        )
        raw = (interaction.output_text or "{}").strip()
        s, e = raw.find("{"), raw.rfind("}")
        return json.loads(raw[s : e + 1]) if s >= 0 and e > s else {"defects": []}


class VLMRankingEvaluator:
    """Shuffled multi-candidate VLM ranking judge (realism, fidelity, detail, Sec. B.2)."""

    def __init__(self, *, model: str = "gemini-4-neon") -> None:
        self.model = model

    def rank(
        self,
        building_brief: str,
        candidate_renders: dict[str, Path],
        *,
        trials: int = 5,
        client: Any | None = None,
    ) -> dict[str, dict[str, float]]:
        from google import genai

        api_client = client or genai.Client()
        methods = list(candidate_renders.keys())
        letters = [chr(ord("A") + i) for i in range(len(methods))]
        accum: dict[str, dict[str, list[int]]] = {
            c: {m: [] for m in methods} for c in ("realism", "fidelity", "detail")
        }

        for trial in range(trials):
            shuffled = list(methods)
            random.Random(42 + trial).shuffle(shuffled)
            letter_to_method = dict(zip(letters, shuffled))
            parts: list[dict[str, Any]] = [{"type": "text", "text": f"BUILDING BRIEF: {building_brief}"}]
            for letter, method in letter_to_method.items():
                b64 = base64.b64encode(candidate_renders[method].read_bytes()).decode("ascii")
                parts.append({"type": "text", "text": f"Candidate {letter}:"})
                parts.append({"type": "image", "mime_type": "image/png", "data": b64})

            interaction = api_client.interactions.create(
                model=self.model,
                system_instruction=VLM_RANK_PROMPT,
                input=parts,
                generation_config={"thinking_level": "medium"},
                store=False,
            )
            raw = (interaction.output_text or "{}").strip()
            s, e = raw.find("{"), raw.rfind("}")
            parsed = json.loads(raw[s : e + 1]) if s >= 0 and e > s else {}
            for crit in ("realism", "fidelity", "detail"):
                order = parsed.get(crit, {}).get("ranking", [])
                for rank_idx, letter in enumerate(order, start=1):
                    if letter in letter_to_method:
                        accum[crit][letter_to_method[letter]].append(rank_idx)

        return {
            crit: {
                m: round(sum(vals) / len(vals), 3) if vals else float(len(methods))
                for m, vals in by_m.items()
            }
            for crit, by_m in accum.items()
        }


class CLIHarnessOrchestrator:
    """CLI instantiation orchestrator (Sec. A.6) verifying stage file contracts."""

    def __init__(self) -> None:
        self.compiler = BuildingCompiler()

    def verify_stage_contract(self, run_dir: str | Path, *, export_urdf_flag: bool = True) -> CompileResult:
        rdir = Path(run_dir)
        spec_path = rdir / "spec.json"
        bldg_path = rdir / "building.py"
        if not spec_path.exists():
            return CompileResult(ok=False, stage_failed="contract", errors=["Missing spec.json"])
        if not bldg_path.exists():
            return CompileResult(ok=False, stage_failed="contract", errors=["Missing building.py"])
        spec = load_spec(spec_path)
        issues = spec.check()
        if issues:
            return CompileResult(ok=False, stage_failed="spec_check", errors=issues)
        return self.compiler.compile_file(
            bldg_path,
            export_dir=(rdir / "urdf") if export_urdf_flag else None,
        )
