"""Generative checks for the field-routed orchestrator planning prompt.

Each case builds a Croissant field subset and asks the same planning prompt
for a plan, once for a single CSV and once for three related CSV files. The
plan must contain the players for those field types and no players for types
that are absent. The context does not change which players are expected.

Field groups, taken from the Croissant subset:

- descriptive: name, description, keywords, inLanguage
- spatial_temporal: spatialCoverage, temporalCoverage, spatial, temporal
- structured: filesets, recordsets

Run from the repository root:

    python -m unittest genai_unit_tests.orchestrator.test_planning_prompt
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.config import (
    GOOGLE_API_KEY,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    PLANNING_TEMPERATURE,
    SURF_API_BASE,
    SURF_API_KEY,
)
from src.orchestrator.orchestrator import Orchestrator
from src.orchestrator.prompts import get_planning_prompt
from src.orchestrator.utils import validate_plan_dataflow
from src.standards.croissant import croissant_standard_subset
from src.standards.schema_builder import build_prompt_template

DESCRIPTIVE = ("name", "description", "keywords", "inLanguage")
SPATIAL_TEMPORAL = ("spatialCoverage", "temporalCoverage", "spatial", "temporal")
STRUCTURED = ("filesets", "recordsets")
PREVIEW = "dataset_schema_preview"
RELATIONS = "relationship_analyst"
SPATIAL = "spatial_temporal_specialist"
FULL = "croissant_metadata_generator"
PANGAEA = "croissant_pangaea_metadata_generator"
INATURALIST = "croissant_inaturalist_metadata_generator"

# Full groups, each group alone, each pair, one partial mix, and the two
# exact generator field sets.
CONTEXTS = {
    "single_csv": {
        "dataset_info": (
            "Context Name: sample\n"
            "Context Type: single_csv\n"
            "Multi-CSV: False\n"
            "Resources: data\n\n"
            "Resource Details:\n"
            "  - data: 1200 items, 6 fields (eventDate, decimalLatitude, "
            "decimalLongitude, species, count...)"
        ),
        "dataset_name": "sample",
        "table_names": "data",
        "file_type": "SINGLE_CSV",
    },
    "multi_csv": {
        "dataset_info": (
            "Context Name: survey\n"
            "Context Type: multi_csv\n"
            "Multi-CSV: True\n"
            "Resources: samples, species, observations\n\n"
            "Resource Details:\n"
            "  - samples: 300 items, 5 fields (sample_id, date, lat, lon, site)\n"
            "  - species: 80 items, 3 fields (species_id, name, family)\n"
            "  - observations: 2400 items, 4 fields (sample_id, species_id, "
            "count, method)\n\n"
            "Discovered Relationships:\n"
            "  - observations.sample_id -> samples.sample_id (many_to_one)\n"
            "  - observations.species_id -> species.species_id (many_to_one)"
        ),
        "dataset_name": "survey",
        "table_names": "samples, species, observations",
        "file_type": "MULTI_CSV",
    },
}

CASES = (
    ("all_fields", DESCRIPTIVE + SPATIAL_TEMPORAL + STRUCTURED),
    ("spatial_temporal_only", SPATIAL_TEMPORAL),
    ("descriptive_only", DESCRIPTIVE),
    ("structured_only", STRUCTURED),
    ("descriptive_and_spatial_temporal", DESCRIPTIVE + SPATIAL_TEMPORAL),
    ("descriptive_and_structured", DESCRIPTIVE + STRUCTURED),
    ("spatial_temporal_and_structured", SPATIAL_TEMPORAL + STRUCTURED),
    (
        "descriptive_and_spatial_subset",
        ("name", "description", "spatialCoverage", "temporalCoverage"),
    ),
    ("pangaea_descriptive", ("name", "description", "keywords")),
    ("inaturalist_coverage", ("spatialCoverage", "temporalCoverage")),
)

EXPECTED_PLAYERS = {
    "all_fields": (PREVIEW, RELATIONS, SPATIAL, FULL),
    "spatial_temporal_only": (SPATIAL, FULL),
    "descriptive_only": (PREVIEW, FULL),
    "structured_only": (PREVIEW, RELATIONS, FULL),
    "descriptive_and_spatial_temporal": (PREVIEW, SPATIAL, FULL),
    "descriptive_and_structured": (PREVIEW, RELATIONS, FULL),
    "spatial_temporal_and_structured": (PREVIEW, RELATIONS, SPATIAL, FULL),
    "descriptive_and_spatial_subset": (PREVIEW, SPATIAL, FULL),
    "pangaea_descriptive": (PREVIEW, PANGAEA),
    "inaturalist_coverage": (SPATIAL, INATURALIST),
}


def _missing_credentials(provider: str | None = None) -> str | None:
    """Return why the chosen provider cannot be called, if it cannot."""
    selected = provider or LLM_PROVIDER
    if selected == "google" and not GOOGLE_API_KEY:
        return "GOOGLE_API_KEY is not set"
    if selected == "openai" and not OPENAI_API_KEY:
        return "OPENAI_API_KEY is not set"
    if selected == "surf" and not (SURF_API_BASE and SURF_API_KEY):
        return "SURF_API_BASE and SURF_API_KEY are not both set"
    if selected not in {"google", "openai", "surf"}:
        return f"unsupported LLM provider {selected!r}"
    return None


def _standard_text(field_names: tuple[str, ...]) -> str:
    """Render a Croissant subset in the same shape as the registered standards."""
    spec = {
        name: croissant_standard_subset[name]
        for name in croissant_standard_subset
        if name in field_names
    }
    return build_prompt_template(spec)


def _outputs_of(steps: list[dict], player: str) -> set[str]:
    return {
        output
        for step in steps[:-1]
        if step["player"] == player
        for output in step["outputs"]
    }


def _assert_plan(
    steps: list[dict], label: str, resources: tuple[str, ...] = ()
) -> None:
    """Fail when the plan does not match the players and wiring for this subset."""
    players = [step["player"] for step in steps]
    expected = list(EXPECTED_PLAYERS[label])
    final = steps[-1]
    detail = f"{label} players={players} expected={expected}"

    if players != expected:
        raise AssertionError(detail)
    if final["outputs"] != ["metadata_output"]:
        raise AssertionError(f"{detail} final outputs are {final['outputs']}")
    if final["inputs"].get("metadata_standard") != "metadata_standard":
        raise AssertionError(f"{detail} final step does not read metadata_standard")

    final_inputs = set(final["inputs"].values())
    for player in expected[:-1]:
        produced = _outputs_of(steps, player)
        if not produced & final_inputs:
            raise AssertionError(
                f"{detail} final step does not read {player} output {produced}"
            )

    for step in steps:
        unknown = set(step.get("target_resources") or []) - set(resources)
        if unknown:
            raise AssertionError(f"{detail} targets unknown resources {sorted(unknown)}")

    dataflow_ok, dataflow_message = validate_plan_dataflow(steps)
    if not dataflow_ok:
        raise AssertionError(f"{detail}: {dataflow_message}")


def evaluate_planning_prompt(
    provider: str | None = None,
    model_name: str | None = None,
    temperature: float | None = None,
    contexts: tuple[str, ...] = tuple(CONTEXTS),
) -> list[dict]:
    """Run every field subset in every context and return one result row each.

    ``provider`` is ``surf``, ``openai``, or ``google``. ``model_name`` selects
    that provider's model. Omit either argument to use the ``.env`` default.
    ``contexts`` picks keys of :data:`CONTEXTS`.
    """
    selected_provider = provider or LLM_PROVIDER
    missing = _missing_credentials(selected_provider)
    if missing:
        raise RuntimeError(missing)

    orchestrator = Orchestrator(
        topology_name="fast",
        model_name=model_name,
        temperature=PLANNING_TEMPERATURE if temperature is None else temperature,
        provider=selected_provider,
    )
    manifest = orchestrator._generate_player_manifest()
    format_instructions = orchestrator.parser.get_format_instructions()
    prompt = get_planning_prompt()
    results = []
    runs = [(name, label, fields) for name in contexts for label, fields in CASES]
    for context_name, label, field_names in runs:
        context = CONTEXTS[context_name]
        resources = tuple(context["table_names"].split(", "))
        expected = list(EXPECTED_PLAYERS[label])
        row = {
            "context": context_name,
            "subset": label,
            "passed": False,
            "players": "",
            "expected": " → ".join(expected),
            "detail": "",
        }
        try:
            messages = prompt.format_messages(
                **context,
                available_players=manifest,
                metadata_standard=_standard_text(field_names),
                format_instructions=format_instructions,
            )
            plan = orchestrator.parser.invoke(orchestrator.llm.invoke(messages))
            steps = plan.to_dict_list()
            row["players"] = " → ".join(step["player"] for step in steps)
            _assert_plan(steps, label, resources)
            row["passed"] = True
        except Exception as exc:
            row["detail"] = str(exc)
        results.append(row)
    return results


@unittest.skipIf(_missing_credentials(), _missing_credentials() or "")
class TestPlanningPrompt(unittest.TestCase):
    """The planning prompt must use only the players each field subset needs."""

    def test_plan_players_cover_croissant_field_subsets(self):
        results = evaluate_planning_prompt()
        for row in results:
            with self.subTest(context=row["context"], subset=row["subset"]):
                self.assertTrue(row["passed"], row["detail"])


if __name__ == "__main__":
    unittest.main()
