"""
Core Pydantic schemas for the multi-agent system.

This module defines the fundamental data structures:

1. Task: A single, executable unit of work.
2. Plan: A sequence of tasks with optional validation for data flow.
3. StepResult / ExecutionResult: Standard execution outputs for orchestrations.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Task(BaseModel):
    """
    A single, executable step in the agent's plan.

    Attributes:
        task: A short instruction for the player, e.g., 'Detect spatial and temporal columns and calculate their extents'.
        player: The name of the player role responsible for executing this task, e.g., 'data_analyst'.
        rationale: The reasoning for why this step is necessary.
        target_resources: List of resource names this step should operate on. Empty means all resources or context-level operation.
        inputs: Maps a task's parameter names to the names of artifacts in the workspace that should be used as input.
        outputs: A list of new artifact names that this step will produce and save to the workspace.
    """

    task: str = Field(
        description="A short instruction for the player, e.g., 'Detect spatial and temporal columns and calculate their extents'."
    )
    player: str = Field(
        description="The name of the player role responsible for executing this task, e.g., 'data_analyst'."
    )
    rationale: str = Field(description="The reasoning for why this step is necessary.")
    target_resources: List[str] = Field(
        default_factory=list,
        description="List of resource names this step should operate on. Empty means all resources or context-level operation.",
    )
    inputs: Dict[str, str] = Field(
        default_factory=dict,
        description="Maps a task's parameter names to the names of artifacts in the workspace that should be used as input.",
    )
    outputs: List[str] = Field(
        min_length=1,
        description="A list of new artifact names that this step will produce and save to the workspace.",
    )


class Plan(BaseModel):
    """
    The complete, multi-step plan for the agent to execute.
    Runtime dataflow and final-step checks live in orchestrator.utils.

    Attributes:
        steps: The list of sequential tasks the agent should follow.
    """

    steps: List[Task] = Field(
        min_length=1,
        description="The list of sequential tasks the agent should follow."
    )

    def to_dict_list(self) -> List[Dict[str, Any]]:
        """Convert plan steps to a list of dictionaries for state management."""
        return [step.model_dump() for step in self.steps]

    def pretty_print(self):
        print("Plan Steps:")
        for i, step in enumerate(self.steps):
            print(f"Step {i}: {step.task}")
            print(f"  Rationale: {step.rationale}")
            print(f"  Required Artifacts: {step.inputs}")
            print(f"  Produced Artifacts: {step.outputs}")


class StepResult(BaseModel):
    """
    The result of executing a single plan step.

    Attributes:
        step_index: The index of the step in the plan.
        task: The task that was executed.
        player_role: The player role that executed this step.
        individual_results: Results from each player that worked on this step.
        debate_rounds_completed: Number of debate rounds that were completed.
        consolidated_result: The synthesized result after debate (string or Pydantic model).
        artifacts: Artifacts produced by this step to add to workspace.
        success: Whether the step completed successfully.
        error: Error message if the step failed.
    """

    step_index: int = Field(description="The index of the step in the plan.")
    task: str = Field(description="The task that was executed.")
    player_role: str = Field(description="The player role that executed this step.")

    individual_results: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Results from each player that worked on this step.",
    )
    debate_rounds_completed: int = Field(
        default=0, description="Number of debate rounds that were completed."
    )
    consolidated_result: Any = Field(
        default="", description="The synthesized result after debate (string or Pydantic model)."
    )
    artifacts: Dict[str, Any] = Field(
        default_factory=dict,
        description="Artifacts produced by this step to add to workspace.",
    )
    success: bool = Field(
        default=True, description="Whether the step completed successfully."
    )
    error: Optional[str] = Field(
        default=None, description="Error message if the step failed."
    )


class ExecutionResult(BaseModel):
    """
    The complete result of executing a plan.

    Attributes:
        plan_steps_count: Total number of steps in the plan.
        steps_completed: Number of steps successfully completed.
        step_results: Results from each step.
        final_workspace: Final state of the workspace with all artifacts.
        final_metadata: The final extracted metadata.
        context_info: Information about the ExecutionContext used.
        resource_metadata: Per-resource metadata, keyed by resource name.
        relationships: Relationships between resources (from ExecutionContext).
        success: Whether the entire plan executed successfully.
        error: Error message if execution failed.
    """

    plan_steps_count: int = Field(description="Total number of steps in the plan.")
    steps_completed: int = Field(description="Number of steps successfully completed.")

    step_results: List[StepResult] = Field(
        default_factory=list, description="Results from each step."
    )
    final_workspace: Dict[str, Any] = Field(
        default_factory=dict,
        description="Final state of the workspace with all artifacts.",
    )
    final_metadata: Optional[Dict[str, Any]] = Field(
        default=None, description="The final extracted metadata."
    )

    context_info: Dict[str, Any] = Field(
        default_factory=dict, description="Information about the ExecutionContext used."
    )
    resource_metadata: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="Per-resource metadata, keyed by resource name.",
    )
    relationships: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Relationships between resources (from ExecutionContext).",
    )

    success: bool = Field(
        default=True, description="Whether the entire plan executed successfully."
    )
    error: Optional[str] = Field(
        default=None, description="Error message if execution failed."
    )
    trace_path: Optional[str] = Field(
        default=None, description="JSONL file with model, tool, and debate inputs and outputs."
    )
