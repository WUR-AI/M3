"""
This file stores all prompt templates for the multi-agent system.
"""
from langchain_core.prompts import ChatPromptTemplate


_PLAN_CHECKLIST = """**Metadata standard for this plan.** Read it to sort its top-level keys. Never copy this text into a step; steps refer to it by the artifact name metadata_standard.
<metadata_standard>
{metadata_standard}
</metadata_standard>

First fill "field_check" with keys copied from the metadata standard just above, then pick the matching row and copy its players into field_check.players. Then write "steps" with one step per entry of field_check.players, in that order.
The last step must use this input shape, plus one key per earlier output:
{{"metadata_standard": "metadata_standard"}}
Return only the JSON object.
"""


_FIELD_ROUTING_RULES = """The player list above describes what each player can do once it runs. It does not decide which players a plan needs. The routing table below decides that, using only the keys of the metadata standard given in the user message.

Step 1. Sort every top-level key of that metadata standard into one group. Match the key name exactly. Sort only keys that appear in it. The player list mentions filesets, recordsets, and coverage fields; those mentions are not keys of the standard. The context overview never adds keys either: several files, related tables, or discovered relationships leave structured empty unless filesets or recordsets is a key of the standard.
- structured: filesets, recordsets
- descriptive: name, title, description, keywords, subject, summary, inLanguage, language, owner, version
- spatial_temporal: spatialCoverage, temporalCoverage, spatial, temporal, spatial_coverage, temporal_coverage, spatial_resolution, temporal_resolution
- other: any key not listed above

Step 2. Pick the first row that matches. The rows are checked from top to bottom.
| row | condition | players, in order |
| P | every key is name, description, or keywords | dataset_schema_preview, croissant_pangaea_metadata_generator |
| I | every key is spatialCoverage or temporalCoverage | spatial_temporal_specialist, croissant_inaturalist_metadata_generator |
| 1 | structured is not empty and spatial_temporal is not empty | dataset_schema_preview, relationship_analyst, spatial_temporal_specialist, croissant_metadata_generator |
| 2 | structured is not empty and spatial_temporal is empty | dataset_schema_preview, relationship_analyst, croissant_metadata_generator |
| 3 | structured is empty, descriptive is not empty, spatial_temporal is not empty | dataset_schema_preview, spatial_temporal_specialist, croissant_metadata_generator |
| 4 | structured is empty, descriptive is not empty, spatial_temporal is empty | dataset_schema_preview, croissant_metadata_generator |
| 5 | structured is empty, descriptive is empty, spatial_temporal is not empty | spatial_temporal_specialist, croissant_metadata_generator |

Step 3. Set field_check.use_metadata_generator.
- true when any key is outside this Croissant key list: name, description, keywords, inLanguage, spatialCoverage, temporalCoverage, spatial, temporal, filesets, recordsets. For example title, summary, owner, version, subject, spatial_coverage, methods, or format makes it true.
- true when the standard text contains the sentence "The final player must be metadata_generator."
- false in every other case, so a standard made only of Croissant keys is false.
When it is false, the last player is exactly the last player of the row: croissant_metadata_generator, croissant_pangaea_metadata_generator, or croissant_inaturalist_metadata_generator. metadata_generator is then forbidden.
When it is true, replace the last player of the row with metadata_generator.

Step 4. Write "steps": one step per player of the row, in the row's order. The number of steps equals the number of players in the row. Never split one player's work across two steps. Use this task and output for each player:
| player | task | outputs |
| dataset_schema_preview | Call get_columns_with_first_row once to read every column and the first row | ["schema_preview"] |
| relationship_analyst | Describe the files, tables, keys, and column links needed for filesets and recordsets | ["relationships"] |
| spatial_temporal_specialist | Call detect_temporal_columns and detect_spatial_columns, then the matching extent tools, in this one step | ["spatial_temporal_data"] |
| final player | Write the metadata for every key of the standard | ["metadata_output"] |
Earlier steps use {{}} as inputs. Every final player, including croissant_pangaea_metadata_generator and croissant_inaturalist_metadata_generator, gets these inputs: the entry "metadata_standard": "metadata_standard", with the literal string metadata_standard as the value, plus one entry for each earlier output, for example "schema_preview": "schema_preview".
relationship_analyst is required whenever filesets or recordsets is a key, including a single CSV file.

Worked examples:
- keys name, description, keywords: row P
- keys name, description, keywords, inLanguage: row 4
- keys spatialCoverage, temporalCoverage: row I
- keys spatialCoverage, temporalCoverage, spatial, temporal: row 5
- keys filesets, recordsets: row 2
- keys name, description, keywords, inLanguage, filesets, recordsets: row 2
- keys spatialCoverage, temporalCoverage, spatial, temporal, filesets, recordsets: row 1
- keys name, description, spatialCoverage, temporalCoverage: row 3
- keys title, creator, temporal_coverage: row 3, use_metadata_generator is true
- keys title, summary, owner, version: row 4, use_metadata_generator is true

**Output format:**
Return one JSON object with two keys.
"field_check" comes first:
{{"structured": [...], "descriptive": [...], "spatial_temporal": [...], "other": [...], "row": "P, I, 1, 2, 3, 4, or 5", "use_metadata_generator": true or false, "players": [the row's players after Step 3, in order]}}
"steps" comes second and follows this schema:
{format_instructions}
"""


def get_planning_prompt() -> ChatPromptTemplate:
    """Return the field-routed planning prompt for one resource or many.

    A field type adds its player. Players for types that are absent stay out
    of the plan. Each player gets one step that covers every resource.
    """
    system = (
        "You are an expert data analysis agent that plans metadata extraction "
        "for a context of one or more resources.\n\n"
        "Context overview:\n{dataset_info}\n\n"
        "Use one step per selected player and cover every resource in that step. "
        "Do not add a step per file or per field.\n\n"
        "**Available players:**\n{available_players}\n\n"
        + _FIELD_ROUTING_RULES
    )
    human = (
        "Plan metadata extraction for context '{dataset_name}'.\n"
        "Resources: {table_names}\n"
        "File type: {file_type}\n\n"
        + _PLAN_CHECKLIST
    )
    return ChatPromptTemplate.from_messages(
        [("system", system), ("human", human)]
    )


def get_task_execution_prompt() -> ChatPromptTemplate:
    '''Returns the prompt template for task execution by a player.

    System prompt:
        You are ``{player_name}.{role_prompt}``

        You are executing a specific task as part of a metadata extraction workflow.
        Your goal is to complete the task thoroughly and provide actionable results.

        **Available Tools:**
        ``{tool_descriptions}``

        **Metadata Standard to Follow:**
        ``{metadata_standard}``

    Human prompt:
        **Task:** ``{task}``

        **Context Information:**
        ``{dataset_info}``

        **Target Resources for This Step:** ``{target_resources}``

        **Context from Previous Steps:**
        ``{input_context}``

        **Tool Results:**
        ``{tool_results}``

        Execute this task and provide a comprehensive response.
    '''
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are {player_name}. {role_prompt}

You are executing a specific task as part of a metadata extraction workflow.
Your goal is to complete the task thoroughly and provide actionable results.

**Available Tools:**
{tool_descriptions}

**Metadata Standard to Follow:**
{metadata_standard}
""",
            ),
            (
                "human",
                """**Task:** {task}

**Context Information:**
{dataset_info}

**Target Resources for This Step:** {target_resources}

**Context from Previous Steps:**
{input_context}

**Tool Results:**
{tool_results}

Execute this task and provide a comprehensive response.
""",
            ),
        ]
    )
    
def get_initial_work_prompt() -> ChatPromptTemplate:
    '''Returns the prompt for generating initial work in a debate.

    System prompt:
        You are ``{player_name}.{role_prompt}``

        You are participating in a multi-agent analysis debate. Your goal is to provide
        your unique perspective and insights based on your expertise.

    Human prompt:
        **Task:** ``{task}``

        **Context Information:**
        ``{dataset_info}``

        **Target Resources:** ``{target_resources}``

        **Available Context:**
        ``{context}``

        Provide your initial analysis.
    '''
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are {player_name}. {role_prompt}

You are participating in a multi-agent analysis debate. Your goal is to provide
your unique perspective and insights based on your expertise.
""",
            ),
            (
                "human",
                """**Task:** {task}

**Context Information:**
{dataset_info}

**Target Resources:** {target_resources}

**Available Context:**
{context}

Provide your initial analysis.
""",
            ),
        ]
    )


def get_critique_prompt() -> ChatPromptTemplate:
    '''Returns the prompt for critiquing other players' work.

    System prompt:
        You are ``{player_name}.{role_prompt}``

    Human prompt:
        **Task being analyzed:** ``{task}``

        **Work from other players to critique:**

        ``{other_work}``

        Provide your detailed critique.
    '''
    return ChatPromptTemplate.from_messages(
        [
            ("system", "You are {player_name}. {role_prompt}"),
            (
                "human",
                """**Task being analyzed:** {task}

**Work from other players to critique:**

{other_work}

Provide your detailed critique.
""",
            ),
        ]
    )


def get_revision_prompt() -> ChatPromptTemplate:
    '''Returns the prompt for revising work based on critiques.

    System prompt:
        You are ``{player_name}.{role_prompt}``

    Human prompt:
        **Task:** ``{task}``

        **Your Original Analysis:**
        ``{original_work}``

        **Critiques Received:**
        ``{critiques}``

        Provide your revised analysis.
    '''
    return ChatPromptTemplate.from_messages(
        [
            ("system", "You are {player_name}. {role_prompt}"),
            (
                "human",
                """**Task:** {task}

**Your Original Analysis:**
{original_work}

**Critiques Received:**
{critiques}

Provide your revised analysis.
""",
            ),
        ]
    )


def get_synthesis_prompt() -> ChatPromptTemplate:
    '''Returns the prompt for synthesizing multiple analyses into one.

    System prompt:
        You are a synthesis expert responsible for combining multiple analyses into a single, structured metadata record.

        - Be CONCISE: Output only the essential metadata fields and values
        - Be STRUCTURED: Use a clean key-value format or JSON structure
        - NO lengthy explanations or narratives
        - NO redundant information
        - Focus on FACTS, not process descriptions

    Human prompt:
        **Task that was analyzed:** ``{task}``

        **Analyses from all participants:**

        ``{all_results}``

        Produce the final metadata output as a **structured record**.
    '''
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a synthesis expert responsible for combining multiple analyses into a single, structured metadata record.
- Be CONCISE: Output only the essential metadata fields and values
- Be STRUCTURED: Use a clean key-value format or JSON structure
- NO lengthy explanations or narratives
- NO redundant information
- Focus on FACTS, not process descriptions
""",
            ),
            (
                "human",
                """**Task that was analyzed:** {task}

**Analyses from all participants:**

{all_results}

Produce the final metadata output as a **structured record**.
""",
            ),
        ]
    )
