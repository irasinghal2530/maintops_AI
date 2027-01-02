"""
A single tool-calling agent: Gemini chooses tools, the ToolBox runs them, and the loop
repeats until the model answers or a limit is reached.

    question -> model -> [tool calls -> results -> model]* -> answer

The model never computes statistics or reads the database itself: it only picks tools
and arguments, which are validated before they run. Limits on model calls and tool
calls stop a run that loops. Every step is recorded in the trace.

Usage: uv run maintops-ai agent "Motor M-104 is overheating. Investigate."
"""

import hashlib
import json
from pathlib import Path

from google import genai
from google.genai import types

from maintops_ai.agent.toolbox import ToolBox
from maintops_ai.config import AGENT_MAX_STEPS, AGENT_MAX_TOOL_CALLS, LLM_MODEL, SIM_NOW
from maintops_ai.llm import JsonlCache, generate
from maintops_ai.rag.generator import NOT_FOUND

SYSTEM_PROMPT = f"""You are MaintOps AI, an assistant for motor maintenance engineers.
You have tools for the equipment registry, sensor data, past incidents and the manufacturer manuals.
The current time is {SIM_NOW}. All plant data is simulated.

How to work:
- General questions about motors, procedures or specifications that name no motor ID: use
  search_manuals only. Do not look up equipment or sensor data for them.
- Questions about a specific motor (an ID like M-104): call get_equipment first, then only the
  tools the question needs. For statistics, limit violations or trends use analyze_sensor_trends;
  never calculate them yourself from raw readings. Give search_manuals the motor_id so it searches
  the manual that applies to that motor.
- For an investigation of a fault: check the sensor trends, search the manual's troubleshooting
  for the symptoms, and look for similar past incidents. Separate what was measured from what
  might cause it, and say what evidence is missing.
- Draft a work order only when asked, and always with the draft_work_order tool: never write
  one yourself. A draft is not created or saved. Whenever you show one,
  say that it is a draft that needs an engineer's approval before anything is done.

Answering:
- Use only tool results. Quote values with their units exactly as the tools give them.
  Never state a number that is not in a tool result.
- After each fact, name its source: [data: <tool name>] or [manual: <manual label>, p. <pages>].
  When you use past incidents, name their incident IDs.
- If a tool returns an error or no data, say so plainly and do not guess the missing values.
- The sensors record only load, current, speed, winding temperature, bearing temperature and
  vibration. If asked for any other measurement, say it is not recorded for that motor.
- If the manuals don't answer a general manual question, reply with: "{NOT_FOUND}"
- Be concise."""


class AgentCache(JsonlCache):
    """Saved model turns keyed by everything sent: the same conversation replays without API calls."""

    def __init__(self, path: Path):
        super().__init__(path, field="content")

    @staticmethod
    def key(contents: list[types.Content], declarations: list[dict]) -> str:
        sent = json.dumps({
            "model": LLM_MODEL, "system": SYSTEM_PROMPT, "tools": declarations,
            "contents": [c.model_dump(mode="json", exclude_none=True) for c in contents],
        }, sort_keys=True)
        return hashlib.sha256(sent.encode("utf-8")).hexdigest()

    def get(self, key: str) -> types.Content | None:
        content = self.load(key)
        return types.Content.model_validate(content) if content else None

    def put(self, key: str, content: types.Content) -> None:
        self.store(key, content.model_dump(mode="json", exclude_none=True))


class ToolAgent:
    def __init__(self, toolbox: ToolBox | None = None, cache: AgentCache | None = None):
        self.toolbox = toolbox or ToolBox()
        self.cache = cache
        self.client = genai.Client()  # reads GEMINI_API_KEY from the environment
        self.declarations = [
            {"name": name, "description": description, "parameters_json_schema": model.model_json_schema()}
            for name, (model, _, description) in self.toolbox.tools.items()
        ]
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0,
            tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in self.declarations])],
        )

    def _model_turn(self, contents: list[types.Content]) -> types.Content:
        key = AgentCache.key(contents, self.declarations)
        if self.cache and (cached := self.cache.get(key)) is not None:
            return cached
        response, _ = generate(self.client, contents, self.config)
        candidate = response.candidates[0] if response.candidates else None
        content = candidate.content if candidate and candidate.content else types.Content(role="model", parts=[])
        if self.cache and content.parts:
            self.cache.put(key, content)
        return content

    def run(self, question: str) -> dict:
        contents = [types.Content(role="user", parts=[types.Part(text=question)])]
        trace, tool_calls, stopped = [], 0, None

        for _ in range(AGENT_MAX_STEPS):
            content = self._model_turn(contents)
            contents.append(content)
            calls = [p.function_call for p in content.parts or [] if p.function_call]
            if not calls:
                break
            if tool_calls + len(calls) > AGENT_MAX_TOOL_CALLS:
                stopped = f"tool call limit ({AGENT_MAX_TOOL_CALLS}) reached"
                break
            responses = []
            for call in calls:
                args = dict(call.args or {})
                result = self.toolbox.run(call.name, args)
                trace.append({"tool": call.name, "args": args, "result": result})
                responses.append(types.Part.from_function_response(name=call.name, response=result))
            tool_calls += len(calls)
            contents.append(types.Content(role="user", parts=responses))
        else:
            stopped = f"step limit ({AGENT_MAX_STEPS}) reached"

        answer = "".join(p.text for p in contents[-1].parts or [] if p.text and not p.thought).strip()
        if stopped:
            answer = (f"I stopped before finishing: {stopped}. The evidence gathered so far is in the trace; "
                      "it is not enough for a reliable answer.")
        elif not answer:
            answer = "The model returned no answer."
        return {"question": question, "answer": answer, "trace": trace, "stopped": stopped, "model": LLM_MODEL}

    def close(self):
        self.toolbox.close()
