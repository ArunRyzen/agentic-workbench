# Code Walkthrough — a beginner's tour of agentic-workbench

This document walks through every file in plain English. No jargon without an explanation,
no assumed agent experience. If you read the files in the order below, each one will only
use ideas the previous ones introduced.

**The one-paragraph summary of the whole project:** an *agent* is a loop. Each time around
the loop, a "brain" (the **policy**) looks at the task and everything that has happened so
far and decides: *call a tool* or *give the final answer*. Tools are ordinary Python
functions. The loop runs the tools, shows the brain the results, and goes around again —
until the brain answers or a safety limit (the **step budget**) stops it. Everything else
in the repo is packaging around that loop.

---

## Where to find X (cheat sheet)

| I want to find... | File | Look for |
|---|---|---|
| The from-scratch ReAct loop (THINK / ACT / OBSERVE) | `src/agentic_workbench/react.py` | `run_react()` — the three moments are labelled with comments |
| The **step budget** (max steps) and its default | `src/agentic_workbench/config.py` | `max_steps: int = Field(default=8)` — or set `MAX_STEPS` in `.env` |
| Where the step budget is *enforced* | `react.py` (`for step_no in range(1, max_steps + 1)`) and `graph.py` (`_reason`, first `if`) | |
| How the `calculator` tool is **registered** | `src/agentic_workbench/tools.py` | `default_registry()` — the `Tool(name="calculator", ...)` entry |
| The recipe for adding your own tool | This document — ["Add your own tool"](#add-your-own-tool-a-recipe) | |
| The LangGraph **state** | `src/agentic_workbench/graph.py` | `class AgentState(TypedDict)` |
| The LangGraph **conditional edge** | `src/agentic_workbench/graph.py` | `graph.add_conditional_edges("reason", self._route, ...)` in `_build()` |
| The LangGraph **checkpointer** (memory) | `src/agentic_workbench/graph.py` | `.compile(checkpointer=MemorySaver())` in `__init__` |
| Where the **MCP server declares its tools** | `src/agentic_workbench/mcp_server.py` | The `server.tool()(...)` lines |
| The policy "brains" (Scripted / Heuristic / Gemini / Anthropic) | `src/agentic_workbench/policy.py` | One class per brain |
| Which brain gets picked at runtime | `src/agentic_workbench/factory.py` | `build_policy()` |
| The data shapes (ToolCall, Decision, ...) | `src/agentic_workbench/models.py` | |
| The `LLM_DEBUG` learning trace (watch the loop think) | `src/agentic_workbench/debuglog.py` (the printer) + the `_log_request`/`_log_response` calls in `policy.py` and the `TOOL RESULT` blocks in `react.py` / `graph.py` | Set `LLM_DEBUG=1` |
| The CLI commands (`agent run`, ...) | `src/agentic_workbench/cli.py` | |
| The HTTP API (`POST /run`) | `src/agentic_workbench/api.py` | |
| Error types | `src/agentic_workbench/errors.py` | |
| The offline tests | `tests/` | `ScriptedPolicy` + mocked Gemini client |

---

## Suggested reading order

1. `models.py` — the four little data shapes everything speaks in
2. `tools.py` — what a tool is and how tools are registered
3. `policy.py` — the brains (start with `ScriptedPolicy`, end with `GeminiPolicy`)
4. `react.py` — **the heart of the repo**: the whole agent in ~20 lines
5. `graph.py` — the same loop rebuilt as a LangGraph state machine, with memory
6. `config.py` + `factory.py` — settings and "which brain do we use?"
7. `cli.py` + `api.py` — the two front doors (terminal and HTTP)
8. `mcp_server.py` + `mcp_client.py` — sharing the same tools with the outside world
9. `tests/` — how all of it is tested with zero API keys

---

## 1. `models.py` — the vocabulary

Four tiny [Pydantic](https://docs.pydantic.dev/) classes. Everything else in the repo
communicates using these shapes:

- **`ToolCall`** — "the brain wants to run tool *name* with *args*". The `id` exists so
  that when several tools run at once, each result can be matched back to its request.
- **`ToolResult`** — what running one tool produced. Note `is_error`: a failed tool is
  *data* ("here's the error text"), never a crash. The brain gets to see the error and try
  something else.
- **`Step`** — one round of the loop: the calls made plus their results.
- **`Decision`** — the brain's answer to "what next?". Exactly one of two things:
  `finish` is set (we're done, that's the answer) **or** `tool_calls` is non-empty (run
  these and come back). The `is_final` property is how the loop checks which one it got.
- **`AgentResult`** — what a whole run returns: the answer, how many steps it took, and the
  full transcript (great for debugging: you can see every tool call the agent made).

## 2. `tools.py` — the agent's hands

A **tool** is just a Python function plus a description the model can read:

```python
@dataclass(frozen=True, slots=True)
class Tool:
    name: str            # what the model calls it, e.g. "calculator"
    description: str     # the ONLY hint the model gets about when to use it
    parameters: dict     # JSON schema: what arguments it takes
    func: Callable[..., str]   # the actual Python that runs
```

Line by line: `name` is the label the model uses to ask for the tool. `description` is
read by the LLM when deciding — write it like you're explaining the tool to a new
teammate. `parameters` is a [JSON schema](https://json-schema.org/) describing the
arguments (the model produces JSON that must fit this shape). `func` is the real code.

The **`ToolRegistry`** is a phone book: a dict from name → `Tool`. Its most important
method is `execute()`:

```python
def execute(self, call: ToolCall) -> ToolResult:
    tool = self._tools.get(call.name)
    if tool is None:                       # model asked for a tool we don't have
        return ToolResult(..., is_error=True)
    try:
        output = tool.func(**call.args)    # run the real Python function
        return ToolResult(id=call.id, name=call.name, output=str(output))
    except Exception as exc:               # tool blew up? tell the model, don't crash
        return ToolResult(..., output=f"Error: {exc}", is_error=True)
```

The design rule here: **the loop never crashes because of a tool**. Unknown tool, bad
arguments, bug in the function — all become an `is_error` result the model can read and
recover from.

### Where the calculator is registered

Scroll to the bottom of `tools.py` — `default_registry()` is where every built-in tool is
handed to the agent:

```python
def default_registry() -> ToolRegistry:
    return ToolRegistry(
        [
            Tool(
                name="calculator",
                description="Evaluate a basic arithmetic expression like '2 * (3 + 4)'.",
                parameters={
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
                func=calculator,
            ),
            # ... knowledge_search and word_count follow the same pattern
        ]
    )
```

Reading the `calculator` entry: the model sees a tool called `calculator` with the given
description; it must supply one string argument named `expression`; when called, the
Python function `calculator()` (defined higher in the file) runs. That function parses the
expression into an AST (a syntax tree) and evaluates only `+ - * / ** %` — it never uses
Python's `eval()`, because you must never `eval()` text an LLM produced.

Also note the two "render" methods: `to_anthropic_tools()` and `to_gemini_tools()`. They
output the *same* tools in each provider's expected JSON layout — proof that a tool is
provider-neutral and only the packaging differs.

### Add your own tool (a recipe)

Say you want a `today()` tool so the agent can answer "what day is it?". Three small
steps, all in `src/agentic_workbench/tools.py`:

**Step 1 — write a plain function** (near `calculator` and `word_count`):

```python
def today() -> str:
    """Return today's date in ISO format, e.g. '2026-07-01'."""
    from datetime import date
    return date.today().isoformat()
```

**Step 2 — register it**: in `default_registry()`, add one more entry to the list (copy
the `calculator` entry and change the fields). A tool that takes no arguments uses an
empty schema:

```python
Tool(
    name="today",
    description="Get today's date. Use when the user asks about the current date.",
    parameters={"type": "object", "properties": {}},   # no arguments
    func=today,
),
```

**Step 3 — try it**: `uv run agent tools` should now list `today`, and with a live policy,
`uv run agent run "what is the date today?"` will call it. (The offline `HeuristicPolicy`
only knows its three hard-coded routes, so use a Gemini key — or add a rule to
`HeuristicPolicy.decide` — to see it chosen automatically.)

Optional Step 4 — expose it over MCP too: add `server.tool()(today)` in `mcp_server.py`.

That's the whole process. Nothing else needs to change — the policies discover tools from
the registry, so the new tool is automatically offered to the LLM.

## 3. `policy.py` — the brains

A **policy** answers one question, over and over: *given the task and everything that has
happened (`history`), what should the agent do next?* The interface is a single method:

```python
class Policy(Protocol):
    def decide(self, task: str, history: list[Step]) -> Decision: ...
```

Anything with that method can drive the agent. That is the repo's most important design
decision ("the policy seam"): the loop doesn't know or care whether the brain is a script,
a regex, or a live LLM. It's also where the `LLM_DEBUG` trace hooks in: every `decide()`
call logs what the brain saw and what it chose (see the [`LLM_DEBUG` section](#watch-it-happen-llm_debug1)
under `react.py`). Four brains are provided:

- **`ScriptedPolicy`** — you hand it a pre-written list of decisions and it plays them
  back one per step. Sounds useless — it's the star of the test suite, because it makes
  agent runs 100% deterministic (no keys, no network, no flakiness).
- **`HeuristicPolicy`** — a few `if`/regex rules: maths-looking task → calculator,
  "count"+"word" → word_count, everything else → knowledge_search. This is why the repo
  works with **zero** API keys.
- **`GeminiPolicy`** — the real thing via Google Gemini (a free key from
  [AI Studio](https://aistudio.google.com/apikey) is enough). Explained below.
- **`AnthropicPolicy`** — the same idea via Claude's tool-use API.

### `GeminiPolicy`, line by line

The LLM APIs are **stateless** — the model remembers nothing between calls. So every step,
`_contents()` rebuilds the entire conversation:

```python
contents = [types.Content(role="user", parts=[types.Part(text=task)])]   # the task
for step in history:
    # what the model asked for (its function calls)...
    contents.append(types.Content(role="model", parts=[...function_call parts...]))
    # ...and what our tools returned (function responses)
    contents.append(types.Content(role="user", parts=[...function_response parts...]))
```

Then `decide()` makes one API call:

```python
config = types.GenerateContentConfig(
    system_instruction=_SYSTEM,                    # "you are a capable assistant with tools..."
    tools=[types.Tool(function_declarations=self._registry.to_gemini_tools())],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)
response = genai.Client(api_key=...).models.generate_content(
    model=self._model, contents=self._contents(task, history), config=config
)
```

Two lines deserve a pause:

- `tools=[...]` — this **declares** our registry's tools to Gemini, so the model knows
  what it may call and with what arguments.
- `automatic_function_calling=...disable=True` — Google's SDK can execute functions *for
  you* behind the scenes. We turn that off on purpose: **our** loop must stay in charge,
  because the loop is where the step budget, error handling, and transcript live.

Finally the reply is translated back into the repo's vocabulary: parts containing a
`function_call` become `ToolCall`s (→ `Decision(tool_calls=...)`); a plain text reply
becomes `Decision(finish=text)`. Errors from the API are wrapped in our `PolicyError`.

## 4. `react.py` — the heart: THINK, ACT, OBSERVE

This is the from-scratch agent, no framework. Read it slowly — it's the entire idea:

```python
history: list[Step] = []
for step_no in range(1, max_steps + 1):       # ← the STEP BUDGET lives here
    decision = policy.decide(task, history)    # ← 1. THINK
    if decision.is_final:
        return AgentResult(...)                #    (brain chose to answer → done)
    results = [registry.execute(call) for call in decision.tool_calls]   # ← 2. ACT
    history.append(Step(tool_calls=decision.tool_calls, results=results))  # ← 3. OBSERVE
raise MaxStepsError(f"Agent did not finish within {max_steps} steps.")
```

The three ReAct moments, in words:

1. **THINK** — `policy.decide(task, history)`: the brain reads the task plus every
   observation so far and returns a `Decision`.
2. **ACT** — `registry.execute(call)` for each requested call: the tools actually run.
3. **OBSERVE** — `history.append(...)`: the results are written down. On the next lap,
   THINK sees them — that feedback is what makes it an agent rather than a one-shot prompt.

### Watch it happen: `LLM_DEBUG=1`

You don't have to imagine the three moments — you can watch them. Set the `LLM_DEBUG`
environment variable to `1` and rerun any task: every THINK is printed as an
`=== AI REQUEST ===` block (the exact history the brain saw, plus the tools it was offered)
followed by an `=== AI RESPONSE ===` block (what it decided), and every ACT/OBSERVE prints an
`=== TOOL RESULT ===` block as the observation is fed back. The printing lives in the tiny
`debuglog.py`; the policies log the THINK side, and `react.py` / `graph.py` log the tool
results. It goes to **stderr** (so it never mixes with the agent's answer), works offline with
the heuristic policy — no API key needed — and never prints your keys. PowerShell:
`$env:LLM_DEBUG="1"; uv run agent run "what is 12 * (3 + 4)?"` (undo with
`Remove-Item Env:LLM_DEBUG`). You can also set `LLM_DEBUG=1` in the project's `.env` file,
but the real environment variable — when set at all, even to `0` — always takes precedence
over `.env`.

### The step budget

`for step_no in range(1, max_steps + 1)` means the loop physically cannot run more than
`max_steps` times. Without this, a confused brain that keeps calling tools would loop
forever — with a paid API, that's an unbounded bill. Where the number comes from:

- **Default:** `max_steps: int = Field(default=8)` in `src/agentic_workbench/config.py`.
- **Override:** set `MAX_STEPS=...` in your `.env` (see `.env.example`).
- **Enforced in:** the `range(...)` above, and independently in `graph.py`'s `_reason`
  node (first `if` statement), so both engines are protected.

Try it: set `MAX_STEPS=1` in `.env` and run a task that needs a tool. The from-scratch
engine (`--engine react`) raises `MaxStepsError`; the graph engine answers
`"(stopped: reached max steps)"`. Same guard, two styles of failing safely.

## 5. `graph.py` — the same loop as a LangGraph state machine

Why build the same agent twice? Because once an agent is more than a demo you want
explicit state, durable checkpoints, and pause/resume — which is what LangGraph provides.
Everything maps 1:1 onto `react.py`:

| react.py | graph.py |
|---|---|
| `policy.decide(...)` line | the **`reason`** node (`_reason`) |
| `registry.execute(...)` + `history.append(...)` | the **`act`** node (`_act`) |
| `if decision.is_final: return` | the **conditional edge** routing to `END` |
| the `history` local variable | the **state** (`AgentState`) |
| — (nothing!) | the **checkpointer** = memory across runs |

The three LangGraph concepts and exactly where they live:

- **State** — `class AgentState(TypedDict)` at the top of the file. One shared
  "whiteboard" all nodes read and write. Fields marked `Annotated[..., add]` *accumulate*
  (LangGraph appends/adds instead of overwriting — called a "reducer"); plain fields are
  simply replaced.
- **Conditional edge** — in `_build()`:
  `graph.add_conditional_edges("reason", self._route, {"act": "act", "end": END})`.
  After every `reason` step, the tiny `_route` function inspects the state: tools pending
  → go to `act`; none → `END`. This one line is the loop's exit door.
- **Checkpointer** — in `__init__`:
  `self._app = self._build().compile(checkpointer=MemorySaver())`. After every node,
  LangGraph snapshots the state under a `thread_id`. Run
  `agent run "..." --thread chat-1` twice and the second run can see the first run's
  history — that's memory across turns, and it's also the hook for human-in-the-loop
  (pause, inspect the checkpoint, resume).

The graph shape, drawn: `reason → (tools pending? → act → reason again) | (done? → END)`.

## 6. `config.py` and `factory.py` — settings and wiring

`config.py` is a Pydantic `Settings` class: each field is read from an environment
variable of the same name in upper case (or from `.env`). This is where `max_steps`
defaults to **8**, and where `GEMINI_API_KEY` / `GEMINI_MODEL` land.

`factory.py` is the *only* place that decides which brain runs, in `build_policy()`:

```python
if settings.policy in ("auto", "gemini") and settings.gemini_api_key:
    return GeminiPolicy(...)      # 1st choice: Gemini (free key)
if settings.policy in ("auto", "anthropic") and settings.anthropic_api_key:
    return AnthropicPolicy(...)   # 2nd choice: Claude
return HeuristicPolicy()          # no keys: offline rules
```

With the default `POLICY=auto`: Gemini if you have that key, else Anthropic, else offline.

## 7. `cli.py` and `api.py` — the two front doors

`cli.py` (Typer) gives you `agent tools`, `agent run "<task>"` (with `--engine react` to
use the from-scratch loop and `--thread <id>` to pick a memory thread), `agent mcp-serve`,
and `agent mcp-demo`. `api.py` (FastAPI) exposes the same agent over HTTP: `POST /run`,
`GET /tools`, `GET /health`. Both are thin — they parse input, call the factory, and print
or return an `AgentResult`. All the intelligence lives in the files above.

## 8. `mcp_server.py` and `mcp_client.py` — tools for the outside world

MCP (Model Context Protocol) is an open standard for exposing tools to *any* AI app —
Claude Desktop, an IDE, another agent. **Where the server declares its tools** — the top
of `mcp_server.py`:

```python
server = FastMCP("agentic-workbench")
server.tool()(calculator)        # ← each line publishes one tool
server.tool()(knowledge_search)
server.tool()(word_count)
```

Each `server.tool()(func)` line publishes one plain Python function. FastMCP builds the
tool's JSON schema automatically from the function's type hints, and the docstring becomes
the description — which is why those docstrings are written carefully. Note these are the
*same* functions the in-process agent uses: one source of truth for tools.

`mcp_client.py` is the other side of the handshake: it *spawns* the server as a
subprocess, talks to it over stdin/stdout ("stdio" transport — no network, no ports),
calls `initialize()` (the protocol handshake), `list_tools()` (discovery — the client
doesn't hard-code what's available), and then `call_tool("calculator", ...)`. Run it with
`uv run agent mcp-demo`.

## 9. `tests/` — proving it works without spending a cent

The whole suite runs offline. The two tricks:

1. **`ScriptedPolicy`** — tests hand the agent a fixed list of decisions, so loop
   behaviour (tool execution, memory, the step budget raising `MaxStepsError`) is
   perfectly reproducible. See `tests/test_react.py` and `tests/test_graph.py`.
2. **Mocked clients** — `tests/test_policy.py` replaces `genai.Client` with a fake that
   returns hand-built responses, then asserts `GeminiPolicy` declared the tools, disabled
   automatic function calling, replayed history as function responses, and mapped
   function calls / text / errors correctly — all without any network.

Run everything with:

```bash
uv run ruff check . && uv run mypy . && uv run pytest
```

---

## Ideas to try next (good first exercises)

1. **Set the step budget to 1** (`MAX_STEPS=1` in `.env`) and watch both engines stop
   safely on a task that needs a tool.
2. **Add a `today()` tool** using the [recipe above](#add-your-own-tool-a-recipe).
3. Add a rule for your new tool to `HeuristicPolicy.decide` so it works offline too.
4. Expose your tool over MCP (`server.tool()(today)`) and see it appear in
   `agent mcp-demo`'s tool list.
5. Run `agent run "remember 41 + 1" --thread t1` then another task with the same
   `--thread` and inspect how the checkpointer carries the history over.
