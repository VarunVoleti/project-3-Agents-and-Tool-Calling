# Project 3: Ask-the-Web Agent

A simplified, *Perplexity-style* agent that answers questions by searching the web in real time — built up in stages from manual tool-calling parsing all the way to a LangChain ReAct agent, MCP (Model Context Protocol) tool servers, and a Chainlit chat UI.

## Overview

LLMs are strong at reasoning over what they already know, but they can't access live data — current events, prices, weather, search results — on their own. **Tool calling** bridges that gap: the model is taught (via prompt or native fine-tuning) to request an external function, a runtime executes that function, and the result is fed back into the conversation so the model can finish answering.

This project builds that capability from first principles, then layers on standard tooling, in six stages:

0. Environment setup (Conda/uv + Ollama)
1. Manual tool calling — teach a model to emit a structured `TOOL_CALL` and parse it with regex
2. Standardized tool calling — auto-generate JSON schemas from function signatures
3. LangChain for tool calling — ReAct agents with native function-calling models
4. Web Search Agent — a DuckDuckGo-powered ReAct agent (the core deliverable)
5. *(Optional)* MCP — connect to external tool servers instead of writing your own functions
6. *(Optional)* A minimal UI — Chainlit chat interface for the agent

## Tech Stack

`Python` · `Ollama` (local LLM serving) · `LangChain` / `LangGraph` · `OpenAI Python SDK` (as an Ollama-compatible client) · `DDGS` (DuckDuckGo search) · `MCP` (Model Context Protocol) · `Chainlit` (chat UI)

Models used: `gemma3:1b`, `llama3.2:1b`, `llama3.2:3b`

---

## 0. Environment Setup

**Conda**
```bash
conda env create -f environment.yaml && conda activate web_agent
```

**uv (faster)**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv .venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
```

Register as a Jupyter kernel (optional):
```bash
python -m ipykernel install --user --name=web_agent --display-name "web_agent"
```

**Ollama** is used to serve open-weight LLMs locally. Start the server and pull the models used in this project:
```bash
ollama serve
ollama pull gemma3:1b
ollama pull llama3.2:3b
```
Verify it's running before starting:
```python
import httpx
response = httpx.get("http://localhost:11434/api/tags", timeout=5)
models = [m["name"] for m in response.json().get("models", [])]
print(f"Ollama is running. Installed models: {models}")
```

---

## 1. Manual Tool Calling

The most basic form of tool calling — no frameworks, just a prompt convention and a regex parser. Works with **any** model, even ones without native function-calling support.

1. **Implement a tool** — a plain Python function, e.g. `get_current_weather(city, unit="Celcius")` returning a human-readable sentence.
2. **Teach the model via prompt** — a `SYSTEM_PROMPT` instructs the model to respond *only* with a structured call when it needs fresh data:
   ```
   TOOL_CALL: {"name": "get_current_weather", "args": {"city": "San Diego"}}
   ```
   A `TOOLS_SPEC` string describes the available tool(s) and their arguments in plain text.
3. **Call the LLM** through Ollama's OpenAI-compatible endpoint:
   ```python
   client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
   response = client.chat.completions.create(model="gemma3:1b", messages=messages)
   ```
4. **Parse and execute** — extract the JSON with a regex (`TOOL_CALL:\s*({.*})`), look up the function by name in `globals()`, and call it with the parsed arguments:
   ```python
   match = re.search(r'TOOL_CALL:\s*({.*})', output, flags=re.DOTALL)
   call_json = json.loads(match.group(1))
   result = globals()[call_json["name"]](**call_json.get("args", {}))
   ```

This manual loop *is* effectively a minimal agent runtime — the pattern every higher-level framework below automates.

**Limitation:** doesn't scale. Every new tool means another `if/else` branch and more manual prompt engineering.

---

## 2. Standardizing Tool Calling with JSON Schemas

Instead of hand-writing a tool description in the prompt, generate it automatically from the function's signature using `inspect.signature()`:

```python
def to_schema(fn):
    sig = inspect.signature(fn)
    props = {
        name: {"type": "string" if param.annotation == str else "unknown",
               "description": f"The {name} parameter."}
        for name, param in sig.parameters.items()
    }
    return {
        "type": "function",
        "function": {
            "name": fn.__name__,
            "description": fn.__doc__.strip() if fn.__doc__ else "",
            "parameters": {
                "type": "object",
                "properties": props,
                "required": [n for n, p in sig.parameters.items() if p.default is inspect.Parameter.empty]
            }
        }
    }
```

This produces an OpenAI/Ollama-compatible tool schema straight from a well-documented function (docstring + type hints), which is then passed to the model as an extra system message (`name="tool_spec"`) alongside the user question. The model now has a structured "menu" of tools instead of a hand-written description — this is what lets the system scale to many tools without editing prompts by hand.

---

## 3. LangChain for Tool Calling

Manual parsing works, but breaks down with multiple tools, multi-step reasoning, or complex control flow. **LangChain**'s agent abstraction handles the tool-call loop for you: the model alternates between reasoning and tool use (a **ReAct** — Reasoning + Acting — pattern) automatically.

```python
from langchain_core.tools import tool

@tool
def get_current_weather(city: str, unit: str = "celsius") -> str:
    """Returns the current weather for a given city."""
    return f"Weather in {city} is 23{unit[0].upper()}."
```

### A key gotcha: native tool calling requires the right model

Wiring `get_current_weather` into `create_agent(llm, tools)` with `gemma3:1b` **fails** — LangChain relies on **native tool calling**, where the model itself is fine-tuned to emit structured tool-call objects in a consistent format. `gemma3:1b` can only produce plain text, so the agent breaks.

This is the key distinction from Section 1: the manual/regex approach works with *any* model because it just asks the model to follow a text convention. LangChain's native approach requires a model actually trained for function calling.

| Model | Size | Native Tool Support | Notes |
|---|---|---|---|
| `gemma3:1b` | 1B | No | Manual/regex approach only |
| `llama3.2:1b` | 1B | No | Manual/regex approach only |
| `llama3.2:3b` | 3B | Yes | Good balance of speed and capability |
| `gemma3` | 4B | Yes | Supports native tools |
| `mistral` | 7B | Yes | Strong tool support |

**Rule of thumb:** models under ~3B parameters typically lack native tool-calling support.

Switching to `llama3.2:3b` fixes it. A ReAct-style system prompt further constrains the agent's behavior — when to use tools, never fabricating tool outputs, and giving a clear final answer without exposing internal reasoning:

```python
llm = ChatOllama(model="llama3.2:3b", temperature=0)
agent = create_agent(llm, tools, system_prompt=react_system_prompt)
out = agent.invoke({"messages": [{"role": "user", "content": "Do I need an umbrella in Seattle today?"}]})
```

---

## 4. Web Search Agent (Core Deliverable)

Swaps the toy weather tool for a real capability: searching the live web via **DuckDuckGo** (`ddgs`).

```python
from ddgs import DDGS
from langchain_core.tools import tool

@tool
def web_search_tool(query: str) -> str:
    """Searches the internet via DuckDuckGo and returns a formatted string of results."""
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=3)
        return "\n\n".join([
            f"Title: {r['title']}\nLink: {r['href']}\nSnippet: {r['body']}"
            for r in results
        ])
```

The agent loop was also implemented as an explicit custom class (`CustomScratchAgent`) mirroring what LangGraph does internally, to make the underlying node-by-node execution visible:
- **Agent node** — the LLM (bound to tools via `llm.bind_tools(tools)`) reasons over the input and either answers directly or emits tool call(s).
- **Tools node** — each requested tool is executed, and results are wrapped back into messages.
- **Agent node (final pass)** — the LLM is called again with the tool results appended, producing the final answer.

A `run_agent_with_reasoning()` helper streams through each step, printing which node is active, any tool calls and their arguments, and truncating long content for readability — giving full visibility into the agent's reasoning trace before it returns a final answer, e.g.:
```python
run_agent_with_reasoning(web_search_agent, "What are the core trends in learning AI in 2026?")
```

---

## 5. (Optional) MCP — Model Context Protocol

Up to this point, every tool was a Python function written and registered by hand. **MCP** removes that step: tools live on an external *server*, and any MCP-compatible client can connect and use them immediately — described in the project as "USB for AI tools."

Two MCP servers were connected via the Python MCP SDK's `stdio_client`:
- **`mcp-server-fetch`** (via `uvx`) — retrieves the contents of any URL.
- **`@modelcontextprotocol/server-filesystem`** (via `npx`) — filesystem access scoped to `/tmp`.

```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

fetch_params = StdioServerParameters(command="uvx", args=["mcp-server-fetch"])

async with stdio_client(fetch_params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        result = await session.list_tools()   # discover what the server offers
```

**LangChain integration:** `langchain_mcp_adapters.tools.load_mcp_tools(session)` converts MCP tools into LangChain-compatible tools automatically, so they can be dropped straight into a `create_agent(llm, tools)` call exactly like the hand-written `web_search_tool`:

```python
tools = await load_mcp_tools(session)
llm = ChatOllama(model="llama3.2:3b", temperature=0)
agent = create_agent(llm, tools)
out = await agent.ainvoke({"messages": [("user", "Fetch https://python.org and summarize the page")]})
```

Note the use of `ainvoke` (not `invoke`) — MCP tool calls are async. MCP tools can also be called directly without any LangChain agent wrapper, via `session.call_tool("fetch", arguments={"url": ...})`, for simpler point-to-point use cases.

---

## 6. (Optional) Minimal UI with Chainlit

[Chainlit](https://chainlit.io/) provides a ready-made chat UI for LLM/agent apps — streaming, message history, and step-by-step visualization of tool calls — with no frontend code required.

**`chainlit_app.py`** wraps the Section 4 web search agent (rebuilt here with `langgraph.prebuilt.create_react_agent` for simplicity) in a Chainlit app:

- **`@cl.on_chat_start`** — sends a welcome message with an example query when a session begins.
- **`@cl.on_message`** — streams the agent's execution:
  - Each **tool call** the agent makes is shown as a live step (`🔍 {tool_name}`) with the query it searched for.
  - Each **tool result** is shown as a step (`📄 Search Results`), truncated to 1000 characters for readability.
  - The agent's final `AIMessage` content is sent back to the user as the answer.

Run it with:
```bash
chainlit run chainlit_app.py
```
This opens a web UI at `http://localhost:8000` where you can chat with the agent and watch its search steps happen in real time.

---

## Key Concepts Recap

- **Tool calling** lets an LLM request actions/data it can't produce on its own (live search, APIs, calculations), closing the loop between reasoning and the real world.
- **Manual (text-based) tool calling** works with any model but doesn't scale — it relies on prompt conventions and regex parsing.
- **Native tool calling** (as used by LangChain agents) requires models specifically trained for structured function-calling output; smaller models (≲3B) typically lack this.
- **JSON schemas** generated from function signatures let a system describe many tools to a model without manual prompt edits — the mechanism nearly every agent framework uses under the hood.
- **ReAct agents** interleave reasoning and tool execution automatically, removing the need for a hand-rolled parsing loop.
- **MCP** decouples tool implementation from tool consumption: any MCP client can use any MCP server's tools without writing custom integration code — an emerging standard for LLM-tool connectivity.
- **Chainlit** turns an agent into a usable chat product quickly, with built-in visibility into intermediate tool-call steps.

## Learning Objectives Covered

- [x] Understand why tool calling is useful and how LLMs can invoke external tools
- [x] Implement a minimal loop that parses LLM output and executes a Python function
- [x] Use function schemas (docstrings + type hints) to scale to many tools
- [x] Use LangChain to get function-calling capability
- [x] Combine an LLM with a web-search tool to build a working ask-the-web agent
- [x] Connect to external tools using MCP (Model Context Protocol)
- [x] Build a UI with Chainlit to interact with the agent

## Next Steps
- Add more tools (news, finance, or other data APIs)
- Experiment with multiple tools, different models, and measure accuracy vs. hallucination
- Explore the [MCP server registry](https://github.com/modelcontextprotocol/servers) for more ready-made tool servers
