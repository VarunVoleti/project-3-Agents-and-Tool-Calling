# ---------------------------------------------------------
# Chainlit Web Search Agent

import chainlit as cl
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
from langchain_core.messages import AIMessage, ToolMessage
from ddgs import DDGS


# ---------------------------------------------------------
# Define the web search tool
# ---------------------------------------------------------
@tool
def web_search(query: str) -> str:
    """Search the web for a query and return results."""
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=5):
            results.append(f"- {r['title']}: {r['href']}")
    return "\n".join(results) if results else "No results found."


# ---------------------------------------------------------
# Create the agent (once at startup)
# ---------------------------------------------------------
MODEL = "llama3.2:3b"
llm = ChatOllama(model=MODEL, temperature=0)
agent = create_react_agent(llm, [web_search])


# ---------------------------------------------------------
# Chainlit message handler
# ---------------------------------------------------------
@cl.on_message
async def handle_message(message: cl.Message):
    """Handle user messages and stream agent responses."""

    final_answer = ""

    # Stream through agent steps
    for step in agent.stream({"messages": [("user", message.content)]}):
        for node_name, node_output in step.items():
            if "messages" not in node_output:
                continue

            for msg in node_output["messages"]:
                # AIMessage: either a tool call or the final answer
                if isinstance(msg, AIMessage):
                    if msg.tool_calls:
                        # Agent decided to call a tool
                        for tc in msg.tool_calls:
                            async with cl.Step(name=f"🔍 {tc['name']}") as step:
                                step.output = f"Query: {tc['args'].get('query', tc['args'])}"
                    elif msg.content:
                        # Final answer from the agent
                        final_answer = msg.content

                # ToolMessage: results from a tool call
                elif isinstance(msg, ToolMessage):
                    async with cl.Step(name="📄 Search Results") as step:
                        content = msg.content
                        step.output = content[:1000] + "..." if len(content) > 1000 else content

    # Send the final answer
    if final_answer:
        await cl.Message(content=final_answer).send()
    else:
        await cl.Message(content="I couldn't generate a response. Please try again.").send()


# ---------------------------------------------------------
# Welcome message
# ---------------------------------------------------------
@cl.on_chat_start
async def start():
    await cl.Message(
        content="👋 Welcome! I'm an Ask-the-Web agent. Ask me anything and I'll search the web to find answers.\n\n"
                "Try: **What are the current events in San Francisco this week?**"
    ).send()
