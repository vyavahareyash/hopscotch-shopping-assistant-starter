"""The LangGraph agent with memory (session step 3).

Each request runs this graph once:

    START -> load_memory -> agent -> (tools -> agent)* -> save_memory -> END

- ``load_memory`` reads the chat history from Redis and adds the new question.
- ``agent`` calls the model, which either answers or asks for a tool.
- ``tools`` runs the requested tools and hands the results back to ``agent``.
- ``save_memory`` writes the question and the final answer to Redis.

The user ID and the thread ID always come from ``config["configurable"]``,
which the API fills from the sign-in token. They never come from the model.
"""

from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from assistant.config import llm
from assistant.memory import load_history, save_messages
from assistant.prompts import SYSTEM_PROMPT
from assistant.tools import TOOLS


class ChatState(MessagesState):
    """State passed between the nodes during one request.

    Attributes:
        messages: Inherited from ``MessagesState``. Holds the loaded history,
            this turn's question and every model and tool message of this turn.
        question: This turn's question as plain text, kept separately so that
            ``save_memory`` can store it without searching ``messages``.
    """

    question: str


def ids(config: RunnableConfig) -> tuple[str, str]:
    """Read the user ID and the thread ID from the run config.

    Args:
        config: The run config passed to ``graph.invoke`` by the API.

    Returns:
        A ``(user_id, thread_id)`` tuple.
    """
    return config["configurable"]["user_id"], config["configurable"]["thread_id"]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def load_memory(state: ChatState, config: RunnableConfig):
    """Node: load the chat history from Redis and append this turn's question.

    Returns:
        A state update that sets ``messages`` to the history plus the question.
    """
    user_id, thread_id = ids(config)
    history = load_history(user_id, thread_id)
    return {"messages": history + [HumanMessage(state["question"])]}


# The model with the tool schemas attached, built once and reused for every request.
llm_with_tools = llm.bind_tools(TOOLS)


def agent(state: ChatState):
    """Node: call the model with the system prompt and the conversation so far.

    Returns:
        A state update that appends the model's reply, which is either a final
        answer or a request to call one or more tools.
    """
    # The system prompt is added on every call and is never stored in Redis.
    response = llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT)] + state["messages"])
    return {"messages": [response]}


def after_agent(state: ChatState) -> Literal["tools", "save_memory"]:
    """Edge: decide where to go after the ``agent`` node.

    Returns:
        ``"tools"`` if the model asked for a tool, otherwise ``"save_memory"``.
    """
    if state["messages"][-1].tool_calls:
        return "tools"
    return "save_memory"


def save_memory(state: ChatState, config: RunnableConfig):
    """Node: store this turn's question and final answer in Redis.

    Returns:
        An empty state update; the node only writes to Redis.
    """
    user_id, thread_id = ids(config)
    answer = state["messages"][-1].content
    # Only the question and the final answer are kept. Tool calls stay in this turn.
    save_messages(user_id, thread_id, [HumanMessage(state["question"]), AIMessage(answer)])
    return {}


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph():
    """Assemble and compile the agent graph.

    Returns:
        The compiled graph, ready for ``graph.invoke({"question": ...}, config=...)``.
    """
    graph = StateGraph(ChatState)

    # Nodes: two memory nodes around the usual agent and tools loop.
    graph.add_node("load_memory", load_memory)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("save_memory", save_memory)

    # Edges: load memory, then loop between agent and tools until the model
    # answers without a tool call, then save memory and finish.
    graph.add_edge(START, "load_memory")
    graph.add_edge("load_memory", "agent")
    graph.add_conditional_edges("agent", after_agent)
    graph.add_edge("tools", "agent")
    graph.add_edge("save_memory", END)

    return graph.compile()


# Built once when the copy starts, then reused for every request.
graph = build_graph()


# ---------------------------------------------------------------------------
# Self-test: python -m assistant.graph
# Expected: three answers. The jacket search uses the size and budget from the
# first message, and "the second one" is added to the cart.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from assistant.config import redis_client
    from assistant.memory import history_key
    from assistant.tools import cart_key

    # Start from an empty chat and an empty cart on every run.
    redis_client.delete(history_key("user_test", "thread_try"), cart_key("user_test"))
    config = {"configurable": {"user_id": "user_test", "thread_id": "thread_try"}}
    questions = [
        "My son is 5 and wears 5-6Y. Keep each item under 1,500 rupees.",
        "Show me jackets.",
        "Add the second one.",
    ]
    for question in questions:
        result = graph.invoke({"question": question}, config=config)
        print("Q:", question)
        print("A:", result["messages"][-1].content, "\n")
