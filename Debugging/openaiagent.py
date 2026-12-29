
import os
from typing import Annotated, Literal

from dotenv import load_dotenv
from typing_extensions import TypedDict

from langchain_groq import ChatGroq
from langchain_core.messages import AnyMessage
from langchain_core.tools import tool

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
langsmith_api_key = (
    os.getenv("LANGSMITH_API_KEY")
    or os.getenv("LANGCHAIN_API_KEY")
)

if not groq_api_key:
    raise ValueError("GROQ_API_KEY is missing in .env")

if not langsmith_api_key:
    raise ValueError("LangSmith API key is missing in .env")

os.environ["GROQ_API_KEY"] = groq_api_key
os.environ["LANGSMITH_API_KEY"] = langsmith_api_key
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "Section-13-Groq-Agent"


# --------------------------------------------------
# 2. Define the graph state
# --------------------------------------------------

class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# --------------------------------------------------
# 3. Initialize Groq LLM
# --------------------------------------------------

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)


# --------------------------------------------------
# 4. Create a simple default graph
# --------------------------------------------------

def make_default_graph():

    graph_workflow = StateGraph(State)

    def call_model(state: State):
        response = model.invoke(state["messages"])
        return {"messages": [response]}

    graph_workflow.add_node("agent", call_model)

    graph_workflow.add_edge(START, "agent")
    graph_workflow.add_edge("agent", END)

    return graph_workflow.compile()


# --------------------------------------------------
# 5. Create a calculator tool
# --------------------------------------------------

@tool
def add(a: float, b: float) -> float:
    """Adds two numbers and returns the sum."""
    return a + b


# --------------------------------------------------
# 6. Bind tools to Groq LLM
# --------------------------------------------------

tools = [add]

model_with_tools = model.bind_tools(tools)


# --------------------------------------------------
# 7. Define the agent node
# --------------------------------------------------

def call_model(state: State):

    response = model_with_tools.invoke(state["messages"])

    return {"messages": [response]}


# --------------------------------------------------
# 8. Define conditional routing
# --------------------------------------------------

def should_continue(
    state: State
) -> Literal["tools", "__end__"]:

    last_message = state["messages"][-1]

    if last_message.tool_calls:
        return "tools"

    return END


# --------------------------------------------------
# 9. Build the alternative tool-calling graph
# --------------------------------------------------

def make_alternative_graph():

    graph_workflow = StateGraph(State)

    tool_node = ToolNode(tools)

    graph_workflow.add_node("agent", call_model)
    graph_workflow.add_node("tools", tool_node)

    graph_workflow.add_edge(START, "agent")

    graph_workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END
        }
    )

    graph_workflow.add_edge("tools", "agent")

    return graph_workflow.compile()


# --------------------------------------------------
# 10. Export the graph for LangGraph Studio
# --------------------------------------------------

agent = make_alternative_graph()
