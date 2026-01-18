import os
import warnings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.schema import SystemMessage, HumanMessage
from langchain_core.messages.tool import ToolMessage
from langgraph.graph import StateGraph, START


warnings.filterwarnings("ignore")


# 1. SETUP - Using latest 2026 model names
# Update to Gemini 2.5 Flash for speed and reliability
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

@tool
def cancel_order(order_id: str) -> str:
    """Cancel an order that hasn't shipped."""
    return f"Order {order_id} has been cancelled successfully."

# Bind the tool to the LLM
llm_with_tools = llm.bind_tools([cancel_order])

# 2. THE BRAIN
def call_modal(state):
    msgs = state["messages"]
    order = state.get("order", {"order_id": "UNKNOWN"})

    # Prompt with narrow formatting
    prompt = (
        f"You are an e-commerce support agent.\n"
        f"ORDER ID: {order['order_id']}\n"
        "If asked to cancel, call cancel_order."
    )

    full = [SystemMessage(content=prompt)] + msgs

    # First Pass
    response = llm_with_tools.invoke(full)
    
    # PATCH: Prevents the 'thought_signature' error by 
    # ensuring content isn't empty on tool calls
    if response.tool_calls and not response.content:
        response.content = "I will proceed with the cancellation."
        
    out = [response]

    if response.tool_calls:
        tc = response.tool_calls[0]
        # Execute the Python tool logic
        result = cancel_order.invoke(tc["args"])
        
        out.append(
            ToolMessage(
                content=str(result),
                tool_call_id=tc["id"]
            )
        )

        # Second Pass: Final confirmation to user
        final_response = llm_with_tools.invoke(full + out)
        out.append(final_response)
    
    return {"messages": out}

# 3. ORCHESTRATION
def construct_graph():
    builder = StateGraph(dict)
    builder.add_node("assistant", call_modal)
    builder.add_edge(START, "assistant")
    return builder.compile()

graph = construct_graph()

if __name__ == "__main__":
    example_order = {"order_id": "A12345"}
    convo = [HumanMessage(content="Cancel order A12345")]
    
    # Run the graph
    result = graph.invoke({"order": example_order, "messages": convo})
    
    for msg in result["messages"]:
        print(f"--- {msg.type.upper()} ---")
        print(f"{msg.content}\n")