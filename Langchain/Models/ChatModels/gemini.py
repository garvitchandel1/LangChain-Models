from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

from dotenv import load_dotenv
load_dotenv()
# 1. Initialize Gemini
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

# 2. Define a simple node
def call_gemini(state):
    messages = state['messages']
    response = llm.invoke(messages)
    return {"messages": [response]}

# 3. Build the graph
workflow = StateGraph(dict) # Simplified state
workflow.add_node("agent", call_gemini)
workflow.set_entry_point("agent")
workflow.add_edge("agent", END)

app = workflow.compile()

response=app.invoke({"messages": [{"role": "user", "content": "Hello, Gemini!"}]})
print(response)