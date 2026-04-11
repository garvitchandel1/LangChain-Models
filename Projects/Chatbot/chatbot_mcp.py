from langgraph.graph import StateGraph,START,END
from typing import Optional, TypedDict,Annotated
from langchain_core.messages import BaseMessage,HumanMessage,AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import operator
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.tools import tool, BaseTool
import aiosqlite

#Tool imports
from langgraph.prebuilt import ToolNode,tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import tool
import requests
import sys
import asyncio
import threading
load_dotenv()


_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()

def _submit_async(coro):
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    """Schedule a coroutine on the backend event loop."""
    return _submit_async(coro)

#1: Model
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

#2. Tools

search_tool=DuckDuckGoSearchRun(region="us-en")

api_wrapper = WikipediaAPIWrapper(top_k_results=5, doc_content_chars_max=1000)
wikipedia_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

@tool
def get_stock_price(symbol:str)-> dict:
    """
    Fetch the latest stock price for a given symbol (e.g. 'AAPL','TSLA')
    using alpha vantage with API key in the URL.
    """
    url=f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=IUNW1OFOI5LBPE6T"
    r=requests.get(url)

    return r.json()

client = MultiServerMCPClient(
    {
        "arith": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["D:\\Switch\\LangChain Models\\Projects\\Chatbot\\calculator.py"],
        },
        "expense": {
            "transport": "streamable_http",  # if this fails, try "sse"
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
        }
    }
)

def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []
    
mcp_tools = load_mcp_tools()


tools=[search_tool,wikipedia_tool,get_stock_price,*mcp_tools]
model=model.bind_tools(tools)

#3 State


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]
    title : Optional[str]

async def chat_node(state: ChatState):
    """LLM node that may answer or request a tool call."""
    messages = state["messages"]
    response = await model.ainvoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools) if tools else None

async def generate_title(state:ChatState):
    messages=state['messages']
    first_user_message=None
    for message in (messages):
        if isinstance(message, HumanMessage):
            first_user_message=message.content
            break
    if not first_user_message:
        return {'title': "Chat Conversation"}
    
    prompt=f"Generate a concise title for the following conversation: {first_user_message}"
    title_response=await model.ainvoke([HumanMessage(content=prompt)])
    return {'title': title_response.content}
    
async def router_after_chat(state: ChatState):
    if tools_condition(state) == "tools":
        return "tools"
    if state.get("title") is None:
        return "generate_title"
    return END

async def _init_checkpointer():
    conn = await aiosqlite.connect(database="chatbot.db")
    return AsyncSqliteSaver(conn)


checkpointer = run_async(_init_checkpointer())

graph=StateGraph(ChatState)

graph.add_node('chat_node',chat_node)
graph.add_node('generate_title',generate_title)
graph.add_node("tools",tool_node)


graph.add_edge(START, "chat_node")

graph.add_conditional_edges(
    "chat_node",
    router_after_chat,
    {
        "tools": "tools",
        "generate_title": "generate_title",
        END: END,
    }
)

graph.add_edge("tools", "chat_node")
graph.add_edge("generate_title", END)


chatbot=graph.compile(checkpointer=checkpointer)


async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)


def retrieve_all_threads():
    return run_async(_alist_threads())

# response=chatbot.invoke({'messages':[HumanMessage(content="Tell me about quantum mechanics.")]})
# print(response)


# stream=chatbot.stream(
#     {'messages' : [HumanMessage(content="Hello! How are you?")]},
#     config={'configurable' : {'thread_id':'1'}},
#     stream_mode='messages'
# )

# for chunk in stream:
#     if chunk.content:
#         print(chunk.content,end='',flush=True)

# thread_id='1'
# while True:
#     user_message=input('Type here :')
#     print('User:', user_message)
#     if user_message.lower() in ['exit','quit','q']:
#         print('Exiting chat...')
#         break
    
#     config={'configurable' : {'thread_id':thread_id}}
#     response=chatbot.invoke({'messages' : [HumanMessage(content=user_message)]}, config=config)
#     print('Assistant:', response['messages'][-1].content)
