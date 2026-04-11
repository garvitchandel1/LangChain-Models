from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import requests
from typing import Optional, TypedDict, Annotated, Any, Dict, List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool, BaseTool
from langchain_groq import ChatGroq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from sentence_transformers import SentenceTransformer

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()

# Postgres is only imported when DATABASE_URL is set (production).
# Locally we fall back to SQLite — no libpq or psycopg install needed.
_DATABASE_URL = os.environ.get("DATABASE_URL")
if _DATABASE_URL:
    import psycopg
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

# ============================================================
# 🔁 BACKEND EVENT LOOP
# ============================================================

_BACKEND_LOOP = asyncio.new_event_loop()


def _run_loop(loop: asyncio.AbstractEventLoop):
    asyncio.set_event_loop(loop)
    loop.run_forever()


threading.Thread(target=_run_loop, args=(_BACKEND_LOOP,), daemon=True).start()


def run_async(coro):
    """Run async code safely from Streamlit."""
    return asyncio.run_coroutine_threadsafe(coro, _BACKEND_LOOP).result()


# ============================================================
# 🤖 MODELS
# ============================================================

# openai/gpt-oss-120b served through Groq's OpenAI-compatible endpoint.
# base_model is unbound — used for lightweight tasks like title generation.
# chat_model will have tools bound to it after tools are defined.
base_model = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.environ["GROQ_API_KEY"],
)


class SentenceTransformerWrapper:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        clean_texts: List[str] = []
        for t in texts:
            if t is None:
                continue
            if not isinstance(t, str):
                try:
                    t = str(t)
                except Exception:
                    continue
            elif type(t) is not str:
                t = str(t)
            t = t.strip()
            if not t:
                continue
            clean_texts.append(t)

        if not clean_texts:
            return []

        try:
            vectors = self.model.encode(
                clean_texts, convert_to_numpy=True, show_progress_bar=False
            )
        except TypeError:
            vectors = []
            for t in clean_texts:
                vectors.append(
                    self.model.encode(
                        t, convert_to_numpy=True, show_progress_bar=False
                    ).tolist()
                )
            return vectors

        if hasattr(vectors, "tolist"):
            return vectors.tolist()
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> List[float]:
        if text is None:
            text = ""
        if isinstance(text, (list, tuple)):
            text = " ".join(str(t) for t in text if t is not None)
        elif not isinstance(text, str):
            text = str(text)
        elif type(text) is not str:
            text = str(text)
        return self.model.encode(text, convert_to_numpy=True).tolist()

    def __call__(self, text: str):
        return self.embed_query(text)


embedding_model = SentenceTransformerWrapper(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# ============================================================
# 📄 PDF RETRIEVER STORE
# ============================================================

_THREAD_RETRIEVERS: Dict[str, Any] = {}
_THREAD_METADATA: Dict[str, Any] = {}

# FIX: Use threading.local() instead of a bare global so concurrent
# requests from different users don't overwrite each other's active thread.
_thread_local = threading.local()


def _set_active_thread_id(thread_id: Optional[str]) -> None:
    _thread_local.active_thread_id = str(thread_id) if thread_id is not None else None


def _get_active_thread_id() -> Optional[str]:
    return getattr(_thread_local, "active_thread_id", None)


def _get_retriever(thread_id: Optional[str]):
    return _THREAD_RETRIEVERS.get(str(thread_id))


def ingest_pdf(file_bytes, thread_id: str, filename: Optional[str] = None) -> dict:
    if not file_bytes:
        raise ValueError("No bytes received")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(file_bytes)
        path = f.name

    try:
        docs = PyPDFLoader(path).load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )
        chunks = splitter.split_documents(docs)

        texts = [c.page_content for c in chunks if c.page_content]
        metas = [c.metadata for c in chunks if c.page_content]

        store = FAISS.from_texts(
            texts=texts,
            embedding=embedding_model,
            metadatas=metas,
        )

        _THREAD_RETRIEVERS[str(thread_id)] = store.as_retriever(k=4)
        _THREAD_METADATA[str(thread_id)] = {
            "filename": filename or os.path.basename(path),
            "documents": len(docs),
            "chunks": len(chunks),
        }
        _set_active_thread_id(thread_id)

        return _THREAD_METADATA[str(thread_id)]

    finally:
        try:
            os.remove(path)
        except OSError:
            pass


# ============================================================
# 🛠 TOOLS
# ============================================================

search_tool = DuckDuckGoSearchRun(region="us-en")

wiki_tool = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=5)
)


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock price for a given stock ticker symbol (e.g. AAPL, TSLA).
    """
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=IUNW1OFOI5LBPE6T"
    )
    return requests.get(url).json()


class RagToolInput(BaseModel):
    # FIX: thread_id removed from schema entirely — the LLM was frequently
    # omitting or hallucinating it, causing the retriever lookup to fail.
    # thread_id is now resolved server-side from _get_active_thread_id(),
    # which is set in chat_node before the model is ever invoked.
    query: str = Field(..., description="The question or topic to look up in the uploaded PDF.")


@tool(args_schema=RagToolInput)
def rag_tool(query: str) -> dict:
    """Retrieve relevant information from the PDF that the user has uploaded in this conversation."""
    # Resolve thread_id purely from server-side state — never trust the LLM to supply it.
    effective_thread_id = _get_active_thread_id()

    retriever = _get_retriever(effective_thread_id) if effective_thread_id else None

    # Last-resort fallback: if there is exactly one indexed PDF, use it.
    if not retriever and len(_THREAD_RETRIEVERS) == 1:
        only_id = next(iter(_THREAD_RETRIEVERS))
        retriever = _THREAD_RETRIEVERS[only_id]
        effective_thread_id = only_id

    if not retriever:
        return {
            "error": "No PDF indexed for this conversation. Ask the user to upload one.",
            "query": query,
            "thread_id": effective_thread_id,
        }

    docs = retriever.invoke(query)
    return {
        "query": query,
        "context": [d.page_content for d in docs],
        "metadata": [d.metadata for d in docs],
        "source_file": _THREAD_METADATA.get(effective_thread_id, {}).get("filename"),
    }


# ============================================================
# 🌐 MCP TOOLS
# ============================================================
# NOTE: The local stdio calculator MCP tool is excluded on deployment
# because Streamlit Community Cloud has no access to a local calculator.py.
# Only the remote HTTP MCP server is kept.

client = MultiServerMCPClient(
    {
        "expense": {
            "transport": "streamable_http",
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp",
        },
    }
)


def _sanitize_tool_schema(tool: Any) -> Any:
    """Ensure tool schemas don't contain None in properties."""

    def _sanitize_schema(schema: Any) -> Any:
        if schema is None:
            return {"type": "string"}
        if isinstance(schema, dict):
            clean: dict[str, Any] = {}
            for k, v in schema.items():
                if k == "properties":
                    if isinstance(v, dict):
                        clean_props: dict[str, Any] = {}
                        for pk, pv in v.items():
                            clean_props[pk] = _sanitize_schema(pv)
                        clean["properties"] = clean_props
                    else:
                        clean["properties"] = {}
                elif k in ("items",):
                    clean[k] = _sanitize_schema(v)
                elif k in ("anyOf", "oneOf", "allOf"):
                    if isinstance(v, list):
                        clean[k] = [_sanitize_schema(x) for x in v if x is not None]
                    else:
                        clean[k] = []
                else:
                    clean[k] = _sanitize_schema(v) if isinstance(v, (dict, list)) else v
            if "type" not in clean and "anyOf" not in clean:
                clean["type"] = "object"
            return clean
        if isinstance(schema, list):
            return [_sanitize_schema(x) for x in schema if x is not None]
        return schema

    if isinstance(tool, dict):
        params = tool.get("parameters")
        tool["parameters"] = _sanitize_schema(params or {"type": "object"})
        return tool

    if hasattr(tool, "args_schema") and isinstance(tool.args_schema, dict):
        tool.args_schema = _sanitize_schema(tool.args_schema)
    return tool


def load_mcp_tools() -> list[BaseTool]:
    try:
        tools = run_async(client.get_tools())
        return [_sanitize_tool_schema(t) for t in tools]
    except Exception:
        return []


mcp_tools = load_mcp_tools()

tools = [
    search_tool,
    wiki_tool,
    get_stock_price,
    rag_tool,
    *mcp_tools,
]

# FIX: bind tools onto a fresh copy so base_model stays unbound
chat_model = base_model.bind_tools(tools)

# ============================================================
# 🧠 LANGGRAPH STATE
# ============================================================


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    title: Optional[str]


def chat_node(state: ChatState, config=None):
    thread_id = config.get("configurable", {}).get("thread_id")
    _set_active_thread_id(thread_id)
    system = SystemMessage(
        content=(
            "You are a helpful assistant. "
            "When the user asks about a PDF or document, always call rag_tool with their question. "
            "rag_tool only needs a query — do not pass thread_id."
        )
    )
    # FIX: use chat_model (tool-bound), not base_model
    response = chat_model.invoke(
        [system, *state["messages"]], config=config
    )
    return {"messages": [response]}


def generate_title(state: ChatState):
    for m in state["messages"]:
        if isinstance(m, HumanMessage):
            # FIX: use base_model (unbound) — no tool overhead for a simple title
            res = base_model.invoke(
                [HumanMessage(content=f"Generate a short 4-6 word chat title for this message. Reply with only the title, no punctuation: {m.content}")]
            )
            return {"title": res.content}
    return {"title": "Chat"}


def route(state: ChatState):
    if tools_condition(state) == "tools":
        return "tools"
    if state.get("title") is None:
        return "generate_title"
    return END


# ============================================================
# 💾 CHECKPOINTER — MemorySaver locally, PostgreSQL in production
# ============================================================
# Locally:     no DATABASE_URL needed — uses in-memory checkpointer.
#              Conversations are lost on restart, which is fine for testing.
# Production:  set DATABASE_URL = "postgresql://user:pass@host:5432/db"
#              in your Streamlit secrets or environment variables.

async def _init_checkpointer():
    if _DATABASE_URL:
        conn = await psycopg.AsyncConnection.connect(
            _DATABASE_URL, autocommit=True
        )
        saver = AsyncPostgresSaver(conn)
        await saver.setup()  # Creates tables on first run, safe to repeat.
        return saver
    else:
        return MemorySaver()


checkpointer = run_async(_init_checkpointer())

# ============================================================
# 🧩 GRAPH
# ============================================================

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_node("generate_title", generate_title)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges(
    "chat_node",
    route,
    {"tools": "tools", "generate_title": "generate_title", END: END},
)
graph.add_edge("tools", "chat_node")
graph.add_edge("generate_title", END)

chatbot = graph.compile(checkpointer=checkpointer)

# ============================================================
# 🧵 THREAD HELPERS (SYNC)
# ============================================================


def retrieve_all_threads():
    # MemorySaver.list() is synchronous; AsyncPostgresSaver uses async.
    try:
        if _DATABASE_URL:
            async def _alist():
                out = set()
                async for cp in checkpointer.alist(None):
                    out.add(cp.config["configurable"]["thread_id"])
                return list(out)
            return run_async(_alist())
        else:
            return [
                cp.config["configurable"]["thread_id"]
                for cp in checkpointer.list(None)
            ]
    except Exception:
        return []


def thread_document_metadata(thread_id: str) -> dict:
    return _THREAD_METADATA.get(str(thread_id), {})