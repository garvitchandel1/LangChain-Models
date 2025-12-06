# youtube_chat.py
# Simple, lazy RAG helper for YouTube transcripts.
# Exposes ingest_video(video_id) and ask(question).

import os
# reduce TF / oneDNN logs if some dependency pulls TF in
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

from typing import List, Optional
from dotenv import load_dotenv

load_dotenv()

# Imports used when actually doing work (keeps import cheap)
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

# Module-level state (populated by ingest_video)
video_id: Optional[str] = None
vector_store: Optional[FAISS] = None
retriever = None
_model = None   # lazy ChatHuggingFace wrapper
_prompt: Optional[PromptTemplate] = None

# default prompt template (you can change this)
_DEFAULT_PROMPT = """
You are a helpful assistant. Answer only from the provided transcript context.
If the context is insufficient, say that you need more context.

{context}

Question: {question}
"""

def _init_prompt():
    global _prompt
    if _prompt is None:
        _prompt = PromptTemplate(
            template=_DEFAULT_PROMPT,
            input_variables=["context", "question"]
        )

def _init_model():
    """
    Lazy-initialize the HF model wrapper. Adjust repo_id/task as needed.
    """
    global _model
    if _model is None:
        # Example: uses the same repo you had in original file.
        # Make sure you have necessary credentials / endpoint set up for langchain_huggingface
        llm = HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp", task="text-generation")
        _model = ChatHuggingFace(llm=llm)
    return _model

# Small wrapper to adapt SentenceTransformer to the embedding interface expected by FAISS
class SentenceTransformerWrapper:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return [emb.tolist() for emb in embeddings]

    def embed_query(self, text: str) -> List[float]:
        emb = self.model.encode(text, convert_to_numpy=True)
        return emb.tolist()

    def __call__(self, text: str):
        return self.embed_query(text)

# --- Core pipeline functions ---

def fetch_transcript(vid: str) -> str:
    """Fetch transcript text for a given YouTube video id (raises on error)."""
    try:
        transcript_list = YouTubeTranscriptApi().fetch(vid, languages=["en"])
        transcript = " ".join(chunk.text for chunk in transcript_list)
        return transcript
    except TranscriptsDisabled:
        raise RuntimeError("Transcripts disabled for this video.")
    except Exception as e:
        raise RuntimeError(f"Error fetching transcript: {e}")

def split_text(transcript: str, chunk_size: int = 500, chunk_overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = splitter.create_documents([transcript])
    return docs

def build_vector_store(docs, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    emb = SentenceTransformerWrapper(embedding_model_name)
    vs = FAISS.from_documents(docs, emb)
    return vs

def ingest_video(vid: str) -> dict:
    """
    Fetch transcript, split, embed and build FAISS index.
    Sets module globals: video_id, vector_store, retriever.
    Returns a small dict with stats.
    """
    global video_id, vector_store, retriever
    if not vid:
        raise ValueError("video_id is empty")

    # fetch
    transcript = fetch_transcript(vid)

    # split
    docs = split_text(transcript)

    # embed + store
    vs = build_vector_store(docs)

    # set module state
    video_id = vid
    vector_store = vs
    retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 30})

    # init prompt/model if needed
    _init_prompt()
    _init_model()

    return {"video_id": vid, "num_chunks": len(docs)}

def ask(question: str, top_k: int = 8) -> str:
    """
    Run retrieval -> prompt -> model and return a string answer.
    Requires ingest_video(...) to have been run earlier.
    """
    global retriever
    if retriever is None:
        raise RuntimeError("No retriever found. Call ingest_video(video_id) first.")

    # retrieve docs using current retriever
    docs = retriever.invoke(question)
    context_text = "\n\n".join(d.page_content for d in docs[:top_k])

    # build prompt and call model
    _init_prompt()
    _init_model()
    final_prompt = _prompt.invoke({"context": context_text, "question": question})
    result = _model.invoke(final_prompt)

    # result may be an object (ChatHuggingFace returns content in .content sometimes)
    if hasattr(result, "content"):
        return result.content
    return str(result)
