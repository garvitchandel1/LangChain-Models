# app.py (patched — default generation model: google/flan-t5-small)
import os
import time
import requests
import json
from typing import List, Optional, Iterable
from dotenv import load_dotenv
load_dotenv()

# Try to import huggingface InferenceClient; optional
try:
    from huggingface_hub import InferenceClient
except Exception:
    InferenceClient = None

HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HUGGINGFACEHUB_API_TOKEN")
_hf_client = None
if InferenceClient and HF_TOKEN:
    try:
        _hf_client = InferenceClient(token=HF_TOKEN)
    except Exception:
        _hf_client = None

video_id: Optional[str] = None
vector_store = None
retriever = None
vector_chunks = None     # fallback: list of docs with .page_content

# Use an instruction-tuned HF model by default instead of gpt2
DEFAULT_GENERATION_MODEL = "google/flan-t5-small"

_DEFAULT_PROMPT = """You are a helpful assistant. Answer only from the provided transcript context.
If the context is insufficient, say that you need more context.

{context}

Question: {question}
"""

# ---------- transcript / splitting ----------
def fetch_transcript(vid: str) -> str:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
    except Exception as e:
        raise RuntimeError("Install youtube-transcript-api (pip install youtube-transcript-api).") from e

    try:
        # 1) classmethod get_transcript
        try:
            if hasattr(YouTubeTranscriptApi, "get_transcript"):
                transcript_list = YouTubeTranscriptApi.get_transcript(vid, languages=["en"])
                return " ".join(item.get("text", "") for item in transcript_list)
        except Exception:
            pass

        # 2) instance method get_transcript
        try:
            inst = YouTubeTranscriptApi()
            if hasattr(inst, "get_transcript"):
                transcript_list = inst.get_transcript(vid, languages=["en"])
                return " ".join(item.get("text", "") for item in transcript_list)
        except Exception:
            pass

        # 3) instance.fetch (older)
        try:
            inst = YouTubeTranscriptApi()
            if hasattr(inst, "fetch"):
                transcript_list = inst.fetch(vid, languages=["en"])
                out_texts = []
                for ch in transcript_list:
                    if hasattr(ch, "text"):
                        out_texts.append(ch.text)
                    elif isinstance(ch, dict) and "text" in ch:
                        out_texts.append(ch["text"])
                    else:
                        out_texts.append(str(ch))
                return " ".join(out_texts)
        except Exception:
            pass

        # 4) list_transcripts -> find_transcript -> fetch
        try:
            if hasattr(YouTubeTranscriptApi, "list_transcripts"):
                trans_list_obj = YouTubeTranscriptApi.list_transcripts(vid)
                try:
                    t = trans_list_obj.find_transcript(["en"])
                except Exception:
                    try:
                        t = next(iter(trans_list_obj), None)
                    except Exception:
                        t = None
                if t is not None:
                    fetched = t.fetch()
                    out_texts = []
                    for ch in fetched:
                        if hasattr(ch, "text"):
                            out_texts.append(ch.text)
                        elif isinstance(ch, dict) and "text" in ch:
                            out_texts.append(ch["text"])
                        else:
                            out_texts.append(str(ch))
                    return " ".join(out_texts)
        except Exception:
            pass

        api_repr = repr(YouTubeTranscriptApi)
        raise RuntimeError(f"Could not fetch transcript — youtube_transcript_api seems to expose unexpected API: {api_repr}")

    except TranscriptsDisabled:
        raise RuntimeError("Transcripts disabled for this video.")
    except Exception as e:
        raise RuntimeError(f"Error fetching transcript: {e}")


def split_text(transcript: str, chunk_size: int = 500, chunk_overlap: int = 200):
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except Exception:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except Exception:
            RecursiveCharacterTextSplitter = None

    if RecursiveCharacterTextSplitter:
        try:
            splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            docs = splitter.create_documents([transcript])
            normalized = []
            for d in docs:
                if hasattr(d, "page_content"):
                    normalized.append(d)
                elif isinstance(d, dict) and "page_content" in d:
                    normalized.append(d)
                else:
                    normalized.append(type("D", (), {"page_content": str(d)}))
            return normalized
        except Exception:
            pass

    chunks = []
    i = 0
    n = len(transcript)
    step = max(1, chunk_size - chunk_overlap)
    while i < n:
        chunk = transcript[i: i + chunk_size]
        chunks.append(type("D", (), {"page_content": chunk}))
        i += step
    return chunks

# ---------- embeddings wrapper ----------
class HFEmbeddingsWrapper:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        if model in ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"):
            self.candidate = ["sentence-transformers/all-MiniLM-L6-v2", "all-MiniLM-L6-v2"]
        else:
            self.candidate = [model]
        self._client = _hf_client
        self._chosen = None

    def _choose_model(self):
        if self._chosen:
            return
        token = HF_TOKEN
        for m in self.candidate:
            if self._client:
                self._chosen = m
                return
            if token:
                try:
                    url = f"https://router.huggingface.co/hf-inference/models/{m}"
                    r = requests.head(url, headers={"Authorization": f"Bearer {token}"}, timeout=8)
                    if r.status_code in (200, 401, 403, 405):
                        self._chosen = m
                        return
                except Exception:
                    continue
        self._chosen = self.candidate[0]

    def _rest_embeddings(self, texts: Iterable[str], batch_size: int = 8):
        token = HF_TOKEN
        if not token:
            raise RuntimeError("Set HUGGINGFACE_API_KEY (or HUGGINGFACEHUB_API_TOKEN) to use HF REST embeddings.")
        self._choose_model()
        url_candidates = [
            f"https://router.huggingface.co/hf-inference/models/{self._chosen}",
            f"https://router.huggingface.co/hf-inference/models/{self._chosen}/pipeline/feature-extraction",
            f"https://router.huggingface.co/hf-inference/models/{self._chosen}/feature-extraction",
        ]
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        out = []
        texts = list(texts)
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            payload = {"inputs": batch}
            succeeded = False
            last_exc = None
            for url in url_candidates:
                for attempt in range(3):
                    try:
                        resp = requests.post(url, headers=headers, json=payload, timeout=30)
                        if resp.status_code == 200:
                            data = resp.json()
                            if isinstance(data, dict) and "error" in data:
                                last_exc = RuntimeError(f"HF embeddings REST error: {data}")
                                break
                            if isinstance(data, dict) and "embeddings" in data:
                                batch_out = data["embeddings"]
                            else:
                                batch_out = data
                            if len(batch_out) != len(batch):
                                if isinstance(batch_out, list) and len(batch_out) == 0:
                                    raise RuntimeError("Unexpected empty embeddings from REST API")
                                if not isinstance(batch_out[0], list) and len(batch) > 1:
                                    batch_out = [batch_out] * len(batch)
                            out.extend([list(v) for v in batch_out])
                            succeeded = True
                            break
                        else:
                            if resp.status_code >= 500 and attempt < 2:
                                time.sleep(1 + attempt)
                                continue
                            last_exc = RuntimeError(f"REST embeddings failed {resp.status_code}: {resp.text}")
                            break
                    except requests.exceptions.RequestException as re:
                        last_exc = re
                        if attempt < 2:
                            time.sleep(0.5 + attempt)
                            continue
                        break
                if succeeded:
                    break
            if not succeeded:
                raise RuntimeError(f"Embeddings REST all endpoints failed. Last: {last_exc}")
        return out

    def _client_embeddings(self, texts: Iterable[str], batch_size: int = 8):
        texts = list(texts)
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            if hasattr(self._client, "embeddings"):
                resp = self._client.embeddings(model=self._chosen, inputs=batch)
                for r in resp:
                    out.append(list(r))
            elif hasattr(self._client, "feature_extraction"):
                resp = self._client.feature_extraction(batch, model=self._chosen)
                for r in resp:
                    if hasattr(r, "tolist"):
                        out.append(list(r.tolist()))
                    else:
                        out.append(list(r))
            elif hasattr(self._client, "post"):
                resp = self._client.post(f"/models/{self._chosen}", json={"inputs": batch})
                data = resp.json() if hasattr(resp, "json") else resp
                for r in data:
                    out.append(list(r))
            else:
                return self._rest_embeddings(batch, batch_size=1)
        return out

    def _local_st(self, texts: Iterable[str]):
        try:
            from sentence_transformers import SentenceTransformer
        except Exception:
            raise RuntimeError("sentence-transformers not installed for local embeddings.")
        m = self._chosen
        if m.startswith("sentence-transformers/"):
            m = m.split("/", 1)[1]
        model = SentenceTransformer(m)
        embs = model.encode(list(texts), convert_to_numpy=False, show_progress_bar=False)
        return [list(e) for e in embs]

    def _batch(self, texts: Iterable[str], batch_size: int = 8):
        self._choose_model()
        if self._client:
            try:
                return self._client_embeddings(texts, batch_size=batch_size)
            except Exception:
                pass
        try:
            return self._rest_embeddings(texts, batch_size=batch_size)
        except Exception:
            pass
        try:
            return self._local_st(texts)
        except Exception:
            pass
        raise RuntimeError("Failed to compute embeddings by any backend.")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._batch(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._batch([text])[0]

    def __call__(self, text: str):
        return self.embed_query(text)

# ---------- vector store builder ----------
def build_vector_store(docs, embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    try:
        from langchain_community.vectorstores import FAISS
    except Exception:
        try:
            from langchain.vectorstores import FAISS
        except Exception:
            FAISS = None

    emb = HFEmbeddingsWrapper(embedding_model_name)
    texts = [getattr(d, "page_content", str(d)) for d in docs]
    embeddings = emb.embed_documents(texts)

    if FAISS is not None:
        try:
            try:
                vs = FAISS.from_texts(texts, emb.embed_documents)
                return vs
            except Exception:
                class EmbObj:
                    def __init__(self, fn):
                        self.embed_documents = fn
                vs = FAISS.from_documents(docs, EmbObj(emb.embed_documents))
                return vs
        except Exception:
            pass

    return {"texts": texts, "embeddings": embeddings}

# ---------- generation ----------
def _call_hf_client_text_generation(prompt: str, model: str, max_new_tokens: int = 256):
    client = _hf_client
    if not client:
        raise RuntimeError("HF client not configured")

    try:
        resp = client.text_generation(model=model, inputs=prompt, parameters={"max_new_tokens": max_new_tokens})
        if isinstance(resp, list) and resp and isinstance(resp[0], dict):
            return resp[0].get("generated_text") or str(resp[0])
        if isinstance(resp, dict):
            return resp.get("generated_text", str(resp))
        return str(resp)
    except Exception:
        pass

    try:
        resp = client.text_generation(model=model, prompt=prompt, max_new_tokens=max_new_tokens)
        if isinstance(resp, list) and resp and isinstance(resp[0], dict):
            return resp[0].get("generated_text") or str(resp[0])
        if isinstance(resp, dict):
            return resp.get("generated_text", str(resp))
        return str(resp)
    except Exception:
        pass

    try:
        if hasattr(client, "post"):
            resp = client.post(f"/models/{model}", json={"inputs": prompt, "parameters": {"max_new_tokens": max_new_tokens}})
            data = resp.json() if hasattr(resp, "json") else resp
            if isinstance(data, list) and data and isinstance(data[0], dict):
                return data[0].get("generated_text") or str(data[0])
            if isinstance(data, dict) and "generated_text" in data:
                return data["generated_text"]
            return str(data)
    except Exception:
        pass

    raise RuntimeError("HF client could not generate text with any supported call pattern.")

def _text_generation_rest(prompt: str, model: str, token: str, max_new_tokens: int = 256):
    if not token:
        raise RuntimeError("Set HUGGINGFACE_API_KEY (or HUGGINGFACEHUB_API_TOKEN) to use HF REST generation.")

    base = f"https://router.huggingface.co/hf-inference/models/{model}"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    tried = []
    last_err = None

    payloads = [
        {"inputs": prompt, "parameters": {"max_new_tokens": max_new_tokens}},
        {"inputs": {"text": prompt}, "parameters": {"max_new_tokens": max_new_tokens}},
    ]

    lower_model = (model or "").lower()
    if any(k in lower_model for k in ("chat", "gpt", "llama", "vicuna", "chatglm")):
        chat_payload = {
            "inputs": {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ]
            },
            "parameters": {"max_new_tokens": max_new_tokens},
        }
        payloads.insert(0, chat_payload)

    for payload in payloads:
        tried.append(("router", base, payload))
        for attempt in range(3):
            try:
                resp = requests.post(base, headers=headers, json=payload, timeout=60)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list) and data and isinstance(data[0], dict):
                        txt = data[0].get("generated_text") or data[0].get("text") or data[0].get("content")
                        return txt or str(data[0])
                    if isinstance(data, dict):
                        if "generated_text" in data:
                            return data["generated_text"]
                        if "text" in data:
                            return data["text"]
                        if "choices" in data and isinstance(data["choices"], list) and data["choices"]:
                            c0 = data["choices"][0]
                            if isinstance(c0, dict) and ("text" in c0 or "message" in c0):
                                return c0.get("text") or c0.get("message") or json.dumps(c0)
                        return json.dumps(data)
                    return resp.text
                else:
                    last_err = (resp.status_code, resp.text)
                    if resp.status_code >= 500 and attempt < 2:
                        time.sleep(1 + attempt)
                        continue
                    break
            except requests.exceptions.RequestException as re:
                last_err = re
                if attempt < 2:
                    time.sleep(0.5 + attempt)
                    continue
                break

    raise RuntimeError(f"HF REST generation via router failed. Last error: {last_err}. Tried payloads: {len(payloads)}. Ensure model id '{model}' is valid and your HF token has inference permissions.")

def generate_text(prompt: str, model: str = DEFAULT_GENERATION_MODEL, max_new_tokens: int = 256) -> str:
    token = HF_TOKEN
    if _hf_client:
        try:
            return _call_hf_client_text_generation(prompt, model, max_new_tokens=max_new_tokens)
        except Exception as e:
            client_exc = e
        else:
            client_exc = None
    else:
        client_exc = None

    if not token:
        raise RuntimeError("No Hugging Face token found. Set HUGGINGFACE_API_KEY or HUGGINGFACEHUB_API_TOKEN.")

    try:
        return _text_generation_rest(prompt, model, token, max_new_tokens=max_new_tokens)
    except Exception as e:
        msg = f"Router REST error: {e}"
        if client_exc:
            msg = f"HF client error: {client_exc}; Router REST error: {e}"
        raise RuntimeError(msg)

# ---------- ingest / ask ----------
def ingest_video(vid: str,
                 chunk_size: int = 500,
                 chunk_overlap: int = 200,
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 generation_model: str = DEFAULT_GENERATION_MODEL) -> dict:
    global video_id, vector_store, retriever, vector_chunks
    if not vid:
        raise ValueError("video_id is empty")

    transcript = fetch_transcript(vid)
    docs = split_text(transcript, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    vs = build_vector_store(docs, embedding_model_name=embedding_model)

    video_id = vid
    vector_store = vs
    vector_chunks = docs

    try:
        if hasattr(vs, "as_retriever"):
            retr = vs.as_retriever(search_type="similarity", search_kwargs={"k": 30})
        else:
            retr = None
    except Exception:
        retr = None
    retriever = retr

    try:
        setattr(vector_store, "last_transcript", transcript)
    except Exception:
        pass
    try:
        setattr(ingest_video, "last_transcript", transcript)
    except Exception:
        pass

    setattr(ingest_video, "_generation_model", generation_model)
    return {"video_id": vid, "num_chunks": len(docs)}

def _cosine_sim(a, b):
    from math import sqrt
    dot = sum(x*y for x,y in zip(a,b))
    na = sqrt(sum(x*x for x in a))
    nb = sqrt(sum(y*y for y in b))
    return dot / (na*nb) if na and nb else 0.0

def _simple_similarity_search_in_module(query: str, docs, embedding_model: str, top_k: int):
    texts = [getattr(d, "page_content", str(d)) for d in docs]
    emb = HFEmbeddingsWrapper(embedding_model)
    text_embs = emb.embed_documents(texts)
    q_emb = emb.embed_query(query)
    scored = [(d, _cosine_sim(q_emb, embv)) for d, embv in zip(docs, text_embs)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [d for d, s in scored[:top_k]]

def ask(question: str, top_k: int = 8, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2") -> str:
    global retriever, vector_store, vector_chunks

    docs = None
    try:
        if retriever is not None:
            if hasattr(retriever, "get_relevant_documents"):
                docs = retriever.get_relevant_documents(question)
            elif hasattr(retriever, "retrieve"):
                docs = retriever.retrieve(question)
            elif hasattr(retriever, "invoke"):
                docs = retriever.invoke(question)
            elif hasattr(retriever, "similarity_search"):
                docs = retriever.similarity_search(question, k=top_k)
    except Exception:
        docs = None

    if not docs and vector_store is not None:
        try:
            if isinstance(vector_store, dict) and "embeddings" in vector_store:
                texts = vector_store["texts"]
                embs = vector_store["embeddings"]
                emb_wrapper = HFEmbeddingsWrapper(embedding_model)
                q_emb = emb_wrapper.embed_query(question)
                scored = list(zip(texts, [ _cosine_sim(q_emb, e) for e in embs ]))
                scored.sort(key=lambda x: x[1], reverse=True)
                docs = [type("D", (), {"page_content": t}) for t, s in scored[:top_k]]
            elif hasattr(vector_store, "similarity_search"):
                docs = vector_store.similarity_search(question, k=top_k)
        except Exception:
            docs = None

    if not docs and vector_chunks:
        try:
            docs = _simple_similarity_search_in_module(question, vector_chunks, embedding_model, top_k)
        except Exception:
            docs = None

    if not docs:
        try:
            lt = None
            if hasattr(vector_store, "last_transcript"):
                lt = getattr(vector_store, "last_transcript")
            if not lt and hasattr(ingest_video, "__dict__") and "last_transcript" in ingest_video.__dict__:
                lt = getattr(ingest_video, "last_transcript", None)
            if lt:
                sdocs = split_text(lt, chunk_size=500, chunk_overlap=200)
                docs = _simple_similarity_search_in_module(question, sdocs, embedding_model, top_k)
        except Exception:
            docs = None

    if not docs:
        raise RuntimeError("No retriever found. Call ingest_video(video_id) first or ensure ingestion succeeded.")

    context_text = "\n\n".join(
        getattr(d, "page_content", str(d))
        for d in (docs if isinstance(docs, list) else docs[:top_k])[:top_k]
    )
    prompt = _DEFAULT_PROMPT.format(context=context_text, question=question)
    generation_model = getattr(ingest_video, "_generation_model", DEFAULT_GENERATION_MODEL)
    return generate_text(prompt, model=generation_model, max_new_tokens=512)
