from youtube_transcript_api import YouTubeTranscriptApi,TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from sentence_transformers import SentenceTransformer
from typing import List
from dotenv import load_dotenv
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda
from langchain_core.output_parsers import StrOutputParser


load_dotenv()


def fetch_transcript(video_id: str, languages: list = None) -> str:
    """Fetch transcript for a YouTube video id. Returns combined transcript text."""
    if languages is None:
        languages = ["en"]
    try:
        # try get_transcript which usually returns dicts
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
    except Exception:
        # fallback to fetch which may return objects
        transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=languages)

    # handle both dicts and objects
    if transcript_list and isinstance(transcript_list[0], dict):
        transcript = " ".join(chunk.get("text", "") for chunk in transcript_list)
    else:
        transcript = " ".join(getattr(chunk, "text", "") for chunk in transcript_list)
    return transcript


def split_transcript(transcript: str, chunk_size: int = 500, chunk_overlap: int = 200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.create_documents([transcript])
    return chunks


#Step 3 & 4 - Embedding generation and Storing in vector store

# Small wrapper to adapt SentenceTransformer to the embedding interface expected
# by langchain_chroma (methods: embed_documents, embed_query).
class SentenceTransformerWrapper:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # return a list of vectors (as Python lists)
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return [emb.tolist() for emb in embeddings]

    def embed_query(self, text: str) -> List[float]:
        emb = self.model.encode(text, convert_to_numpy=True)
        return emb.tolist()
    
    # Backwards-compatible callable interface: some vectorstores call the
    # embedding function directly like `embedding_function(text)`. Provide
    # __call__ to forward to embed_query so both styles work.
    def __call__(self, text: str):
        return self.embed_query(text)

embedding_model = model = SentenceTransformerWrapper('sentence-transformers/all-MiniLM-L6-v2')


def build_vector_store(chunks, embedding_model=None):
    if embedding_model is None:
        embedding_model = SentenceTransformerWrapper('sentence-transformers/all-MiniLM-L6-v2')
    vector_store = FAISS.from_documents(chunks, embedding_model)
    return vector_store


def get_retriever(vector_store, search_type: str = "similarity", k: int = 30):
    retriever = vector_store.as_retriever(search_type=search_type, search_kwargs={"k": k})
    return retriever


def make_prompt():
    prompt = PromptTemplate(
        template="""
        You are a helpful assistant. Answer only from the provided transcript context.
        If the context is insufficient, just say that you need more context.

        {context}
        Question:{question}
        """,
        input_variables=["context", "question"],
    )
    return prompt


def build_qa_chain(retriever, llm_repo: str = "deepseek-ai/DeepSeek-V3.2-Exp", llm_task: str = "text-generation"):
    # Build a simple runnable chain similar to the original script
    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(lambda docs: "\n\n".join(d.page_content for d in docs)),
        "question": RunnablePassthrough(),
    })
    prompt = make_prompt()
    llm = HuggingFaceEndpoint(repo_id=llm_repo, task=llm_task)
    chat_model = ChatHuggingFace(llm=llm)
    parser = StrOutputParser()
    main_chain = parallel_chain | prompt | chat_model | parser
    return main_chain


if __name__ == "__main__":
    # Simple runnable script path preserves previous behavior
    video_id = "iDulhoQ2pro"
    try:
        transcript = fetch_transcript(video_id)
        print("Fetched transcript (chars):", len(transcript))
    except TranscriptsDisabled:
        print("No Transcripts available for this video")
        raise SystemExit(1)

    chunks = split_transcript(transcript)
    vector_store = build_vector_store(chunks)
    retriever = get_retriever(vector_store, search_type="similarity", k=30)
    prompt = make_prompt()
    main_chain = build_qa_chain(retriever)
    print(main_chain.invoke("Summarize the video"))
