from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from typing import List
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import Literal

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")
chat_model=ChatHuggingFace(llm=llm)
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


model = SentenceTransformerWrapper('sentence-transformers/all-MiniLM-L6-v2')

doc1 = Document(
    page_content="India is a country in South Asia. It is the seventh-largest country by land area, the second-most populous country, and the most populous democracy in the world.",
    metadata={"source": "wiki1"}
)
doc2 = Document(
    page_content="The capital of India is New Delhi. It is known for its rich history, culture, and architecture.",
    metadata={"source": "wiki2"}
)
doc3 = Document(
    page_content="India has a diverse landscape that includes the Himalayan mountain range, the Thar Desert, and the coastal regions along the Arabian Sea and the Bay of Bengal.",
    metadata={"source": "wiki3"}
)
doc4 = Document(
    page_content="The economy of India is one of the fastest-growing in the world, with major industries including information technology, telecommunications, textiles, chemicals, biotechnology, and pharmaceuticals.",
    metadata={"source": "wiki4"}
)

docs = [doc1, doc2, doc3, doc4]

vector_store = Chroma(
    embedding_function=model,
    persist_directory="chroma_db",
    collection_name='sample'
)

vector_store.add_documents(docs)

similarity_retriever=vector_store.as_retriever(search_kwargs={"k" : 4})

retriever=MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(search_kwargs={"k":4}),
    llm=chat_model
)
query="Give information about india that is relevant to me"

similarity_results=similarity_retriever.invoke(query)

mqr_results=retriever.invoke(query)

for i, doc in enumerate(similarity_results):
    print(f"\n--Result {i+1}---")
    print(f" Content:\n{doc.page_content}\n")

for i, doc in enumerate(mqr_results):
    print(f"\n--Result {i+1}---")
    print(f" Content:\n{doc.page_content}\n")