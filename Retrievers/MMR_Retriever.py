from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document
from typing import List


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
# print(vector_store.get(include=["embeddings", "metadatas", "documents"]))

# print(vector_store.similarity_search(
#     query="What is the capital of India?",
#     k=1
# ))

# # meta-data filtering example
# print(vector_store.similarity_search_with_score(
#     query="Which article mentions New Delhi?",
#     filter={"source": "wiki2"},
# ))

retriever=vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k" : 2,"lambda_mult": 0.5})

query="Tell me about the geography and landscape of India."

results=retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"\n--Result {i+1}---")
    print(f" Content:\n{doc.page_content}\n")