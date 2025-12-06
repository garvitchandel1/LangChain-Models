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
#Step 1 Document Loading

video_id="_iyBBZQJzJM"

try:
    transcript_list=YouTubeTranscriptApi().fetch(video_id,languages=["en"])

    transcript = " ".join(chunk.text for chunk in transcript_list)
    #print(transcript)
except TranscriptsDisabled:
    print("No Transcripts available for this video")


#Step 2 Text Splitting

splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=200)
chunks=splitter.create_documents([transcript])

# print(len(chunks))

# print(chunks[0])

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

embedding_model=model = SentenceTransformerWrapper('sentence-transformers/all-MiniLM-L6-v2')

vector_store=FAISS.from_documents(chunks,embedding_model)

#print(vector_store.index_to_docstore_id)

#Steps 5 Retriever

retriever=vector_store.as_retriever(search_type="similarity",search_kwargs={"k":30})

#print(retriever.invoke('What is Attention?'))

#Step 6 Augmentation

prompt=PromptTemplate(
    template="""
    You are a helpful assistant. Answe Only from the provided transcript context.
    If the context is insufficient, just say that you need more context.

    {context}
    Question:{question}
    """,
    input_variables=['context','question']
)

question="What is the topic being discussed in the video?"
retrieved_docs=retriever.invoke(question)

context_text="\n\n".join (doc.page_content for doc in retrieved_docs)

final_prompt=prompt.invoke({"context":context_text,"question":question})

#Step 7 Generation
llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation" )

model=ChatHuggingFace(llm=llm)

#Answer=model.invoke(final_prompt)

#print(Answer.content)

#Final STEP: Creating a chain

def format_docs(retrived_docs):
    context_text="\n\n".join (doc.page_content for doc in retrieved_docs)
    return context_text

parallel_chain=RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

#print(parallel_chain.invoke("Who is the author of the video?"))

parser=StrOutputParser()
main_chain=parallel_chain | prompt| model|parser

print(main_chain.invoke("Summarize the video"))
