from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings
from dotenv import load_dotenv

import numpy as np

load_dotenv()

text_splitter=SemanticChunker(
    OpenAIEmbeddings(),breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)


text="""
The history of mathematics stretches back thousands of years, evolving through ancient civilizations such as the Babylonians, Egyptians, and Greeks. Modern cinema also continues to transform rapidly, shaped by advances in digital effects, new storytelling techniques, and shifting audience expectations. Each field has developed along its own path, reflecting how human knowledge and expression grow over time.

Renewable energy has emerged as one of the most important global priorities, driven by concerns over climate change and the need for sustainable development. Solar, wind, and hydroelectric technologies are becoming increasingly efficient and accessible, signaling a significant shift toward cleaner sources of power."""


chunks=text_splitter.create_documents([text])

print(len(chunks))
print(chunks)