from langchain_text_splitters import RecursiveCharacterTextSplitter

text="Space, the final frontier. These are the voyages of the starship Enterprise. Its five-year mission: to explore strange new worlds, to seek out new life and new civilizations, to boldly go where. Black holes are regions of spacetime exhibiting such strong gravitational effects that nothing—not even particles and electromagnetic radiation such as light—can escape from inside it. The theory of general relativity predicts that a sufficiently compact mass can deform spacetime to form a black hole."

splitter=RecursiveCharacterTextSplitter(
    chunk_size=40,
    chunk_overlap=0,
)

chunks=splitter.split_text(text)
print(chunks)