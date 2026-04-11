from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Simple one-line prompt
prompt = PromptTemplate.from_template("{question}")

load_dotenv()
llm=HuggingFaceEndpoint(repo_id="meta-llama/Meta-Llama-3.1-8B-Instruct",task="text-generation")

model=ChatHuggingFace(llm=llm)
parser = StrOutputParser()

# Chain: prompt → model → parser
chain = prompt | model | parser

# Run it
result = chain.invoke({"question": "Hi, I'm Garvit"})
print(result)