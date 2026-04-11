from langchain_community.document_loaders import WebBaseLoader

from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")
model=ChatHuggingFace(llm=llm)

prompt1=PromptTemplate(
    template="answer the following question \n {question} from the following text -\n {text}",
    input_variables=['question', 'text']
)

parser=StrOutputParser()

url="https://jalammar.github.io/illustrated-transformer/"

loader=WebBaseLoader(url)
docs=loader.load()

chain=prompt1 | model | parser

result=chain.invoke({'question' : 'who wrote this article?',
              'text': docs[0].page_content})

print(result)