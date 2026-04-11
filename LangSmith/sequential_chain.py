from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

os.environ['LANGSMITH_WORKSPACE_ID']="langsmith-learning"
load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)


llm=HuggingFaceEndpoint(repo_id="meta-llama/Meta-Llama-3.1-8B-Instruct",task="text-generation")

model=ChatHuggingFace(llm=llm)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

config={
    'run_name':'Report and Summary Generation',
    'tags':['llm app','report generation','summary generation'],
    'meatadata' : {'project': 'LangSmith Learning'}
}

result = chain.invoke({'topic': 'Unemployment in India'}, config=config)

print(result)