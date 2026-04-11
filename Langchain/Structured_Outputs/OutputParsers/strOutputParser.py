from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")

model=ChatHuggingFace(llm=llm)

template1=PromptTemplate(
    template='write a detailed report on {topic}',
    input_variables=['topic']
)

template2=PromptTemplate(
    template='write a five line summary on the following text ./n {text}',
    input_variables=['text']
)


prompt1=template1.invoke({'topic' : 'black hole'})

result=model.invoke(prompt1)

prompt2=template2.invoke({'text' :result.content})

parser=StrOutputParser()

#parsers help with creating chains. And they can be used on all the models.
chain=template1 | model | parser | template2 | model | parser

result=chain.invoke({'topic':'artificial intelligence'})

with open ("test.txt",'w') as f:
    f.write(result)
