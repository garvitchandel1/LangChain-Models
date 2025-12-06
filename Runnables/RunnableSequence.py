from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()
prompt1=PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=['topic']
)

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")
model=ChatHuggingFace(llm=llm)

parser=StrOutputParser()

prompt2=PromptTemplate(
    template="Explain the following joke in short: {joke}",
    input_variables=['joke']
)

# chain1=RunnableSequence(prompt1,model,parser)
# result1=chain1.invoke({'topic':'computers'})
# print(result1)

# chain2=RunnableSequence(prompt2,model,parser)
# print(chain2.invoke({'joke': result1}))

joke_chain=RunnableSequence(prompt1,model,parser)
parallel_chain=RunnableParallel({
    'joke':RunnablePassthrough(),
    'explanation': RunnableSequence(prompt2,model,parser)
})

final_chain=RunnableSequence(joke_chain,parallel_chain)
print(final_chain.invoke({'topic':'computers'}))