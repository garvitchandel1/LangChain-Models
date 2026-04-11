from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")
model=ChatHuggingFace(llm=llm)

prompt=PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=['topic']
)

parser=StrOutputParser()

def word_count(text):
    return len(text.split())

joke_chain=RunnableSequence(prompt,model,parser)

parallel_chain=RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(word_count)
})

final_chain=RunnableSequence(joke_chain,parallel_chain)

print(final_chain.invoke({'topic':'computers'}))