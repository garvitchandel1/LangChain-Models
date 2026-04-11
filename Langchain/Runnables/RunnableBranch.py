from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda,RunnableBranch
from dotenv import load_dotenv

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")
model=ChatHuggingFace(llm=llm)

prompt1=PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=['topic']
)

prompt2=PromptTemplate(
    template="Summarize the following report in short: {report}",
    input_variables=['report']
)

parser=StrOutputParser()

report_chain=RunnableSequence(prompt1,model,parser)

branch_chain=RunnableBranch(
    (lambda x : len(x.split()) >500,RunnableSequence(prompt2,model,parser)),
    RunnablePassthrough()
)

final_chain=RunnableSequence(report_chain,branch_chain)

print(final_chain.invoke({'topic':'Russia vs Ukraine'}))