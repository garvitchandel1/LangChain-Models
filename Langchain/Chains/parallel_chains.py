from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

load_dotenv()

llm1=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")
model1=ChatHuggingFace(llm=llm1)

llm2=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")
model2=ChatHuggingFace(llm=llm2)

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text : {text}",
    input_variables=['text']
)

prompt2=PromptTemplate(
    template= "Generate 5 short question and answers from the following text :{text}",
    input_variables=['text']
)

prompt3=PromptTemplate(
    template='Merge the provided notes and quiz into a single comprehensive summary:\n\nNotes:\n{notes}\n\nQuiz:\n{quiz}',
    input_variables=['notes','quiz']
)

parser=StrOutputParser()

parallel_chain=RunnableParallel({
    'notes': prompt1 |model1|parser,
    'quiz': prompt2 |model2|parser

})

merge_chain=prompt3 |model1|parser 
chain = parallel_chain | merge_chain

with open('text.txt','r',encoding='utf-8') as f:
    text=f.read()
result=chain.invoke({'text':text})

print(result)
print(chain.get_graph().print_ascii())