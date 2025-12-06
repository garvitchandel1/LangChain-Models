from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")

model=ChatHuggingFace(llm=llm)

parser=JsonOutputParser()
template=PromptTemplate(
    template="Give me the name, age and city of a fictional person \n {format_instructions}",
    input_variables=[],
    partial_variables={"format_instructions" : parser.get_format_instructions()}
)

Chain=template | model | parser

result=Chain.invoke({})
print(result)