from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")

model=ChatHuggingFace(llm=llm)

class Person(BaseModel):
    name : str=Field(description="The name of the person")
    age : int=Field(description="The age of the person")
    city : str=Field(description="The city where the person lives")

parser=PydanticOutputParser(pydantic_object=Person)

template=PromptTemplate(
    template='Generate the name, age, and city of a fictional {place} person \n  {format_instructions}',
    input_variables=['place'],
    partial_variables={'format_instructions' : parser.get_format_instructions()}
)

chain=template|model|parser
final_result=chain.invoke({'place' : 'sri lankan'})
print(final_result)

# prompt=template.invoke({'place' : 'indian'})
# print(prompt)

# result=model.invoke(prompt)
# final_result=parser.parse(result.content)

# print(final_result)