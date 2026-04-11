from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain.agents.structured_output import StructuredOutputParser,ResponseSchema

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation")

model=ChatHuggingFace(llm=llm)

schema=[
    ResponseSchema(name='fact_1', description="A interesting fact about the topic"),
    ResponseSchema(name='fact_2', description="Another interesting fact about the topic"),
    ResponseSchema(name='fact_3', description="Yet another interesting fact about the topic")
]

parser=StructuredOutputParser.from_response_schemas(schema)

template=PromptTemplate(
    template='Give three facts about the {topic} \n {format_instructions}',
    input_variables=['topic'],
    partial_variables={'format_instructions' : parser.get_format_instructions()}
)

chain=template |model | parser

result=chain.invoke({'topic' :'space exploration'})

print(result)

# prompt=template.invoke({'topic' : 'space exploration'})

# result=model.invoke(prompt)

# result=parser.parse(result.content)

# print(result)
