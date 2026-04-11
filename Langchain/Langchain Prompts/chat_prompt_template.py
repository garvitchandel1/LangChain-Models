from langchain_core.prompts import ChatPromptTemplate

chat_template=ChatPromptTemplate([
    ('system',"You are a {domain} expert who answers in a very concise but accurate manner."),
    ('human',"Explain in simple terms, what is {topic} ?")]
)

prompt=chat_template.invoke({'domain':'cricket','topic' :'LBW'})

print(prompt)