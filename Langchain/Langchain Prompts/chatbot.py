from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_core.messages import AIMessage,HumanMessage,SystemMessage
from dotenv import load_dotenv
load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="chat-completion" )
model=ChatHuggingFace(llm=llm)

chat_history=[
    SystemMessage(content="You are a helpful assistant who answers in a very concise but accurate manner.")
]
while True:
    user_input=input("You :")
    chat_history.append(HumanMessage(content=user_input))
    if user_input.lower() in ['exit','quit']:
        break
    result=model.invoke(chat_history)
    chat_history.append(AIMessage(content=result.content))
    print("AI :",result.content)
print(chat_history)