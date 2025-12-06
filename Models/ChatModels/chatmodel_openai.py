from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model=ChatOpenAI(model='gpt-4',temperature=0)

#temperature is for creativity. 0 means less creative and more accurate.

result=model.invoke("What is the capital of India?")
print(result.content)



