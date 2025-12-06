#This code uses Langchain to perform sentiment analysis on reviews using a model which supports with_structured_output and Pydantic.
#from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint (huggingface does not support pydantic)
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict,Annotated,Optional,Literal
from pydantic import BaseModel,Field

load_dotenv()


model = ChatOpenAI(model="gpt-4o-mini") 

class Review(BaseModel):
    key_themes: list[str]=Field(description="Write down all the key themes discusssed in the review")
    summary: str=Field(description="A breif summary of the review")
    sentiment: Literal["pos","neg"]=Field(description="return sentiment of the review, either positive, negative")
    Pros: Optional[list[str]]=Field(default=None,description="Write down all the pros in the list")
    Cons: Optional[list[str]]=Field(default=None,description="Write down all the cons in the list")
    name: Optional[str]=Field(default=None,description="Name of the reviewer")

structured_model=model.with_structured_output(Review)
with open('Review_sentiment_analysis.txt') as f:
    Review_text=f.read()
result=structured_model.invoke(Review_text)

print(result)
