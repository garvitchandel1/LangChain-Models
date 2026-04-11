#This code uses Langchain to perform sentiment analysis on reviews using a model which supports with_structured_output and TypedDict.
#Great stuff actually.

from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from typing import TypedDict,Annotated,Optional,Literal

load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp")
model=ChatHuggingFace(llm=llm)

class Review(TypedDict):
    key_themes: Annotated[list[str],"Write doen all the key themes discusssed in the review"]
    summary: Annotated[str,"A breif summary of the review"]
    sentiment: Annotated[Literal["pos","neg"],"return sentiment of the review, either positive, negative, or neutral"]
    Pros:Annotated[Optional[list[str]],"Write down all the pros in the list"]
    Cons:Annotated[Optional[list[str]],"Write down all the cons in the list"]

structured_model=model.with_structured_output(Review)
with open('Review_sentiment_analysis.txt') as f:
    Review_text=f.read()
result=structured_model.invoke(Review_text)

print(result)
print(type(result))
print(result['sentiment'])
