import requests
import os
import json
from langchain_core.tools import tool
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.messages import AIMessage,HumanMessage,SystemMessage
load_dotenv()
from langchain_groq import ChatGroq
#creating tools
from langchain_core.tools import InjectedToolArg
from typing import Annotated
@tool
def get_conversion_factor(base_currency: str, target_currency:str)->float:
    """
    This function fetches the currency conversion factor from an api between the base currency and the target currency
    """
    url = f"https://v6.exchangerate-api.com/v6/f8ad42f61305618dabf7e648/pair/{base_currency}/{target_currency}"

    response=requests.get(url)
    return response.json()

@tool
def convert(base_currency_value:int,conversion_rate:Annotated[float,InjectedToolArg])->float:
    """
    given a currency conversion rate this function calculates the target currency value from a given currency value
    """

    return base_currency_value*conversion_rate


#result=get_conversion_factor.invoke({"base_currency":"USD","target_currency":"INR"})

#tool Binding
model = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.environ["GROQ_API_KEY"],
)

model_with_tools=model.bind_tools([get_conversion_factor,convert])

messages=[HumanMessage('What is the conversion factor between USD and INR and based on that, conver 10 USD to INR')]

ai_message=model_with_tools.invoke(messages)

for tool_call in ai_message.tool_calls:
    #execute the first tool and get the value of the conversion rate
    if tool_call['name']=='get_conversion_factor':
        tool_message1=get_conversion_factor.invoke(tool_call)
        conversion_rate=json.loads(tool_message1.content)['conversion_rate']
        messages.append(tool_message1)
     #execute the second tool 
    if tool_call['name']=='convert':
        #fetch the current argument
        tool_call['args']['conversion_rate']=conversion_rate
        tool_message2=convert.invoke(tool_call)
        messages.append(tool_message2)

print(model_with_tools.invoke(messages).content)