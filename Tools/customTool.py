#Creating a custom tool in Langchain for demonstration

from langchain_core.tools import tool

def multiply(a,b):
    """Multiply two numbers"""
    return a*b


#add type hints
def multiply(a:int, b:int)->int:
    """Multiply two numbers"""
    return a*b

#add tool decorator
@tool
def multiply(a:int,b:int)->int:
    """Multiply two numbers"""
    return a*b

result=multiply.invoke({"a":3,"b":5})

print(result)
