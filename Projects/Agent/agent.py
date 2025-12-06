from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain_community.tools import DuckDuckGoSearchRun
load_dotenv()

llm=HuggingFaceEndpoint(repo_id="deepseek-ai/DeepSeek-V3.2-Exp",task="text-generation" )
model=ChatHuggingFace(llm=llm)

search_tool=DuckDuckGoSearchRun()

from langchain.agents import create_agent
from langchain_classic import hub

#prompt=hub.pull("hwchase17/react") #react->reasoning+action

agent=create_agent(
    model=model,
    tools=[search_tool],
    system_prompt="You are a helpful agent that can use tools to answer user queries. Use the DuckDuckGoSearchRun tool to search the web for relevant information when needed.",
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "3 ways to reach goa from delhi?"}]}
)
answer = result["messages"][-1].content
print("Final Answer:\n", answer)
