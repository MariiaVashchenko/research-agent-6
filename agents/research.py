"""
Research Agent — виконує дослідження згідно з планом.
"""
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from config import OPENAI_API_KEY, MODEL_NAME, RESEARCHER_PROMPT
from tools import web_search, read_url, knowledge_search
def create_research_agent():
    """
    Створює Research Agent з RAG-можливостями.
    """
    llm = ChatOpenAI(
        model=MODEL_NAME,
        api_key=OPENAI_API_KEY,
        temperature=0.1,
    )
    agent = create_react_agent(
        model=llm,
        tools=[web_search, read_url, knowledge_search],
        prompt=RESEARCHER_PROMPT,
    )
    return agent
def run_researcher(agent, request: str) -> str:
    """
    Запускає Research Agent і повертає знахідки.
    """
    result = agent.invoke({"messages": [("user", request)]})
    return result["messages"][-1].content