"""
Planner Agent — декомпозує запит у структурований план.
"""
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from config import OPENAI_API_KEY, MODEL_NAME, PLANNER_PROMPT
from schemas import ResearchPlan
from tools import web_search, knowledge_search
def create_planner_agent():
    """
    Створює Planner Agent зі структурованим виводом.
    """
    llm = ChatOpenAI(
        model=MODEL_NAME,
        api_key=OPENAI_API_KEY,
        temperature=0.1,
    )
    # Створюємо агента з інструментами
    agent = create_react_agent(
        model=llm,
        tools=[web_search, knowledge_search],
        prompt=PLANNER_PROMPT,
    )
    return agent
def run_planner(agent, request: str) -> ResearchPlan:
    """
    Запускає Planner і парсить результат у ResearchPlan.
    """
    result = agent.invoke({"messages": [("user", request)]})
    last_message = result["messages"][-1].content
    # Парсимо структурований вивід
    # LLM має повернути JSON-подібну структуру
    llm = ChatOpenAI(
        model=MODEL_NAME,
        api_key=OPENAI_API_KEY,
        temperature=0,
    )
    # Використовуємо structured output для парсингу
    structured_llm = llm.with_structured_output(ResearchPlan)
    plan = structured_llm.invoke(
        f"Витягни план дослідження з цього тексту:\n\n{last_message}"
    )
    return plan