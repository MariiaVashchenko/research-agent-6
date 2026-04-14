"""
Critic Agent — оцінює якість дослідження.
"""
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from config import OPENAI_API_KEY, MODEL_NAME, CRITIC_PROMPT
from schemas import CritiqueResult
from tools import web_search, read_url, knowledge_search
def create_critic_agent():
    """
    Створює Critic Agent з можливістю верифікації.
    """
    llm = ChatOpenAI(
        model=MODEL_NAME,
        api_key=OPENAI_API_KEY,
        temperature=0.1,
    )
    agent = create_react_agent(
        model=llm,
        tools=[web_search, read_url, knowledge_search],
        prompt=CRITIC_PROMPT,
    )
    return agent
def run_critic(agent, findings: str, original_request: str) -> CritiqueResult:
    """
    Запускає Critic Agent і повертає структурований результат.
    """
    critique_request = f"""
Оригінальний запит користувача: {original_request}
Знахідки дослідження:
{findings}
Оціни це дослідження за трьома вимірами: freshness, completeness, structure.
Зроби верифікаційні пошуки за потреби.
"""
    result = agent.invoke({"messages": [("user", critique_request)]})
    last_message = result["messages"][-1].content
    # Парсимо у структурований формат
    llm = ChatOpenAI(
        model=MODEL_NAME,
        api_key=OPENAI_API_KEY,
        temperature=0,
    )
    structured_llm = llm.with_structured_output(CritiqueResult)
    critique = structured_llm.invoke(
        f"Витягни результат критики з цього тексту:\n\n{last_message}"
    )
    return critique