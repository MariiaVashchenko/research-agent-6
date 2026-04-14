"""
Supervisor Agent — координує мультиагентну систему.
"""
from typing import Annotated
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from config import (
    OPENAI_API_KEY,
    MODEL_NAME,
    SUPERVISOR_PROMPT,
    MAX_REVISION_ROUNDS,
)
from schemas import ResearchPlan, CritiqueResult
from agents.planner import create_planner_agent, run_planner
from agents.research import create_research_agent, run_researcher
from agents.critic import create_critic_agent, run_critic
from tools import save_report
# Глобальні екземпляри суб-агентів
_planner_agent = None
_research_agent = None
_critic_agent = None
# Зберігаємо контекст для ітерацій
_current_request = ""
_revision_count = 0
def _get_planner():
    global _planner_agent
    if _planner_agent is None:
        _planner_agent = create_planner_agent()
    return _planner_agent
def _get_researcher():
    global _research_agent
    if _research_agent is None:
        _research_agent = create_research_agent()
    return _research_agent
def _get_critic():
    global _critic_agent
    if _critic_agent is None:
        _critic_agent = create_critic_agent()
    return _critic_agent
@tool
def plan(request: str) -> str:
    """
    Викликає Planner Agent для декомпозиції запиту.
    Args:
        request: Запит користувача для дослідження
    Returns:
        Структурований план дослідження
    """
    global _current_request
    _current_request = request
    print(f"\n[Supervisor → Planner]")
    print(f'🔧 plan("{request[:50]}...")')
    planner = _get_planner()
    research_plan = run_planner(planner, request)
    print(f"  📎 ResearchPlan(")
    print(f"       goal=\"{research_plan.goal}\"")
    print(f"       search_queries={research_plan.search_queries}")
    print(f"       sources_to_check={research_plan.sources_to_check}")
    print(f"       output_format=\"{research_plan.output_format}\"")
    print(f"     )")
    return f"""
План дослідження:
- Мета: {research_plan.goal}
- Запити для пошуку: {', '.join(research_plan.search_queries)}
- Джерела: {', '.join(research_plan.sources_to_check)}
- Формат звіту: {research_plan.output_format}
"""
@tool
def research(request: str) -> str:
    """
    Викликає Research Agent для виконання дослідження.
    Args:
        request: План або запит для дослідження
    Returns:
        Знахідки дослідження
    """
    global _revision_count
    _revision_count += 1
    print(f"\n[Supervisor → Researcher]  (round {_revision_count})")
    print(f'🔧 research("{request[:50]}...")')
    researcher = _get_researcher()
    findings = run_researcher(researcher, request)
    return findings
@tool
def critique(findings: str) -> str:
    """
    Викликає Critic Agent для оцінки дослідження.
    Args:
        findings: Знахідки від Research Agent
    Returns:
        Структурований результат критики
    """
    global _current_request
    print(f"\n[Supervisor → Critic]")
    print(f'🔧 critique("Findings: ... [{len(findings)} chars] ...")')
    critic = _get_critic()
    critique_result = run_critic(critic, findings, _current_request)
    print(f"  📎 CritiqueResult(")
    print(f"       verdict=\"{critique_result.verdict}\"")
    print(f"       is_fresh={critique_result.is_fresh}")
    print(f"       is_complete={critique_result.is_complete}")
    print(f"       is_well_structured={critique_result.is_well_structured}")
    print(f"       strengths={critique_result.strengths[:2]}...")
    print(f"       gaps={critique_result.gaps[:2]}...")
    print(f"     )")
    response = f"""
Результат критики:
- Вердикт: {critique_result.verdict}
- Актуальність: {"✅" if critique_result.is_fresh else "❌"}
- Повнота: {"✅" if critique_result.is_complete else "❌"}
- Структура: {"✅" if critique_result.is_well_structured else "❌"}
- Сильні сторони: {', '.join(critique_result.strengths)}
- Прогалини: {', '.join(critique_result.gaps)}
"""
    if critique_result.verdict == "REVISE" and critique_result.revision_requests:
        response += f"\nЗапити на доопрацювання: {', '.join(critique_result.revision_requests)}"
    return response
def create_supervisor_agent():
    """
    Створює Supervisor Agent з HITL для save_report.
    """
    global _revision_count
    _revision_count = 0
    llm = ChatOpenAI(
        model=MODEL_NAME,
        api_key=OPENAI_API_KEY,
        temperature=0.1,
    )
    memory = MemorySaver()
    # Інструменти Supervisor
    supervisor_tools = [plan, research, critique, save_report]
    agent = create_react_agent(
        model=llm,
        tools=supervisor_tools,
        checkpointer=memory,
        prompt=SUPERVISOR_PROMPT,
    )
    return agent
def reset_session():
    """Скидає стан сесії."""
    global _revision_count, _current_request
    _revision_count = 0
    _current_request = ""