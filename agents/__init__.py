"""
Модуль суб-агентів для мультиагентної системи.
"""
from .planner import create_planner_agent
from .research import create_research_agent
from .critic import create_critic_agent
__all__ = ["create_planner_agent", "create_research_agent", "create_critic_agent"]