"""
Інструменти для мультиагентної системи.
"""
import os
from langchain_core.tools import tool
from ddgs import DDGS
import trafilatura
from config import OUTPUT_DIR, MAX_PAGE_CONTENT_LENGTH, MAX_SEARCH_RESULTS
from retriever import search_knowledge_base
@tool
def knowledge_search(query: str) -> str:
    """
    Пошук у локальній базі знань.
    Використовуй для питань про завантажені документи (PDF, TXT, MD).
    Args:
        query: Пошуковий запит
    Returns:
        Знайдені фрагменти документів з джерелами
    """
    try:
        result = search_knowledge_base(query)
        return result
    except Exception as e:
        return f"Помилка пошуку в базі знань: {e}"
@tool
def web_search(query: str) -> str:
    """
    Пошук в інтернеті через DuckDuckGo.
    Args:
        query: Пошуковий запит
    Returns:
        Список результатів пошуку
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=MAX_SEARCH_RESULTS))
            if not results:
                return "Нічого не знайдено."
            formatted = []
            for i, r in enumerate(results, 1):
                formatted.append(
                    f"[{i}] {r.get('title', 'Без заголовка')}\n"
                    f"    URL: {r.get('href', 'N/A')}\n"
                    f"    {r.get('body', 'Без опису')}"
                )
            return "\n\n".join(formatted)
    except Exception as e:
        return f"Помилка пошуку: {e}"
@tool
def read_url(url: str) -> str:
    """
    Отримує повний текст веб-сторінки за URL.
    Args:
        url: Адреса веб-сторінки
    Returns:
        Текстовий вміст сторінки
    """
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return f"Не вдалося завантажити: {url}"
        text = trafilatura.extract(downloaded)
        if not text:
            return "Не вдалося витягти текст."
        if len(text) > MAX_PAGE_CONTENT_LENGTH:
            text = text[:MAX_PAGE_CONTENT_LENGTH] + "\n\n[... обрізано ...]"
        return text
    except Exception as e:
        return f"Помилка: {e}"
@tool
def save_report(filename: str, content: str) -> str:
    """
    Зберігає Markdown-звіт у файл.
    ПОТРЕБУЄ ПІДТВЕРДЖЕННЯ КОРИСТУВАЧА.
    Args:
        filename: Назва файлу (наприклад, 'report.md')
        content: Текст звіту у Markdown
    Returns:
        Підтвердження збереження
    """
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        if not filename.endswith('.md'):
            filename += '.md'
        filepath = os.path.join(OUTPUT_DIR, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return f"✅ Звіт збережено: {filepath}"
    except Exception as e:
        return f"Помилка збереження: {e}"
# Експорт інструментів
all_tools = [knowledge_search, web_search, read_url, save_report]