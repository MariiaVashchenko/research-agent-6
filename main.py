"""
Entry point для мультиагентної дослідницької системи з HITL.
"""
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langgraph.types import Command
from supervisor import create_supervisor_agent, reset_session
from retriever import get_retriever
def format_tool_call(tool_call: dict) -> str:
    """Форматує виклик інструменту."""
    name = tool_call.get("name", "unknown")
    args = tool_call.get("args", {})
    formatted_args = []
    for key, value in args.items():
        if isinstance(value, str) and len(value) > 50:
            value = value[:50] + "..."
        formatted_args.append(f'{key}="{value}"')
    return f"{name}({', '.join(formatted_args)})"
def handle_hitl_interrupt(pending_tool_call: dict, thread_id: str, agent) -> str:
    """
    Обробляє HITL interrupt для save_report.
    Повертає результат виконання після рішення користувача.
    """
    args = pending_tool_call.get("args", {})
    filename = args.get("filename", "report.md")
    content = args.get("content", "")
    # Показуємо превʼю
    print("\n" + "=" * 60)
    print("⏸️  ACTION REQUIRES APPROVAL")
    print("=" * 60)
    print(f"  Tool:  save_report")
    print(f'  Args:  {{"filename": "{filename}", "content": "..."}}')
    print("\n📄 Превʼю звіту:")
    print("-" * 40)
    # Показуємо перші 500 символів
    preview = content[:500] + "..." if len(content) > 500 else content
    print(preview)
    print("-" * 40)
    while True:
        decision = input("\n👉 approve / edit / reject: ").strip().lower()
        if decision == "approve":
            # Продовжуємо з оригінальним викликом
            result = agent.invoke(
                Command(resume={"action": "approve"}),
                config={"configurable": {"thread_id": thread_id}},
            )
            print("\n✅ Approved!")
            return result
        elif decision == "edit":
            feedback = input("✏️  Your feedback: ").strip()
            # Повертаємо з фідбеком для переробки
            result = agent.invoke(
                Command(resume={"action": "edit", "feedback": feedback}),
                config={"configurable": {"thread_id": thread_id}},
            )
            # Може бути новий interrupt
            return result
        elif decision == "reject":
            reason = input("❌ Reason (optional): ").strip()
            result = agent.invoke(
                Command(resume={"action": "reject", "reason": reason}),
                config={"configurable": {"thread_id": thread_id}},
            )
            print("\n❌ Rejected.")
            return result
        else:
            print("⚠️  Введіть: approve, edit, або reject")
def run_supervisor_with_hitl(agent, user_input: str, thread_id: str) -> str:
    """
    Запускає Supervisor зі стрімінгом та HITL.
    """
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 100,
    }
    print("\n" + "─" * 50)
    final_response = None
    # Стрімимо та збираємо результат одночасно
    for event in agent.stream(
        {"messages": [("user", user_input)]},
        config=config,
        stream_mode="values",
    ):
        messages = event.get("messages", [])
        if not messages:
            continue
        last_msg = messages[-1]
        # AI message з tool calls
        if isinstance(last_msg, AIMessage):
            if last_msg.tool_calls:
                for tc in last_msg.tool_calls:
                    tool_name = tc.get("name", "")
                    print(f"🔧 {format_tool_call(tc)}")
                    # HITL для save_report
                    if tool_name == "save_report":

                        pass
            else:
                # Фінальна відповідь без tool calls
                if last_msg.content:
                    final_response = last_msg.content
        # Результат tool
        elif isinstance(last_msg, ToolMessage):
            content = last_msg.content
            if len(content) > 150:
                content = content[:150] + "..."
            print(f"📎 {content}\n")
    return final_response or "Агент не повернув відповідь."
def main():
    print("=" * 60)
    print("🔬 Мультиагентна дослідницька система")
    print("=" * 60)
    print("\nАрхітектура: Supervisor → Planner → Researcher → Critic")
    print()
    print("Можливості:")
    print("  📋 Planner — декомпозує запит у план")
    print("  🔍 Researcher — виконує дослідження")
    print("  🎯 Critic — оцінює та верифікує")
    print("  💾 Supervisor — координує та зберігає звіт")
    print()
    print("Команди:")
    print("  'exit' — вийти")
    print("  'new'  — нова сесія")
    print("  'status' — стан бази знань")
    print("=" * 60)
    # Ініціалізація
    try:
        agent = create_supervisor_agent()
        print("\n✅ Supervisor готовий!")
        # Перевірка бази знань
        retriever = get_retriever()
        if retriever.load_indices():
            print(f"✅ База знань: {len(retriever.chunks)} чанків")
        else:
            print("⚠️  База знань порожня. Запустіть: python ingest.py")
        print()
    except Exception as e:
        print(f"❌ Помилка ініціалізації: {e}")
        return
    session_id = "session_1"
    session_counter = 1
    while True:
        try:
            user_input = input("📝 Ти: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "вихід"]:
                print("\n👋 До побачення!")
                break
            if user_input.lower() in ["new", "нова"]:
                session_counter += 1
                session_id = f"session_{session_counter}"
                reset_session()
                agent = create_supervisor_agent()
                print("🔄 Нова сесія.\n")
                continue
            if user_input.lower() == "status":
                retriever = get_retriever()
                if retriever._loaded:
                    print(f"📊 База знань: {len(retriever.chunks)} чанків")
                else:
                    print("📊 База знань не завантажена")
                continue
            print("\n🤖 Supervisor координує команду...")
            response = run_supervisor_with_hitl(agent, user_input, session_id)
            print("\n" + "─" * 50)
            print("🤖 Фінальна відповідь:")
            print("─" * 50)
            print(response)
            print("─" * 50 + "\n")
        except KeyboardInterrupt:
            print("\n\n👋 До побачення!")
            break
        except Exception as e:
            print(f"\n❌ Помилка: {e}\n")
            import traceback
            traceback.print_exc()
if __name__ == "__main__":
    main()