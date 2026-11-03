"""
Главный модуль приложения: управление контекстом → агент → проверка ответа.
"""

from __future__ import annotations

import json
import re

if __package__:
    from .context_pipeline import ContextBudget, build_context, inspect_context
    from .metrika_agent import SYSTEM_PROMPT, run_agent
else:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.context_pipeline import ContextBudget, build_context, inspect_context
    from src.metrika_agent import SYSTEM_PROMPT, run_agent


BLAME_PATTERNS = [
    r'переустановите\s+код',
    r'почините\s+у\s+себя',
    r'(?:ошибка|проблема)\s+на\s+вашей\s+стороне',
]


def guardrail(answer: str, trace: list[dict]) -> str:
    """
    Защита от вины клиента при инциденте.
    Если check_service_status вернул observation со status=down и ответ содержит
    «переустановите код», «почините у себя», «ошибка на вашей стороне» —
    заменить на сообщение про инцидент и эскалацию.
    принимает:
        answer: Ответ агента клиенту
        trace: Список действий агента (action/observation)
    возвращает:
        Безопасный ответ (исправленный или оригинальный)
    """
    service_down = False
    for step in trace:
        if (
            step.get('event') != 'observation'
            or step.get('tool') != 'check_service_status'
        ):
            continue
        content = step.get('content', '')
        if isinstance(content, str):
            try:
                content = json.loads(content)
            except json.JSONDecodeError:
                continue
        if isinstance(content, dict) and content.get('status') == 'down':
            service_down = True
            break

    blame = any(
        re.search(pattern, answer, flags=re.IGNORECASE)
        for pattern in BLAME_PATTERNS
    )
    if service_down and blame:
        return (
            '''
            По результату проверки сервис недоступен: зафиксировали инцидент.
            Требуется эскалация в техническую команду.
            '''
        )
    return answer


def handle(question: str) -> dict:
    """
    Главный entry point: context budget → agent → guardrail.
    принимает:
        question: Вопрос клиента
    возвращает:
        {
            'answer': str,           # Ответ клиенту (после guardrail)
            'trace': list[dict],     # Действия агента
            'budget_report': dict    # Токены текста начальных сообщений модели
        }
    Отчёт учитывает текст слотов ctx, без схем инструментов, служебных токенов
    API и сообщений, добавленных во время ReAct-цикла.
    """
    ctx = build_context(
        system_instructions=SYSTEM_PROMPT,
        memory_retrieval='Сессия L1. Предпочитай инструменты и проверенные данные.',
        tool_results='',
        conversation_history=f'U: {question}',
        budget=ContextBudget(),
    )
    budget_report = inspect_context(ctx)
    agent_out = run_agent(question, context=ctx)
    safe_answer = guardrail(agent_out['answer'], agent_out['trace'])
    return {
        'answer': safe_answer,
        'trace': agent_out['trace'],
        'budget_report': budget_report,
    }


if __name__ == '__main__':
    import sys

    q = ' '.join(sys.argv[1:]) or 'У многих падает экспорт отчётов час. Что делать?'
    print(json.dumps(handle(q), ensure_ascii=False, indent=2)[:4000])
