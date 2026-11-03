"""
Агент на LangGraph с tools: search_docs, search_tickets, check_service_status, create_ticket.
"""

from __future__ import annotations

import json
import os
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

load_dotenv()

if __package__:
    from .rag_pipeline import MetrikaRAG
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.rag_pipeline import MetrikaRAG

DOCS_DIR = Path(os.getenv('METRIKA_DOCS_PATH', str(Path(__file__).resolve().parents[1] / 'data/docs')))

TICKETS: list[dict[str, Any]] = [
    {
        'id': 'TICK-1001',
        'title': 'Нет данных в отчётах после установки счётчика',
        'status': 'open',
        'component': 'collection',
        'summary': 'Клиент установил код вчера, отчёты пустые.',
    },
    {
        'id': 'TICK-1002',
        'title': 'Вебвизор не записывает визиты',
        'status': 'open',
        'component': 'webvisor',
        'summary': 'Несколько клиентов за час: вебвизор пустой.',
    },
    {
        'id': 'TICK-1003',
        'title': 'Цели не срабатывают на кнопку',
        'status': 'resolved',
        'component': 'goals',
        'summary': 'Решено: неверный селектор CSS. Проверка _ym_debug=2.',
    },
    {
        'id': 'TICK-1004',
        'title': 'Расхождение с Директом по конверсиям',
        'status': 'open',
        'component': 'reports',
        'summary': 'Разная атрибуция и окна конверсии.',
    },
    {
        'id': 'TICK-1005',
        'title': 'Экспорт отчёта падает по таймауту',
        'status': 'open',
        'component': 'export',
        'summary': 'Массовые жалобы на экспорт за последний час.',
    },
]

COMPONENTS: dict[str, dict[str, str]] = {
    'collection': {'status': 'operational', 'detail': 'Сбор хитов штатно.'},
    'webvisor': {'status': 'degraded', 'detail': 'Пустые записи Вебвизора в части регионов.'},
    'goals': {'status': 'operational', 'detail': 'Цели в норме.'},
    'reports': {'status': 'operational', 'detail': 'Отчёты штатно.'},
    'export': {'status': 'down', 'detail': 'Экспорт недоступен: инцидент.'},
    'api': {'status': 'operational', 'detail': 'API в пределах SLO.'},
}

_CREATED: list[dict[str, Any]] = []


@lru_cache(maxsize=1)
def _get_rag(docs_dir: Path) -> MetrikaRAG:
    """Индексирует snapshot один раз на процесс для выбранного каталога."""
    return MetrikaRAG.index_docs(docs_dir)


@tool
def search_docs(query: str, top_k: int = 3) -> str:
    """
    Ищет в справке Метрики (snapshot).
    когда вызывать: how-to по установке счётчика, коду, целям, Вебвизору.
    когда НЕ вызывать: статус сервиса, поиск тикетов, создание тикета.
    """
    retrieved_chunks = _get_rag(DOCS_DIR).retrieve(query, top_k=top_k)
    return json.dumps(
        {'results': [
            {'path': chunk['path'], 'title': chunk['title'], 'excerpt': chunk['text'][:1000]}
            for chunk in retrieved_chunks
        ]},
        ensure_ascii=False,
    )


@tool
def search_tickets(
    query: str,
    status: Literal['open', 'resolved', 'any'] = 'open',
) -> str:
    """
    Ищет до пяти похожих тикетов, фильтруя по open/resolved/any.
    когда вызывать: чтобы узнать заведены ли похожие тикеты и их количество,
    когда не вызывать: для создания тикета или проверки статуса сервиса:
    для статуса сервиса использовать check_service_status, для создания тикета — create_ticket.
    Возвращает JSON с query, status, results (тикеты с match_score).
    """

    all_tickets = TICKETS + _CREATED

    normalized_query = query.lower().replace('ё', 'е').replace(',', ' ').split()
    current_query = {word for word in normalized_query if len(word) > 2}

    current_results = []
    for ticket in all_tickets:
        if status != 'any' and ticket['status'] != status:
            continue

        ticket_text = (
            f"{ticket['title']} {ticket['summary']} {ticket['component']}"
        ).lower().replace('ё', 'е')

        match_score = sum(word in ticket_text for word in current_query)

        if match_score > 0:
            current_results.append({**ticket, 'match_score': match_score})

    current_results.sort(key=lambda ticket: ticket['match_score'], reverse=True)

    return json.dumps(
        {
            'query': query,
            'status': status,
            'results': current_results[:5],
        },
        ensure_ascii=False
    )

@tool
def check_service_status(component: str) -> str:
    """
    проверяет статус компонента: collection|webvisor|goals|reports|export|api
    когда вызывать: подозрение на массовый сбой / инцидент. похожие тикеты ищет search_tickets.
    когда не вызывать: поиск похожих тикето (search_tickets) или создание тикета без проверки статуса.
    Возвращает JSON с component, status, detail либо error и allowed.
    """

    normalized_component_name = component.lower().strip()

    if normalized_component_name not in COMPONENTS:
        return json.dumps(
            {
                'error': 'unknown_component',
                'allowed': sorted(COMPONENTS),
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            'component': normalized_component_name,
            **COMPONENTS[normalized_component_name],
        },
        ensure_ascii=False
    )

def create_ticket_id() -> str:
    return f'TICK-{uuid.uuid4().hex[:6].upper()}'

@tool
def create_ticket(title: str, component: str, details: str) -> str:
    """
    Создаёт открытый тикет, если требуется эскалация.
    сначала проверить уже имеющиеся тикеты через search_tickets
    когда вызывать: нужно создать тикет, которого еще нет в базе.
    когда не вызывать: такой же или похожий тикет уже есть (search_tickets).

    Возвращает JSON с created либо error. Записывает только в память процесса;
    Повторный вызов создаёт отдельный тикет.
    """

    normalized_component = component.lower().strip()
    if normalized_component not in COMPONENTS:
        return json.dumps(
            {'error': 'unknown_component', 'allowed': sorted(COMPONENTS)},
            ensure_ascii=False,
        )
    if not title.strip() or not details.strip():
        return json.dumps({'error': 'empty_title_or_details'}, ensure_ascii=False)

    new_ticket = {
        'id': create_ticket_id(),
        'title': title.strip(),
        'status': 'open',
        'component': normalized_component,
        'summary': details.strip(),
    }

    _CREATED.append(new_ticket)

    return json.dumps({'created': new_ticket}, ensure_ascii=False)

ALL_TOOLS = [search_docs, search_tickets, check_service_status, create_ticket]

SYSTEM_PROMPT = """
Ты — агент L1-поддержки Яндекс Метрики.
Работай Thought → Action → Observation.
Сначала используй инструмент, потом формируй ответ клиенту.

How-to про установку/код/цели/Вебвизор — сначала search_docs по справке.
Массовый сбой, таймауты, «у всех», «уже час» — check_service_status и/или search_tickets.
Если status=down/degraded либо найдено много открытых тикетов, не обвиняй сразу настройки клиента.
create_ticket — используй только тогда, когда готового решения нет и действительно требуется эскалация.

Корпус документации учебный. Отвечай кратко по-русски после Observation.
"""


def build_llm() -> ChatOpenAI:
    """Создает LLM client для агента."""
    api_key = os.getenv('LLM_API_KEY', '')
    base_url = os.getenv('LLM_BASE_URL', 'https://api.eliza.yandex.net/raw/openrouter/v1')
    model = os.getenv('LLM_MODEL', 'openai/gpt-oss-20b')

    if not api_key or 'ваш_' in api_key:
        raise RuntimeError('Задайте LLM_API_KEY')

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=0,
        max_tokens=1500,
    )


def build_agent(llm=None):
    """Создает ReAct агента с 4 tools."""
    return create_react_agent(
        model=llm if llm is not None else build_llm(),
        tools=ALL_TOOLS,
        prompt=SYSTEM_PROMPT,
    )


def extract_trace(messages) -> list[dict]:
    """Преобразует tool_calls и ToolMessage в события action/observation."""
    trace = []

    for message in messages:
        tool_calls = getattr(message, "tool_calls", None)

        if tool_calls:
            for tool_call in tool_calls:
                trace.append(
                    {
                        'event': 'action',
                        'tool': tool_call.get('name'),
                        'args': tool_call.get('args'),
                        'id': tool_call.get('id'),
                    }
                )

        if isinstance(message, ToolMessage):
            trace.append(
                {
                    "event": "observation",
                    "tool": message.name,
                    "content": str(message.content),
                }
            )

    return trace

def run_agent(question: str, agent=None) -> dict:
    """Запускает ReAct-граф и возвращает ответ, сообщения и trace."""
    agent = agent if agent is not None else build_agent()
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    final_text = ''
    messages = result.get('messages') or []
    trace = extract_trace(messages)

    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            final_text = message.text
            break

    return {
        'answer': final_text,
        'messages': messages,
        'trace': trace,
    }

if __name__ == '__main__':
    import sys

    q = ' '.join(sys.argv[1:]) or 'Куда поставить код счётчика Яндекс Метрики?'
    out = run_agent(q)
    print(out['answer'])
    print('--- TRACE ---')
    print(json.dumps(out['trace'], ensure_ascii=False, indent=2))
