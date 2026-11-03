"""Проверки ReAct-цикла с настоящими tools и локальными ответами модели."""
import json

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.metrika_agent import build_agent, extract_trace, run_agent, search_docs


class FakeToolChatModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def test_search_docs_returns_sources():
    out = json.loads(search_docs.invoke({'query': 'Куда поставить код счётчика?', 'top_k': 2}))
    assert len(out['results']) == 2
    assert all(set(hit) == {'path', 'title', 'excerpt'} for hit in out['results'])
    assert all(hit['path'].startswith('ru/') and hit['excerpt'] for hit in out['results'])


def test_trace_preserves_calls_and_observations():
    content = json.dumps({'text': 'x' * 1500})
    messages = [
        HumanMessage(content='Вопрос'),
        AIMessage(content='', tool_calls=[
            {'name': 'search_docs', 'args': {'query': 'Вебвизор'}, 'id': 'call-1'},
            {'name': 'check_service_status', 'args': {'component': 'export'}, 'id': 'call-2'},
        ]),
        ToolMessage(content=content, name='search_docs', tool_call_id='call-1'),
        AIMessage(content='Ответ'),
    ]
    trace = extract_trace(messages)
    assert [step['event'] for step in trace] == ['action', 'action', 'observation']
    assert trace[0]['args'] == {'query': 'Вебвизор'}
    assert trace[1]['id'] == 'call-2'
    assert trace[2]['content'] == content


def test_react_tool_cycle():
    llm = FakeToolChatModel(responses=[
        AIMessage(content='', tool_calls=[
            {'name': 'check_service_status', 'args': {'component': 'export'}, 'id': 'call-1'},
        ]),
        AIMessage(content='Экспорт недоступен: инцидент.'),
    ])
    out = run_agent('Падает экспорт', agent=build_agent(llm=llm))
    assert out['answer'] == 'Экспорт недоступен: инцидент.'
    assert [step['event'] for step in out['trace']] == ['action', 'observation']
    assert json.loads(out['trace'][1]['content'])['status'] == 'down'
    assert out['messages'][-1].content == out['answer']
