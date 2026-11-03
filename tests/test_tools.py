"""Прямые проверки инструментов без запуска LLM."""
import json

from src import metrika_agent as agent


def test_ticket_search_filters_and_sorts():
    results = json.loads(agent.search_tickets.invoke({'query': 'экспорт таймаут', 'status': 'open'}))['results']
    assert results[0]['id'] == 'TICK-1005'
    assert all(ticket['status'] == 'open' for ticket in results)
    assert [ticket['match_score'] for ticket in results] == sorted(
        [ticket['match_score'] for ticket in results], reverse=True,
    )
    resolved = json.loads(agent.search_tickets.invoke({'query': 'цели', 'status': 'resolved'}))['results']
    assert [ticket['id'] for ticket in resolved] == ['TICK-1003']
    assert json.loads(agent.search_tickets.invoke({'query': ''}))['results'] == []


def test_component_statuses():
    for component, expected in agent.COMPONENTS.items():
        assert json.loads(agent.check_service_status.invoke({'component': component.upper()})) == {
            'component': component, **expected,
        }
    unknown = json.loads(agent.check_service_status.invoke({'component': 'missing'}))
    assert unknown['error'] == 'unknown_component'
    assert unknown['allowed'] == sorted(agent.COMPONENTS)


def test_create_ticket_becomes_searchable(monkeypatch):
    monkeypatch.setattr(agent, '_CREATED', [])
    args = {'title': ' Новый сбой ', 'component': ' EXPORT ', 'details': ' Уникальная диагностика '}
    first = json.loads(agent.create_ticket.invoke(args))['created']
    second = json.loads(agent.create_ticket.invoke(args))['created']
    assert first['id'] != second['id']
    assert first['status'] == 'open'
    assert first['component'] == 'export'
    assert first['summary'] == 'Уникальная диагностика'
    results = json.loads(agent.search_tickets.invoke({'query': 'диагностика', 'status': 'any'}))['results']
    assert {ticket['id'] for ticket in results} == {first['id'], second['id']}


def test_invalid_creation_does_not_change_state(monkeypatch):
    monkeypatch.setattr(agent, '_CREATED', [])
    for args in (
        {'title': 'Сбой', 'component': 'missing', 'details': 'Описание'},
        {'title': ' ', 'component': 'export', 'details': 'Описание'},
        {'title': 'Сбой', 'component': 'export', 'details': ' '},
    ):
        assert 'error' in json.loads(agent.create_ticket.invoke(args))
    assert agent._CREATED == []
