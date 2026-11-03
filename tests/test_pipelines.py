"""Локальные проверки переноса практик 01/02, без запросов к LLM."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import rag_pipeline
from src.context_pipeline import (
    COMPONENT_ORDER, ContextBudget, build_context, clip, count_tokens,
    inspect_context, trim_to_budget,
)
from src.rag_pipeline import MetrikaRAG, RagConfig, _split_into_chunks


def test_context_limits_include_system_and_zero_slots():
    budget = ContextBudget(
        system_instructions=10, memory_retrieval=0,
        tool_results=3, conversation_history=0,
    )
    context = {key: 'Длинный контекст <|endoftext|> ' * 100 for key in COMPONENT_ORDER}
    trimmed = trim_to_budget(context, budget)
    assert tuple(trimmed) == COMPONENT_ORDER
    assert trimmed == build_context(**context, budget=budget)
    for key, text in trimmed.items():
        assert count_tokens(text) <= getattr(budget, key)
    assert inspect_context(trimmed)['total_input_tokens'] <= budget.total_input_limit
    assert clip('текст', 0) == ''


def test_rag_config_chunking_paths_and_generation(tmp_path, monkeypatch):
    docs = tmp_path / 'docs' / 'ru'
    docs.mkdir(parents=True)
    code = '```python\nprint("counter")\n```'
    text = '# Счётчик\n\n' + ('Установка кода счётчика на страницу.\n\n' * 20) + code
    (docs / 'counter.md').write_text(text, encoding='utf-8')
    (docs / 'goals.md').write_text('# Цели\n\nСоздание цели в Метрике.', encoding='utf-8')
    for number in range(8):
        (docs / f'other-{number}.md').write_text(
            '# Отчёты\n\nФильтрация визитов и просмотр статистики.', encoding='utf-8',
        )
    chunks = _split_into_chunks(text, 120)
    assert all(0 < len(chunk) <= 120 for chunk in chunks)
    assert any(code in chunk for chunk in chunks)
    rag = MetrikaRAG.index_docs(tmp_path, RagConfig(chunk_size=120, top_k=2))
    assert all(len(chunk['text']) <= 120 for chunk in rag.chunks)
    hits = rag.retrieve('Установка счётчика')
    assert len(hits) == len({hit['path'] for hit in hits}) == 2
    assert all(set(hit) == {'path', 'title', 'text', 'score'} for hit in hits)
    assert hits[0]['path'] == 'ru/counter.md'
    assert rag.retrieve('счётчик', top_k=0) == []

    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='Установите код на страницу.'))],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500),
    )
    client = Mock()
    client.chat.completions.create.return_value = response
    factory = Mock(return_value=client)
    monkeypatch.setattr(rag_pipeline, 'OpenAI', factory)
    monkeypatch.setenv('LLM_API_KEY', 'test-key')
    monkeypatch.setenv('LLM_MODEL', 'test-model')
    out = rag.generate('Установка счётчика', top_k=1)
    assert out == {
        'answer': 'Установите код на страницу.',
        'sources': ['ru/counter.md'], 'cost_rub': 0.15,
    }
    request = client.chat.completions.create.call_args.kwargs
    assert request['model'] == 'test-model'
    assert 'path=ru/counter.md' in request['messages'][1]['content']
    assert 'QUESTION' in request['messages'][1]['content']


def test_index_errors_are_explicit(tmp_path):
    with pytest.raises(FileNotFoundError):
        MetrikaRAG.index_docs(tmp_path / 'missing')
    with pytest.raises(ValueError, match='Markdown'):
        MetrikaRAG.index_docs(tmp_path)
    with pytest.raises(ValueError):
        RagConfig(chunk_size=0)
    with pytest.raises(RuntimeError, match='index_docs'):
        MetrikaRAG(tmp_path).retrieve('счётчик')
