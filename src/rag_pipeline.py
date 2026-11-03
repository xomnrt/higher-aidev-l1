"""RAG из практики 02, адаптированный к интерфейсу итогового проекта."""

from __future__ import annotations

import os
import re
from typing import TypedDict

from openai import OpenAI
from rank_bm25 import BM25Okapi
from langchain_text_splitters import MarkdownTextSplitter
from dataclasses import dataclass
from pathlib import Path

from .constants import PRICE_PER_1K_RUB

# Путь до выгрузки документации Яндекс Метрики
DEFAULT_DOCS_DIR = Path(os.getenv('METRIKA_DOCS_PATH', str(Path(__file__).resolve().parents[1] / 'data/docs')))

# Тестовые вопросы для smoke test
GOLDEN_QA = [
    {
        'id': 'q1',
        'question': 'Куда поставить код счётчика Яндекс Метрики?',
        'relevant_paths': [
            'ru/troubleshooting/install-tag.md',
            'ru/general/creating-counter.md',
            'ru/quick-start.md',
            'ru/code/install',
        ],
    },
    {
        'id': 'q2',
        'question': 'Как проверить, что счётчик установлен корректно?',
        'relevant_paths': [
            'ru/general/check-counter.md',
            'ru/troubleshooting/install-tag.md',
            'ru/quick-start.md',
        ],
    },
    {
        'id': 'q3',
        'question': 'Что такое Вебвизор?',
        'relevant_paths': ['ru/webvisor', 'ru/general/counter-webvisor.md'],
    },
    {
        'id': 'q4',
        'question': 'Как создать цель в Метрике?',
        'relevant_paths': [
            'ru/general/goal',
            'ru/general/choose-goal.md',
            'ru/simple-goal',
            'ru/integrated-goal',
            'ru/general/goals.md',
        ],
    },
    {
        'id': 'q5',
        'question': 'Почему в отчётах нет данных после установки счётчика?',
        'relevant_paths': [
            'ru/troubleshooting',
            'ru/general/check-counter.md',
            'ru/general/sources-qanda.md',
        ],
    },
]


def precision_at_k(retrieved_paths: list[str], relevant_paths: set[str], k: int) -> float:
    """
    Precision@k для оценки качества retrieval.

    Найденный путь засчитывается, если он:
    - точно совпадает с relevant_path, ИЛИ
    - является его префиксом (ru/webvisor → ru/webvisor/info.md)

    Args:
        retrieved_paths: Список путей из sources (например, ['ru/webvisor/info.md', 'ru/quick-start.md'])
        relevant_paths: Множество релевантных путей (например, {'ru/webvisor', 'ru/general/counter-webvisor.md'})
        k: Количество top результатов для оценки

    Returns:
        float в [0, 1] — доля релевантных среди top-k
    """
    top_k = retrieved_paths[:k]
    if not top_k:
        return 0.0

    def is_hit(path: str) -> bool:
        """Проверяет, что path релевантен (точное совпадение или префикс)."""
        return any(
            path == r or path.startswith(r.rstrip('/') + '/')
            for r in relevant_paths
        )

    hits = sum(1 for p in top_k if is_hit(p))
    return hits / min(k, len(top_k))


# бонус за совпадение
META_BONUS_PER_MATCH = 2

# Служебные слова для очистки запроса перед BM25.
QUERY_STOPWORDS = frozenset(
    {
        'и',
        'в',
        'на',
        'по',
        'для',
        'а',
        'с',
        'к',
        'из',
        'не',
        'у',
        'или',
        'это',
        'что',
        'как',
        'где',
        'такое',
    }
)


class Chunk(TypedDict):
    path: str
    title: str
    text: str

ScoredChunk = tuple[float, Chunk]

class SearchIndex(TypedDict):
    chunks: list[Chunk]
    bm25: BM25Okapi

class Answer(TypedDict):
    answer: str                 # текст ответа модели
    sources: list[str]          # пути файлов (сортировка по релевантности, до 3 шт)
    cost_rub: float             # стоимость


def _calculate_cost(prompt_tokens: int, completion_tokens: int, price_per_rub: float) -> float:
    return round((prompt_tokens + completion_tokens) / 1000 * price_per_rub, 4)

def _extract_title(text: str) -> str:
    normalised_text = text.split('\n')
    for line in normalised_text:
        if line.strip().startswith("#"):
            return line.lstrip('#').strip()
    return ""

def _split_into_chunks(text: str, max_symbols: int) -> list[str]:
    splitter = MarkdownTextSplitter(
        chunk_size=max_symbols,
        chunk_overlap=int(max_symbols * 0.1),
    )
    return splitter.split_text(text)


def _load_documents(dir_path: Path, chunk_size: int) -> list[Chunk]:

    if not dir_path.exists():
        raise FileNotFoundError(
            f'Документы по пути {dir_path} не найдены'
        )

    docs: list[Chunk] = []
    for file_path in sorted(dir_path.rglob('*.md')):
        relative_path = file_path.relative_to(dir_path).as_posix()

        text = file_path.read_text(encoding='utf-8')
        title = _extract_title(text)
        chunks = _split_into_chunks(text, chunk_size)

        for chunk in chunks:
            docs.append({
                'path': relative_path,
                'title': title,
                'text': chunk,
            })

    return docs

def _normalize_and_tokenize(text: str, stopwords: frozenset[str]) -> list[str]:
    normalized_text = text.lower().replace('ё', 'е')
    tokens_from_text = re.findall(r'[A-Za-zА-Яа-я0-9_]+', normalized_text)
    tokens_from_text_cleaned = [
        token
        for token in tokens_from_text
        if token not in stopwords
    ]

    if not tokens_from_text_cleaned:
        return tokens_from_text

    return tokens_from_text_cleaned

def _build_index(dir_path: Path, chunk_size: int) -> SearchIndex:
    docs = _load_documents(dir_path, chunk_size)

    docs = [doc for doc in docs if doc['text'].strip()]
    if not docs:
        raise ValueError(
            f'В каталоге {dir_path} нет Markdown-документов'
        )

    tokenized_documents = [
        _normalize_and_tokenize(
            f"{item['path']} {item['title']} {item['text']}",
            frozenset(),
        )
        for item in docs
    ]

    bm25 = BM25Okapi(tokenized_documents)

    return {
        'chunks': docs,
        'bm25': bm25,
    }

def _get_scored_chunks(
    question: str,
    index: SearchIndex,
    stopwords: frozenset[str],
) -> list[ScoredChunk]:
    query_tokens = _normalize_and_tokenize(question, stopwords)
    scores = index['bm25'].get_scores(query_tokens)
    chunks = index['chunks']

    scored_chunks: list[ScoredChunk] = []

    for chunk, bm25_score in zip(chunks, scores):
        metadata_tokens = set(_normalize_and_tokenize(f"{chunk['path']} {chunk['title']}", frozenset()))

        matching_tokens = (set(query_tokens) & metadata_tokens)
        metadata_bonus = META_BONUS_PER_MATCH * len(matching_tokens)
        final_score = float(bm25_score) + metadata_bonus
        scored_chunks.append((final_score, chunk))

    return scored_chunks

SYSTEM_PROMPT = '''
    Ты - опытный эксперт поддержки Яндекс Метрики. Отвечай только на основании CONTEXT.
    Если в CONTEXT нет ответа, честно сообщи об этом, не придумывай информацию.
    Дай один развернутый, полноценный и исчерпывающий ответ, без своих рассуждений,
    но строго в пределах 2-3 абзацев (не более 150 слов).
    Проводи мысль до конца, избегай "воды" и лишних вступлений.
    Указывай использованные источники в формате path=...
    Уточняй, что база знаний учебная и может отличаться от актуальной справки.
'''

def _build_prompt(
    question: str,
    chunks: list[Chunk],
) -> str:

    context_parts = []

    for number, chunk in enumerate(chunks, start=1):
        context_parts.append(
            f"[{number}] path={chunk['path']}\n"
            f"{chunk['text']}"
        )

    context = '\n\n'.join(context_parts)

    prompt = (
        f"CONTEXT\n\n"
        f"{context}\n\n"
        f"QUESTION\n\n"
        f"{question}"
    )

    return prompt

def _generate_answer(user_prompt: str, system_prompt: str) -> tuple[str, float]:
    api_key = os.getenv('LLM_API_KEY', '')
    base_url = os.getenv('LLM_BASE_URL', 'https://api.eliza.yandex.net/raw/openrouter/v1')
    model = os.getenv('LLM_MODEL', '')

    if not api_key or not model:
        raise RuntimeError('Задайте LLM_API_KEY и LLM_MODEL')

    client = OpenAI(api_key=api_key, base_url=base_url)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ],
        temperature=0,
        max_tokens=3000,
    )

    answer = response.choices[0].message.content or ''
    usage = response.usage

    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0

    cost_rub = _calculate_cost(
        prompt_tokens,
        completion_tokens,
        PRICE_PER_1K_RUB,
    )

    return answer, cost_rub

@dataclass
class RagConfig:
    """Размер чанка в символах и число уникальных документов в выдаче."""
    chunk_size: int = 4000
    top_k: int = 3

    def __post_init__(self):
        if self.chunk_size <= 0 or self.top_k <= 0:
            raise ValueError('chunk_size и top_k должны быть больше нуля')


class MetrikaRAG:
    """BM25 + бонус за metadata; индексация выполняется явно через index_docs."""

    def __init__(self, docs_dir: Path = DEFAULT_DOCS_DIR, config: RagConfig | None = None):
        self.docs_dir = Path(docs_dir)
        # Архив может быть распакован целиком, с вложенным каталогом docs/ru.
        if not (self.docs_dir / 'ru').is_dir() and (self.docs_dir / 'docs/ru').is_dir():
            self.docs_dir = self.docs_dir / 'docs'
        self.config = config or RagConfig()
        self.chunks: list[Chunk] = []
        self.bm25: BM25Okapi | None = None

    @classmethod
    def index_docs(cls, docs_dir: Path, config: RagConfig | None = None) -> 'MetrikaRAG':
        rag = cls(docs_dir, config)
        index = _build_index(rag.docs_dir, rag.config.chunk_size)
        rag.chunks = index['chunks']
        rag.bm25 = index['bm25']
        return rag

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        limit = self.config.top_k if top_k is None else top_k
        if limit < 0:
            raise ValueError('top_k должен быть неотрицательным')
        if limit == 0 or not query.strip():
            return []
        if self.bm25 is None:
            raise RuntimeError('Сначала вызовите MetrikaRAG.index_docs()')
        scored = _get_scored_chunks(
            query, {'chunks': self.chunks, 'bm25': self.bm25}, QUERY_STOPWORDS,
        )
        results = []
        seen = set()
        for score, chunk in sorted(scored, key=lambda item: item[0], reverse=True):
            if chunk['path'] in seen:
                continue
            results.append({**chunk, 'score': score})
            seen.add(chunk['path'])
            if len(results) == limit:
                break
        return results

    def generate(self, query: str, top_k: int | None = None) -> Answer:
        chunks = self.retrieve(query, top_k)
        answer, cost = _generate_answer(_build_prompt(query, chunks), SYSTEM_PROMPT)
        return {
            'answer': answer,
            'sources': [chunk['path'] for chunk in chunks],
            'cost_rub': cost,
        }
