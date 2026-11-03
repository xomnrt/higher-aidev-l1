"""Управление бюджетом контекста"""

from dataclasses import dataclass
from functools import lru_cache

import tiktoken
from openai import OpenAI
import os

from .constants import PRICE_PER_1K_RUB

COMPONENT_ORDER = (
    'system_instructions',
    'memory_retrieval',
    'tool_results',
    'conversation_history',
)

@dataclass
class ContextBudget:
    system_instructions: int = 400  # системный промпт
    memory_retrieval: int = 600
    tool_results: int = 800
    conversation_history: int = 1200
    generation_space: int = 500  # запас на ответ модели


    @property
    def total_input_limit(self) -> int:
        return (
            self.system_instructions
            + self.memory_retrieval
            + self.tool_results
            + self.conversation_history
        )

    @property
    def window(self) -> int:
        return self.total_input_limit + self.generation_space

@lru_cache(maxsize=1)
def _encoding():
    return tiktoken.get_encoding('o200k_harmony')


def count_tokens(text: str) -> int:
    if len(text) == 0:
        return 0
    return len(_encoding().encode(text, disallowed_special=()))

def clip(text: str, max_tokens: int) -> str:
    if max_tokens < 0:
        raise ValueError('max_tokens должен быть неотрицательным')
    if max_tokens == 0:
        return ''

    if count_tokens(text) <= max_tokens:
        return text

    lo = 0
    hi = len(text)
    best = ''

    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[:mid].rstrip() + ('…' if mid < len(text) else '')

        if count_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1

    return best

def build_context(
    *,
    system_instructions: str = '',
    memory_retrieval: str = '',
    tool_results: str = '',
    conversation_history: str = '',
    budget: ContextBudget | None = None,
) -> dict[str, str]:

    if budget is None:
        budget = ContextBudget()

    parts = {
        "system_instructions": clip(system_instructions, budget.system_instructions),
        "memory_retrieval": clip(memory_retrieval, budget.memory_retrieval),
        "tool_results": clip(tool_results, budget.tool_results),
        "conversation_history": clip(conversation_history, budget.conversation_history),
    }
    return {key: parts[key] for key in COMPONENT_ORDER}


def render_messages(context: dict[str, str], user_question: str) -> list[dict[str, str]]:
    system_body = '\n\n'.join(
    f'## {key}\n{context[key]}' for key in COMPONENT_ORDER if context.get(key)
)
    return [
        {
            'role': 'system',
            'content': system_body
        },
        {
            'role': 'user',
            'content': user_question
        },
    ]

def inspect_context(context: dict[str, str]) -> dict:
    per = {k: count_tokens(v) for k, v in context.items()}
    total = sum(per.values())
    heaviest = max(per, key=per.get) if per else None
    return {
        'per_component_tokens': per,
        'total_input_tokens': total,
        'heaviest_component': heaviest,
        'order': list(context.keys()),
    }

def trim_to_budget(context: dict[str, str], budget: ContextBudget) -> dict[str, str]:
    return {
        key: clip(context.get(key, ''), getattr(budget, key))
        for key in COMPONENT_ORDER
    }


def estimate_cost_rub(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1000) * PRICE_PER_1K_RUB + (completion_tokens / 1000) * PRICE_PER_1K_RUB


def ask_with_context(
    context: dict[str, str],
    user_question: str,
    *,
    max_tokens: int = 1500,
) -> dict:

    api_key = os.getenv('LLM_API_KEY', '')
    if not api_key:
        raise RuntimeError("Не задана переменная окружения LLM_API_KEY")

    model = os.getenv('LLM_MODEL', '')
    if not model:
        raise RuntimeError("Не задана переменная окружения LLM_MODEL")

    base_url = os.getenv('LLM_BASE_URL', 'https://api.eliza.yandex.net/raw/openrouter/v1')

    messages = render_messages(context, user_question)
    estimated_content_tokens = sum(count_tokens(m['content']) for m in messages)

    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0,
    )

    usage = resp.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    content = resp.choices[0].message.content or ''

    return {
    'answer': content,
    'estimated_content_tokens': estimated_content_tokens,
    'prompt_tokens': prompt_tokens,
    'completion_tokens': completion_tokens,
    'total_tokens': prompt_tokens + completion_tokens,
    'cost_rub': round(estimate_cost_rub(prompt_tokens, completion_tokens), 4),
    'messages': messages,
    }
