"""Обёртка над Anthropic API. Используется, только если задан ANTHROPIC_API_KEY."""

from anthropic import Anthropic

MODEL = "claude-sonnet-4-5"

_PROMPT = (
    "Ответь на вопрос только на основании контекста ниже, коротко и по-русски. "
    "Если в контексте нет ответа — прямо скажи об этом, не придумывай.\n\n"
    "Контекст:\n{context}\n\nВопрос: {question}"
)


class AnthropicLLM:
    def __init__(self, api_key: str) -> None:
        self._client = Anthropic(api_key=api_key)

    def complete(self, question: str, context: str) -> str:
        prompt = _PROMPT.format(context=context, question=question)
        response = self._client.messages.create(
            model=MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text
