import os

import pytest

from rag.llm import AnthropicLLM


@pytest.mark.live
def test_anthropic_llm_answers_from_context():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        pytest.skip("нужен ANTHROPIC_API_KEY для живого запроса")

    llm = AnthropicLLM(api_key)
    text = llm.complete("Сколько дней отпуск?", "Ежегодный отпуск составляет 28 дней.")

    assert "28" in text
