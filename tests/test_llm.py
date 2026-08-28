"""Вторая ступень защиты от выдумки — инструкция в промпте. Первая (порог
по скору) проверена в test_answer.py; эта проверяет, что до модели доходит
именно тот текст, который README цитирует как вторую ступень. Без теста
правка _PROMPT не роняет ничего."""

from rag.llm import AnthropicLLM

REFUSAL_INSTRUCTION = "Если в контексте нет ответа — прямо скажи об этом, не придумывай."


class _RecordingMessages:
    def __init__(self) -> None:
        self.kwargs: dict = {}

    def create(self, **kwargs):
        self.kwargs = kwargs
        return type("Response", (), {"content": [type("Block", (), {"text": "ответ"})()]})()


class _FakeAnthropic:
    def __init__(self, api_key: str) -> None:
        self.messages = _RecordingMessages()


def test_prompt_sent_to_model_carries_the_refusal_instruction(monkeypatch):
    monkeypatch.setattr("rag.llm.Anthropic", _FakeAnthropic)
    llm = AnthropicLLM("test-key")

    llm.complete("Сколько дней отпуск?", "[hr_policy.docx]\nОтпуск составляет 28 дней.")

    sent = llm._client.messages.kwargs["messages"][0]["content"]
    assert REFUSAL_INSTRUCTION in sent
    assert "Отпуск составляет 28 дней." in sent
    assert "Сколько дней отпуск?" in sent
