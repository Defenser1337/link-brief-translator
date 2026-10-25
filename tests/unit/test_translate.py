"""Translation orchestration."""

from __future__ import annotations

from lbt.llm.client import ChatMessage, Completion, Usage
from lbt.llm.output import parse_summary
from lbt.translate import Translator


class FakeLLM:
    def __init__(self, text: str = "Перевод") -> None:
        self.response = text
        self.calls: list[list[ChatMessage]] = []

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> Completion:
        self.calls.append(list(messages))
        return Completion(
            text=self.response,
            model="fake",
            usage=Usage(prompt_tokens=4, completion_tokens=2, total_tokens=6, calls=1),
        )


async def test_translate_text() -> None:
    llm = FakeLLM()
    result = await Translator(llm).translate("Hello world", target_language="ru")  # type: ignore[arg-type]

    assert result.text == "Перевод"
    assert result.target_language == "ru"
    assert result.usage.total_tokens == 6
    assert "Russian" in llm.calls[0][0].content
    assert "Hello world" in llm.calls[0][1].content


async def test_empty_text_skips_the_model() -> None:
    llm = FakeLLM()
    result = await Translator(llm).translate("   ", target_language="de")  # type: ignore[arg-type]

    assert result.text == ""
    assert llm.calls == []


async def test_translate_summary_keeps_structure() -> None:
    llm = FakeLLM('{"title": "ИР", "tldr": "Кратко.", "bullets": ["пункт"]}')
    summary = parse_summary('{"title": "IR", "tldr": "Short.", "bullets": ["point"]}')

    translated, usage = await Translator(llm).translate_summary(  # type: ignore[arg-type]
        summary, target_language="ru"
    )

    assert translated.title == "ИР"
    assert translated.bullets == ("пункт",)
    assert usage.calls == 1
    assert '"title": "IR"' in llm.calls[0][1].content
