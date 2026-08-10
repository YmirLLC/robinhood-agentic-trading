from __future__ import annotations

from types import SimpleNamespace

from robinhood_agent.llm import DEVELOPER_PROMPT, OpenAIFundamentalProvider
from robinhood_agent.models import FundamentalAssessment


class _Responses:
    def __init__(self):
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            id="resp_test",
            output_parsed=FundamentalAssessment(
                growth_score=0.5,
                profitability_score=0.5,
                valuation_score=0.5,
                earnings_score=0.5,
                trend_score=0.5,
                confidence=0.2,
                data_sufficiency="low",
                positive_evidence=[],
                negative_evidence=[],
                missing_evidence=["limited data"],
                summary="neutral",
            ),
            usage=SimpleNamespace(input_tokens=123, output_tokens=45),
        )


class _Client:
    def __init__(self):
        self.responses = _Responses()


def test_openai_provider_uses_responses_structured_output_without_tools_or_storage():
    client = _Client()
    provider = OpenAIFundamentalProvider(client=client)
    result = provider.assess(
        blinded_payload={"asset_id": "ANON_ASSET", "evidence": {"x": [{"revenue": "100"}]}},
        model="gpt-test",
        reasoning_effort="low",
    )
    kwargs = client.responses.kwargs
    assert kwargs["model"] == "gpt-test"
    assert kwargs["text_format"] is FundamentalAssessment
    assert kwargs["store"] is False
    assert kwargs["max_output_tokens"] == 2500
    assert "tools" not in kwargs
    assert kwargs["reasoning"] == {"effort": "low"}
    assert kwargs["input"][0]["role"] == "developer"
    assert "Do not infer the asset's identity" in DEVELOPER_PROMPT
    assert result.input_tokens == 123
    assert result.output_tokens == 45
