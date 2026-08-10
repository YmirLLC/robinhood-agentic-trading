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

from robinhood_agent.llm import OpenAITechnicalProvider
from robinhood_agent.models import TechnicalAssessment


class _TechnicalResponses:
    def __init__(self):
        self.kwargs = None

    def parse(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            id="resp_technical",
            output_parsed=TechnicalAssessment(
                trend_strength_score=0.6,
                momentum_consistency_score=0.6,
                participation_score=0.5,
                volatility_quality_score=0.5,
                extension_quality_score=0.5,
                confidence=0.4,
                data_sufficiency="medium",
                positive_evidence=[],
                negative_evidence=[],
                missing_evidence=[],
                summary="neutral-positive",
            ),
            usage=SimpleNamespace(input_tokens=77, output_tokens=33),
        )


class _TechnicalClient:
    def __init__(self):
        self.responses = _TechnicalResponses()


def test_openai_technical_provider_uses_structured_output_without_tools_or_storage():
    client = _TechnicalClient()
    provider = OpenAITechnicalProvider(client=client)
    result = provider.assess(
        blinded_payload={"asset_id": "ANON_ASSET", "evidence": {"return_20d": 0.1}},
        model="gpt-test",
        reasoning_effort="low",
    )
    kwargs = client.responses.kwargs
    assert kwargs["text_format"] is TechnicalAssessment
    assert kwargs["store"] is False
    assert "tools" not in kwargs
    assert "technical" in kwargs["input"][1]["content"]
    assert result.input_tokens == 77
    assert result.output_tokens == 33

from robinhood_agent.llm import OpenAICriticProvider
from robinhood_agent.models import CriticAssessment


class _CriticResponses:
    def __init__(self): self.kwargs = None
    def parse(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            id="resp_critic",
            output_parsed=CriticAssessment(
                contradiction_risk=0.2, fragility_risk=0.3, missing_evidence_risk=0.1,
                confidence=0.7, veto_recommended=False, concerns=[], counterevidence=[],
                missing_evidence=[], summary="limited downside concern",
            ),
            usage=SimpleNamespace(input_tokens=55, output_tokens=22),
        )


class _CriticClient:
    def __init__(self): self.responses = _CriticResponses()


def test_openai_critic_provider_uses_structured_output_without_tools_or_storage():
    client = _CriticClient(); provider = OpenAICriticProvider(client=client)
    result = provider.assess(
        blinded_payload={"asset_id":"ANON_ASSET", "factor_context":{"combined_qtf_score": 1.0}},
        model="gpt-test", reasoning_effort="low",
    )
    kwargs = client.responses.kwargs
    assert kwargs["text_format"] is CriticAssessment
    assert kwargs["store"] is False
    assert "tools" not in kwargs
    assert "critic" in kwargs["input"][1]["content"]
    assert result.input_tokens == 55
    assert result.output_tokens == 22
