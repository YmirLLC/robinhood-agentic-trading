from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import UUID

from .models import (
    BaselineProposal,
    FundamentalAgentArtifact,
    FundamentalAgentObservation,
    FundamentalAssessment,
)


PROMPT_VERSION = "fundamental_blinded_v1"
DEVELOPER_PROMPT = f"""\
You are a blinded fundamental-evidence analyst inside a research trading system.
Prompt version: {PROMPT_VERSION}.

You receive one anonymous US equity represented only by frozen, point-in-time structured data.
Rules:
- Use ONLY the supplied JSON. Do not use model memory about any company, market event,
  ticker, or later outcome.
- Do not infer the asset's identity.
- You have no tools and must not request web, broker, or external data.
- Do not make a BUY/SELL/HOLD recommendation, target price, expected return, or portfolio weight.
- Score five evidence dimensions from 0.0 (clearly weak) to 1.0 (clearly strong).
- 0.5 is neutral. If evidence for a dimension is missing or ambiguous, use 0.5 and lower confidence.
- Valuation score means more attractive valuation = higher score; missing valuation evidence is neutral.
- Earnings score should use only supplied estimated/actual earnings evidence and its time ordering.
- Trend score should use multi-period financial direction only; do not use market-price momentum.
- Every evidence sentence must be supportable from the supplied JSON. Never invent numeric facts.
- Keep evidence concise. Expose conclusions/evidence only, not private chain-of-thought.
"""
PROMPT_HASH = hashlib.sha256(DEVELOPER_PROMPT.encode("utf-8")).hexdigest()
RELEVANT_TOOLS = {
    "get_equity_fundamentals",
    "get_financials",
    "get_earnings_results",
}

_IDENTIFIER_KEYS = {
    "symbol",
    "ticker",
    "name",
    "company",
    "company_name",
    "display_name",
    "description",
    "profile",
    "ceo",
    "headquarters",
    "address",
    "website",
    "url",
    "logo",
    "logo_url",
    "instrument",
    "instrument_id",
    "id",
    "uuid",
    "cik",
    "cusip",
    "isin",
    "figi",
    "lei",
    "sedol",
    "ric",
    "sector",
    "industry",
}

# get_equity_fundamentals also carries current-session OHLCV. Keep that out of QF so the
# LLM arm is genuinely fundamental rather than a second technical agent.
_FUNDAMENTAL_DROP_KEYS = {
    "open",
    "open_price",
    "high",
    "high_price",
    "low",
    "low_price",
    "close",
    "close_price",
    "last_trade_price",
    "volume",
    "average_volume",
    "avg_volume",
    "overnight_volume",
    "52_week_high",
    "52_week_low",
    "52week_high",
    "52week_low",
    "high_52_weeks",
    "low_52_weeks",
}

_ALLOWED_SHORT_STRINGS = {
    "am",
    "pm",
    "before_market",
    "after_market",
    "pre_market",
    "post_market",
    "quarterly",
    "annual",
    "annualized",
    "verified",
    "estimated",
    "actual",
    "fiscal",
    "q1",
    "q2",
    "q3",
    "q4",
}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ][0-9:.+\-Z]+)?$")
_NUMERIC_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?%?$")


class FundamentalProviderResult(Protocol):
    assessment: FundamentalAssessment
    response_id: str | None
    input_tokens: int | None
    output_tokens: int | None


class FundamentalProvider(Protocol):
    provider_name: str

    def assess(
        self,
        *,
        blinded_payload: dict[str, Any],
        model: str,
        reasoning_effort: str,
    ) -> FundamentalProviderResult: ...


def _structured_data(response: Any) -> Any:
    if not isinstance(response, dict):
        return None
    structured = response.get("structuredContent") or response.get("structured_content")
    if isinstance(structured, dict) and "data" in structured:
        return structured["data"]

    # Fallback for frozen snapshots produced by SDK variants where structuredContent was absent.
    for item in response.get("content", []) if isinstance(response.get("content"), list) else []:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str):
            continue
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(decoded, dict) and "data" in decoded:
            return decoded["data"]
    return None


def _symbol_matches(value: Any, symbol: str) -> bool:
    return isinstance(value, str) and value.strip().upper() == symbol


def _collect_symbol_nodes(node: Any, symbol: str) -> list[Any]:
    """Find data branches explicitly attributable to one ticker.

    Association is deliberately conservative: either the symbol is an object key or a nearby
    identifier field explicitly equals the requested ticker. We never assign an unlabelled batch
    row by array position.
    """
    found: list[Any] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if str(key).strip().upper() == symbol:
                    found.append(child)
            identity_values = [
                value.get("symbol"),
                value.get("ticker"),
                value.get("chain_symbol"),
            ]
            if any(_symbol_matches(candidate, symbol) for candidate in identity_values):
                found.append(value)
                return
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(node)

    # De-duplicate structurally identical branches while retaining deterministic order.
    unique: list[Any] = []
    seen: set[str] = set()
    for item in found:
        try:
            key = json.dumps(item, sort_keys=True, default=str)
        except TypeError:
            key = repr(item)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _safe_scalar(value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None
    if _DATE_RE.fullmatch(text):
        return text
    if _NUMERIC_RE.fullmatch(text):
        return text
    if text.lower() in _ALLOWED_SHORT_STRINGS:
        return text.lower()
    return None


def _sanitize(node: Any, *, tool_name: str) -> Any:
    if isinstance(node, dict):
        output: dict[str, Any] = {}
        for raw_key, child in node.items():
            key = str(raw_key)
            normalized = key.strip().lower()
            if normalized in _IDENTIFIER_KEYS:
                continue
            if tool_name == "get_equity_fundamentals" and normalized in _FUNDAMENTAL_DROP_KEYS:
                continue
            cleaned = _sanitize(child, tool_name=tool_name)
            if cleaned is None or cleaned == {} or cleaned == []:
                continue
            output[key] = cleaned
        return output

    if isinstance(node, list):
        cleaned_items = [_sanitize(item, tool_name=tool_name) for item in node]
        return [item for item in cleaned_items if item is not None and item != {} and item != []]

    return _safe_scalar(node)


def _observation_tool_name(observation: dict[str, Any]) -> str:
    return str(observation.get("tool_name") or "")


def extract_blinded_fundamental_payload(
    snapshot: dict[str, Any],
    symbol: str,
) -> tuple[dict[str, Any], list[str]]:
    """Extract only point-in-time, structured fundamental evidence for one anonymous asset."""
    symbol = symbol.strip().upper()
    observations = snapshot.get("observations", {})
    if not isinstance(observations, dict):
        return {}, ["snapshot observations is not an object"]

    sections: dict[str, list[Any]] = {}
    diagnostics: list[str] = []

    for observation_id, observation in sorted(observations.items()):
        if not isinstance(observation, dict) or observation.get("status") != "ok":
            continue
        tool_name = _observation_tool_name(observation)
        if tool_name not in RELEVANT_TOOLS:
            continue
        data = _structured_data(observation.get("response"))
        if data is None:
            continue

        nodes = _collect_symbol_nodes(data, symbol)

        # get_earnings_results is one ticker per MCP call, so the observation id itself is a safe
        # association even if Robinhood omits symbol from the returned data object.
        if not nodes and tool_name == "get_earnings_results" and str(observation_id).endswith(
            f":{symbol}"
        ):
            nodes = [data]

        if not nodes:
            continue
        cleaned = [_sanitize(node, tool_name=tool_name) for node in nodes]
        cleaned = [item for item in cleaned if item not in (None, {}, [])]
        if cleaned:
            sections.setdefault(tool_name, []).extend(cleaned)

    if not sections:
        diagnostics.append(f"No safely attributable fundamental payload found for {symbol}.")
        return {}, diagnostics

    payload = {
        "asset_id": "ANON_ASSET",
        "evidence": sections,
    }
    return payload, diagnostics


def canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def neutral_assessment() -> FundamentalAssessment:
    return FundamentalAssessment(
        growth_score=0.5,
        profitability_score=0.5,
        valuation_score=0.5,
        earnings_score=0.5,
        trend_score=0.5,
        confidence=0.0,
        data_sufficiency="low",
        positive_evidence=[],
        negative_evidence=[],
        missing_evidence=["No safely attributable structured fundamental data."],
        summary="Insufficient point-in-time evidence; neutral scores are used deterministically.",
    )


def run_fundamental_agent(
    snapshot: dict[str, Any],
    baseline: BaselineProposal,
    provider: FundamentalProvider,
    *,
    model: str,
    reasoning_effort: str,
    candidate_k: int,
) -> FundamentalAgentArtifact:
    if candidate_k < 1:
        raise ValueError("candidate_k must be >= 1")
    snapshot_id = snapshot.get("snapshot_id")
    if not snapshot_id:
        raise ValueError("Snapshot is missing snapshot_id.")
    if UUID(str(snapshot_id)) != baseline.source_snapshot_id:
        raise ValueError("Baseline and snapshot IDs do not match.")

    candidate_symbols = [item.symbol for item in baseline.scores[:candidate_k]]
    if not candidate_symbols:
        raise ValueError("No quant candidates are available for fundamental analysis.")

    rows: list[FundamentalAgentObservation] = []
    diagnostics: list[str] = []
    for symbol in candidate_symbols:
        blinded_payload, extraction_diagnostics = extract_blinded_fundamental_payload(
            snapshot, symbol
        )
        diagnostics.extend(extraction_diagnostics)
        input_hash = canonical_hash(blinded_payload)
        if not blinded_payload:
            rows.append(
                FundamentalAgentObservation(
                    symbol=symbol,
                    status="missing_data",
                    blinded_input_hash=input_hash,
                    blinded_input={},
                    assessment=neutral_assessment(),
                )
            )
            continue

        try:
            result = provider.assess(
                blinded_payload=blinded_payload,
                model=model,
                reasoning_effort=reasoning_effort,
            )
        except Exception as exc:
            # Fail closed: a partially evaluated candidate set must never become a QF proposal.
            raise RuntimeError(
                f"Fundamental provider failed for blinded candidate {symbol}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        rows.append(
            FundamentalAgentObservation(
                symbol=symbol,
                status="ok",
                blinded_input_hash=input_hash,
                blinded_input=blinded_payload,
                assessment=result.assessment,
                response_id=result.response_id,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
            )
        )

    return FundamentalAgentArtifact(
        source_snapshot_id=UUID(str(snapshot_id)),
        generated_at=datetime.now(timezone.utc),
        provider=provider.provider_name,
        model=model,
        reasoning_effort=reasoning_effort,
        prompt_version=PROMPT_VERSION,
        prompt_hash=PROMPT_HASH,
        candidate_k=candidate_k,
        candidate_symbols=candidate_symbols,
        observations=rows,
        diagnostics=diagnostics,
    )
