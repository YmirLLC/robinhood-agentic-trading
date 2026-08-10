# Robinhood Agentic Trading

Research-grade, **read-first / shadow-first** infrastructure for Robinhood Agentic Trading through Robinhood's official Trading MCP endpoint.

## Current milestone — v0.6 four-arm blinded agent experiment

v0.6 preserves every v0.5 safety boundary and adds a second independent LLM evidence layer:

```text
Q      deterministic cross-sectional momentum control
QF     Q + blinded fundamental evidence
QT     Q + blinded technical evidence
QTF    Q + blinded fundamental + blinded technical evidence
```

All four arms consume the **same frozen snapshot**, use the **same candidate universe**, feed the **same local shadow broker**, and share the **same execution-cost and performance assumptions**.

There is still **no Robinhood execution path**. Every proposal is `execution_intent="research_only"`; Robinhood mutation tools remain outside the application read allowlist.

## Experimental graph

```text
                         ONE FROZEN SNAPSHOT
                                │
                         deterministic Q
                                │
                 ┌──────────────┼──────────────┐
                 │              │              │
                 │              │              │
                 ↓              ↓              ↓
                 Q        F candidate set   T candidate set
                 │              │              │
                 │        blinded F LLM   blinded T LLM
                 │              │              │
                 │          frozen JSON     frozen JSON
                 │              │              │
                 ├──────→ QF    │    QT ←──────┤
                 │              │              │
                 └──────────────┴──────┬───────┘
                                      ↓
                                     QTF
                                      │
                         SAME ShadowBroker / SPY
                                      │
                         paired all-arm evaluation
```

## Setup

```bash
uv sync --extra dev --extra llm
export OPENAI_API_KEY='...'
```

Optional model configuration:

```bash
export TRADING_AGENT_LLM_PROVIDER=openai
export TRADING_AGENT_LLM_MODEL=gpt-5.6-terra
export TRADING_AGENT_LLM_REASONING=low
```

```bash
uv run trading-agent doctor
```

Expected safety line:

```text
Execution    : DISABLED (v0.6 four-arm research + shadow only)
```

## 1. Capture exactly one forward snapshot per rebalance observation

```bash
uv run trading-agent snapshot \
  --symbols AAPL,MSFT,NVDA,GOOGL,AMZN,META,AVGO,JPM,XOM,COST \
  --benchmark SPY \
  --history-days 180

LATEST=$(ls -t data/snapshots/*.json | head -1)
```

The benchmark is captured but excluded from cross-sectional ranking.

## 2. Q control arm

```text
Q = 0.50 * z(return_20d)
  + 0.30 * z(return_60d)
  - 0.20 * z(realized_vol_20d)
```

```bash
uv run trading-agent shadow-cycle "$LATEST" --name momentum_v1
```

## 3. F — blinded fundamental agent

Unchanged from v0.5:

```bash
uv run trading-agent fundamental-agent "$LATEST" --candidate-k 10
F_AGENT=$(ls -t data/agents/fundamental/*.json | head -1)
```

The model receives only sanitized, point-in-time structured fundamental/financial/earnings evidence. Ticker, company name/profile, sector/industry, common security identifiers, session price/volume fields, arbitrary free text, and all tools are removed.

The LLM emits five dimensions plus confidence; local Python computes the final F scalar:

```text
F_raw = mean(growth, profitability, valuation, earnings, trend)
F     = 0.5 + (F_raw - 0.5) * confidence
```

QF primary-arm formula remains:

```text
QF = 0.70 * z(Q) + 0.30 * z(F)
```

```bash
uv run trading-agent qf-shadow-cycle "$LATEST" "$F_AGENT" --name qf_v1
```

## 4. T — new blinded technical agent

```bash
uv run trading-agent technical-agent "$LATEST" --candidate-k 10
T_AGENT=$(ls -t data/agents/technical/*.json | head -1)
```

### Exact T model-input boundary

The Technical Agent does **not** receive:

```text
ticker / company name / sector / industry
absolute price
absolute SMA values
absolute volume
bar count
absolute timestamp/date
fundamental data
news / web / MCP / broker tools
```

It sees only dimensionless frozen features for one anonymous asset:

```json
{
  "asset_id": "ANON_ASSET",
  "evidence": {
    "return_5d": 0.012,
    "return_20d": 0.084,
    "return_60d": 0.177,
    "annualized_volatility_20d": 0.31,
    "price_vs_sma20": 0.041,
    "price_vs_sma50": 0.095,
    "rsi_14": 67.2,
    "volume_zscore_20d": 1.7
  }
}
```

The model returns only:

```text
trend_strength_score          [0,1]
momentum_consistency_score    [0,1]
participation_score           [0,1]
volatility_quality_score      [0,1]
extension_quality_score       [0,1]
confidence                    [0,1]
data_sufficiency              low / medium / high
positive_evidence
negative_evidence
missing_evidence
summary
```

It cannot return BUY/SELL/HOLD, expected return, target price, target weight, or final rank.

Local Python computes:

```text
T_raw = mean(
  trend_strength,
  momentum_consistency,
  participation,
  volatility_quality,
  extension_quality
)

T = 0.5 + (T_raw - 0.5) * confidence
```

QT primary-arm formula:

```text
QT = 0.70 * z(Q) + 0.30 * z(T)
```

```bash
uv run trading-agent qt-shadow-cycle "$LATEST" "$T_AGENT" --name qt_v1
```

## 5. QTF — independent F + T evidence

QTF requires the fundamental and technical artifacts to have the **same candidate symbols in the same pre-declared order**. It fails closed otherwise.

Primary QTF formula:

```text
QTF = 0.50 * z(Q)
    + 0.25 * z(F)
    + 0.25 * z(T)
```

```bash
uv run trading-agent qtf-shadow-cycle \
  "$LATEST" "$F_AGENT" "$T_AGENT" \
  --name qtf_v1
```

Weights must sum to exactly 1.0. Alternative weights should be treated as separately declared ablations rather than tuned after observing forward PnL.

## 6. Inspect deterministic proposal artifacts

```bash
uv run trading-agent qf-proposal  "$LATEST" "$F_AGENT"
uv run trading-agent qt-proposal  "$LATEST" "$T_AGENT"
uv run trading-agent qtf-proposal "$LATEST" "$F_AGENT" "$T_AGENT"
```

Artifacts live in:

```text
data/features/
data/agents/fundamental/
data/agents/technical/
data/proposals/
data/shadow/
```

Generated research data are gitignored.

## 7. Four-arm paired report

Pairwise comparison remains available:

```bash
uv run trading-agent shadow-compare --left momentum_v1 --right qf_v1
```

v0.6 adds an exact all-arm intersection report:

```bash
uv run trading-agent shadow-matrix \
  --arms momentum_v1,qf_v1,qt_v1,qtf_v1
```

`shadow-matrix` is strict by default: all requested ledgers must contain the same `source_snapshot_id` set or the command fails closed. `--allow-unpaired` is available only for exploratory work; in that mode it restricts metrics to the exact all-arm intersection and prints a warning. Returns, Sharpe, drawdown, turnover, paired period-return deltas, and win rates are therefore not silently computed over mismatched observation dates.

## Daily v0.6 workflow

```bash
# 1. One frozen observation
uv run trading-agent snapshot \
  --symbols AAPL,MSFT,NVDA,GOOGL,AMZN,META,AVGO,JPM,XOM,COST \
  --benchmark SPY --history-days 180
LATEST=$(ls -t data/snapshots/*.json | head -1)

# 2. Q
uv run trading-agent shadow-cycle "$LATEST" --name momentum_v1

# 3. Frozen independent evidence artifacts
uv run trading-agent fundamental-agent "$LATEST" --candidate-k 10
uv run trading-agent technical-agent   "$LATEST" --candidate-k 10
F_AGENT=$(ls -t data/agents/fundamental/*.json | head -1)
T_AGENT=$(ls -t data/agents/technical/*.json | head -1)

# 4. QF / QT / QTF
uv run trading-agent qf-shadow-cycle  "$LATEST" "$F_AGENT" --name qf_v1
uv run trading-agent qt-shadow-cycle  "$LATEST" "$T_AGENT" --name qt_v1
uv run trading-agent qtf-shadow-cycle "$LATEST" "$F_AGENT" "$T_AGENT" --name qtf_v1

# 5. Exact paired matrix
uv run trading-agent shadow-matrix
```

## Why T does not simply replace Q

The deterministic Q baseline is retained as a fixed control and anchor. T is intentionally an **interpretation/re-ranking layer** over additional dimensionless technical context (5D return, MA distance, RSI, volume participation) while Q itself remains a transparent linear factor model. This allows the experiment to test whether an LLM adds useful nonlinear technical interpretation instead of hiding all technical logic inside the model.

## Research safety invariants

1. Robinhood mutation tools are not in `READ_ONLY_ALLOWLIST`.
2. F and T agents have no Robinhood/MCP/web/functions/tools.
3. All model requests use frozen data; no agent makes live tool calls.
4. Ticker/company identity is removed before both LLM boundaries.
5. T additionally receives no absolute price, volume, or timestamp.
6. Missing evidence produces a deterministic neutral 0.5 vector with confidence 0.
7. Neither LLM can output portfolio weights or order actions.
8. F/T composites and QF/QT/QTF combinations are deterministic local functions.
9. Prompt version/hash, sanitized input/hash, model, response ID, and token usage are persisted.
10. Existing same-model artifacts are not re-queried unless `--force` is explicit.
11. Q/QF/QT/QTF use the same frozen snapshot and shadow execution engine.
12. Every proposal remains `research_only`.
13. Interpolated and future-dated OHLCV bars are excluded.
14. Each `snapshot_id` can enter each shadow arm only once.
15. Shadow state remains single-writer under an OS file lock.
16. QTF refuses mismatched F/T candidate sets or weights that do not sum to 1.
17. `shadow-matrix` uses only snapshot IDs common to all arms.

## Repository layout

```text
src/robinhood_agent/
├── fundamental.py     # blinded F extraction + frozen artifact
├── technical.py       # blinded dimensionless T input + frozen artifact
├── llm.py             # tool-free OpenAI Structured Output adapters
├── qf.py              # deterministic Q + F
├── multifactor.py     # deterministic Q + T and Q + F + T
├── quant.py            # point-in-time features + Q baseline
├── shadow.py           # shared local simulator + append-only ledger
├── performance.py      # shared evaluator + paired comparison
└── ...
```

## Experimental roadmap

```text
Q      deterministic momentum                         <- v0.4
QF     + blinded fundamental LLM                      <- v0.5
QT     + blinded dimensionless technical LLM         <- v0.6
QTF    + independent F + T evidence                   <- v0.6
QTFC   + adversarial critic                           <- next research layer
QTFCM  + statistically promoted memory
```

The next milestone should still **not** add Robinhood live execution. The natural next layer is an adversarial critic that receives frozen Q/F/T evidence and can only reduce confidence or veto a candidate, followed by a statistically gated memory system after enough forward observations exist.
