# Robinhood Agentic Trading

Research-grade, **read-first / shadow-first** infrastructure for Robinhood Agentic Trading through Robinhood's official Trading MCP endpoint.

## Current milestone — v0.8 hardened forward experiment harness

v0.8 freezes the current Q/QF/QT/QTF/QTFC agent architecture and adds the experimental controls needed to tell whether the agents actually add information. The primary protocol is declared in `config/experiment.primary_v1.yaml` and hashed canonically before each cycle.

Primary arms:

```text
Q             deterministic cross-sectional momentum control
QF            Q + blinded fundamental evidence
QT            Q + blinded technical evidence
QTF           Q + independent blinded F + T evidence
QTF-SCALE     QTF uniformly scaled to the day's QTFC gross exposure
QTFC          frozen QTF + blinded adversarial critic (risk reduction only)
```

`QTF-SCALE` is the new exposure-matched Critic control: every QTF target receives the same multiplier, so `QTFC - QTF-SCALE` isolates Critic cross-sectional information from the mechanical benefit of simply holding more cash.

v0.8 also adds a resumable one-command `research-cycle`, explicit universe-exclusion diagnostics, immutable future-return/MAE/MFE outcome artifacts, Rank IC / Critic calibration analysis, and Newey-West plus moving-block bootstrap paired inference.

There is still **no Robinhood execution path**. Every proposal is `execution_intent="research_only"`; Robinhood mutation tools remain outside the application read allowlist.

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
Execution    : DISABLED (v0.8 hardened forward research + shadow only)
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

## 7. Paired shadow report

Pairwise comparison remains available:

```bash
uv run trading-agent shadow-compare --left momentum_v1 --right qf_v1
```

v0.8 uses a strict six-arm exact-snapshot matrix by default:

```bash
uv run trading-agent shadow-matrix \
  --arms momentum_v1,qf_v1,qt_v1,qtf_v1,qtf_scaled_v1,qtfc_v1
```

`shadow-matrix` is strict by default: all requested ledgers must contain the same `source_snapshot_id` set or the command fails closed. `--allow-unpaired` is available only for exploratory work; in that mode it restricts metrics to the exact all-arm intersection and prints a warning. Returns, Sharpe, drawdown, turnover, paired period-return deltas, and win rates are therefore not silently computed over mismatched observation dates.

## v0.8: hardened forward experiment harness

v0.8 freezes the current agent architecture and focuses on experimental validity. The primary manifest lives at:

```text
config/experiment.primary_v1.yaml
```

It fixes the universe, benchmark, decision-time window, Q/QF/QT/QTF weights, critic policy, execution assumptions, outcome horizons, and inference settings. Its canonical SHA-256 is persisted in every `research-cycle` summary so later changes become a new protocol rather than silent post-hoc tuning.

### Six-arm primary experiment

```text
Q             deterministic momentum
QF            Q + blinded fundamental LLM
QT            Q + blinded technical LLM
QTF           Q + F + T
QTF-SCALE     QTF uniformly scaled to the day's QTFC gross exposure
QTFC          QTF + asymmetric adverse-risk critic
```

`QTF-SCALE` is the exposure-matched critic control. If QTF is 25% gross and QTFC is 19%, every QTF position is multiplied by the same `19/25` factor. No critic cross-sectional risk ranking is used. Therefore:

```text
QTFC - QTF-SCALE
```

isolates critic information value much more cleanly than `QTFC - QTF`.

### One-command daily cycle

The recommended workflow no longer chains artifacts with `ls -t | head -1`:

```bash
uv run trading-agent research-cycle \
  --manifest config/experiment.primary_v1.yaml
```

With no `--snapshot`, the command captures one new read-only Robinhood snapshot using the manifest universe and benchmark, then directly passes returned artifact objects/paths through Q, F, T, QF, QT, QTF, Critic, QTF-SCALE, and QTFC. It safely resumes: frozen F/T/C artifacts are reused and a `snapshot_id` already present in an arm ledger is not appended again.

To replay an already frozen observation:

```bash
uv run trading-agent research-cycle \
  --manifest config/experiment.primary_v1.yaml \
  --snapshot data/snapshots/<snapshot>.json
```

The cycle summary is written under:

```text
data/cycles/primary_v1/
```

and contains exact artifact paths, SHA-256 hashes, the snapshot hash, manifest hash, all shadow arm names, and universe coverage diagnostics.

### Universe coverage is explicit

Every cycle reports:

```text
requested -> observed features -> quant eligible -> LLM candidates
```

A requested symbol can no longer disappear silently. Typical exclusion reasons include:

```text
no_parseable_historical_features
missing_return_20d
missing_return_60d
missing_realized_vol_20d
eligible_but_outside_candidate_k
```

### Exposure-matched control as standalone commands

```bash
uv run trading-agent qtf-scaled-proposal "$QTF_PROPOSAL" "$QTFC_PROPOSAL"

uv run trading-agent qtf-scaled-shadow-cycle \
  "$LATEST" "$QTF_PROPOSAL" "$QTFC_PROPOSAL" \
  --name qtf_scaled_v1
```

### Forward outcome labels

Future outcomes are never written back into the original decision snapshot. Once a later snapshot genuinely contains future bars:

```bash
uv run trading-agent label-outcomes \
  data/snapshots/<decision>.json \
  data/snapshots/<later>.json \
  --manifest config/experiment.primary_v1.yaml
```

This creates a separate immutable artifact with, by default, 1/5/10/20-trading-bar labels:

```text
forward return
maximum adverse excursion (MAE)
maximum favorable excursion (MFE)
```

Unmatured horizons remain absent rather than estimated.

### Factor Rank IC and Critic calibration

Given one cycle summary and one matured outcome artifact:

```bash
uv run trading-agent research-eval \
  data/cycles/primary_v1/<cycle>.json \
  data/outcomes/<outcomes>.json
```

The evaluator computes cross-sectional Spearman Rank IC for:

```text
Q, F, T, QF, QT, QTF
```

at every mature horizon. Critic risk is separately evaluated against future negative return and downside excursion. This distinguishes "good portfolio performance" from whether an agent's score actually contains predictive cross-sectional information.

### Robust paired inference

For the primary critic-information comparison:

```bash
uv run trading-agent shadow-inference \
  --left qtf_scaled_v1 \
  --right qtfc_v1 \
  --manifest config/experiment.primary_v1.yaml
```

The report aligns exact `snapshot_id` pairs and estimates the mean active return with:

- Newey-West / HAC standard error and 95% interval
- circular moving-block bootstrap 95% interval
- paired period win rate

With fewer than 20 observations the report explicitly marks these intervals exploratory.

### Six-arm matrix

```bash
uv run trading-agent shadow-matrix
```

v0.8 defaults to:

```text
momentum_v1,qf_v1,qt_v1,qtf_v1,qtf_scaled_v1,qtfc_v1
```

and remains strict: snapshot-ID sets must match unless `--allow-unpaired` is deliberately requested.

## Research safety invariants

1. Robinhood mutation tools remain outside `READ_ONLY_ALLOWLIST`.
2. F/T/C agents have no Robinhood/MCP/web/function tools.
3. Ticker/company identity is removed at every LLM boundary; C also excludes upstream generated prose.
4. LLM outputs cannot create executable order actions or final portfolio weights.
5. Q/F/T combinations and Critic exposure reduction are deterministic local functions.
6. QTF-SCALE uses one common multiplier and contains no critic cross-sectional information.
7. Every proposal remains `research_only`; all six arms use the same ShadowBroker and benchmark.
8. Interpolated/future-dated OHLCV is excluded from the decision data plane.
9. Each snapshot can enter each shadow ledger once and shadow state is single-writer.
10. Manifest, snapshot, and cycle artifact hashes make protocol/data mutation detectable.
11. Requested-universe exclusions are explicit rather than silent.
12. Future labels live in separate later-created artifacts and never mutate the original snapshot.
13. Rank IC evaluates agent information content separately from portfolio construction.
14. Paired inference uses exact snapshot IDs and supports HAC/block-bootstrap uncertainty estimates.
15. v0.8 still has no Robinhood live-order path.

## Repository layout

```text
src/robinhood_agent/
├── experiment.py       # manifest freeze, QTF-SCALE, coverage, cycle provenance
├── research_cycle.py   # safe/resumable six-arm orchestration
├── outcomes.py         # immutable future return / MAE / MFE labels
├── research_eval.py    # Rank IC + Critic downside calibration
├── inference.py        # HAC + moving-block bootstrap paired inference
├── fundamental.py      # blinded F evidence
├── technical.py        # blinded dimensionless T evidence
├── critic.py           # adverse-risk Critic + asymmetric QTFC policy
├── qf.py               # deterministic Q + F
├── multifactor.py      # deterministic QT / QTF
├── quant.py            # point-in-time features + Q baseline
├── shadow.py           # common local simulator
└── performance.py      # portfolio performance / paired comparisons
```

## Experimental roadmap

```text
Q             deterministic momentum                         v0.4
QF            + blinded fundamental LLM                      v0.5
QT / QTF      + blinded technical / independent F+T          v0.6
QTFC          + asymmetric adversarial critic                v0.7
QTF-SCALE + hardened forward experiment harness              v0.8
QTFCM         statistically promoted memory                  only after enough forward evidence
```

The immediate goal after v0.8 is **not** another agent. Run `primary_v1` consistently and accumulate point-in-time forward observations. Memory should only be introduced after F, T, F+T complementarity, and Critic information value can be measured with enough paired data.
