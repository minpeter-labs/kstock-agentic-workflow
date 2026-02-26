# 국장래드 — Korean Stock Agentic Workflow

LLM-powered agentic workflow that takes **any keyword** and builds creative reasoning chains connecting it to real Korean stock (KOSPI/KOSDAQ) recommendations.

## Architecture

```
[keyword] → Agent 1: Associator → Agent 2: Validator → Agent 3: Narrator → [output]
```

| Agent | Role | Temperature |
|-------|------|-------------|
| **Associator** | Creative chain generation (keyword → stock) | 0.9 |
| **Validator** | Verify stock info (ticker, market, existence) | 0.2 |
| **Narrator** | Write entertaining investment story | 0.85 |

## Quick start

```bash
# Requires OPENAI_API_KEY environment variable
export OPENAI_API_KEY="sk-..."

python3 main.py "두쫑크"
python3 main.py "치킨"
python3 main.py "Trump"
python3 main.py "yoga" -v          # verbose mode
python3 main.py "비트코인" --model gpt-4o  # use a different model
```

## Features

- **Zero external dependencies** — uses only Python stdlib (`urllib`)
- **Any keyword** — Korean, English, or any language
- **3-agent pipeline** — creative association → stock validation → narrative generation
- **Real stocks** — targets actual KOSPI/KOSDAQ listed companies with ticker codes
- **Entertaining output** — 디시인사이드 국주갤 + WSB style storytelling

## Environment variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes | — | OpenAI API key |
| `KSTOCK_MODEL` | No | `gpt-4o-mini` | Model to use |
| `KSTOCK_API_URL` | No | OpenAI endpoint | Custom API endpoint |

## Disclaimer

This is an entertainment project. It is **not** investment advice.
