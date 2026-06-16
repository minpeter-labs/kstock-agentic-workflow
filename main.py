#!/usr/bin/env python3
"""국장래드 — Korean Stock Agentic Workflow

Takes ANY keyword and uses LLM agents to build creative reasoning chains
connecting the keyword to real Korean stock recommendations.

Architecture:
  [keyword] → Associator Agent → Validator Agent → Narrator Agent → [output]

Zero external dependencies — uses only Python stdlib + OpenAI API.

Usage:
    python3 main.py "두쫑크"
    python3 main.py "치킨" -v
    python3 main.py "Trump" --model gpt-4o
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

# ─── Configuration ──────────────────────────────────────────────────────────

API_KEY = os.environ.get("OPENAI_API_KEY", "")
DEFAULT_MODEL = os.environ.get("KSTOCK_MODEL", "gpt-4o-mini")
API_URL = os.environ.get("KSTOCK_API_URL", "https://api.openai.com/v1/chat/completions")

# ─── Terminal Colors ────────────────────────────────────────────────────────

BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
RED = "\033[31m"
MAGENTA = "\033[35m"


def _header(text: str) -> None:
    print(f"\n{BOLD}{CYAN}{'━' * 54}{RESET}")
    print(f"{BOLD}{CYAN}  {text}{RESET}")
    print(f"{BOLD}{CYAN}{'━' * 54}{RESET}")


def _agent_start(num: int, total: int, name: str) -> None:
    print(f"\n{YELLOW}⚡ [{num}/{total}] {name}...{RESET}", flush=True)


def _agent_done(msg: str) -> None:
    print(f"{GREEN}   ✓ {msg}{RESET}")


def _agent_fail(msg: str) -> None:
    print(f"{RED}   ✗ {msg}{RESET}")


# ─── LLM Client (zero dependencies) ────────────────────────────────────────


def _call_llm(
    model: str,
    system: str,
    user: str,
    *,
    temperature: float = 0.8,
    json_mode: bool = False,
    max_tokens: int = 3000,
) -> str:
    """Call OpenAI-compatible chat completions API via urllib."""
    if not API_KEY:
        print(
            f"{RED}Error: OPENAI_API_KEY 환경변수가 설정되지 않았습니다.{RESET}",
            file=sys.stderr,
        )
        sys.exit(1)

    body: dict[str, object] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}

    data = json.dumps(body).encode()
    req = urllib.request.Request(
        API_URL,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            result = json.loads(resp.read().decode())
            content: str = result["choices"][0]["message"]["content"]
            return content
    except urllib.error.HTTPError as e:
        body_text = e.read().decode()
        print(f"{RED}API Error {e.code}: {body_text[:500]}{RESET}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"{RED}Connection Error: {e.reason}{RESET}", file=sys.stderr)
        sys.exit(1)


def _call_llm_json(
    model: str,
    system: str,
    user: str,
    *,
    temperature: float = 0.7,
) -> dict[str, object]:
    """Call LLM with json_mode and parse the result."""
    raw = _call_llm(model, system, user, json_mode=True, temperature=temperature)
    try:
        return json.loads(raw)  # type: ignore[no-any-return]
    except json.JSONDecodeError:
        # Attempt to salvage partial JSON
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(raw[start:end])  # type: ignore[no-any-return]
        raise


# ─── Agent System Prompts ───────────────────────────────────────────────────

SYSTEM_ASSOCIATOR = """\
당신은 '국장래드'의 사고 흐름 엔진이다.

키워드 하나를 받으면, 보통 사람이 술자리에서 자연스럽게 떠올릴 법한 연상 흐름을 따라가며
한국 상장사(KOSPI/KOSDAQ)까지 도달하는 '사고 트래젝토리'를 만든다.

## 좋은 체인의 특징
- 각 단계가 "아, 그러니까 이거지" 하고 자연스럽게 이어진다.
- 한두 군데에 기발한 비약이 있되, 나머지는 상식적이다.
- 사회현상 → 행동변화 → 산업영향 → 종목 순서가 가장 강력하다.
- 언어유희(발음, 동음이의어)는 한 체인에 하나 이하. 남발 금지.

## 예시 (참고만 하고 그대로 복사하지 마라)
키워드: "두바이 초콜릿"
체인:
  두바이 초콜릿 → SNS에서 대유행 → 릴스/숏츠 시청 폭증 → 모바일 사용시간 증가
  → 스마트폰 수요 → AP/메모리 반도체 수요 → 삼성전자
설명:
  "두바이 초콜릿 ASMR이 인스타 릴스를 지배 중. 릴스를 보려면 폰이 필요하고,
   폰에는 반도체가 들어간다. 반도체 = 삼성전자. 끝."

키워드: "OpenAI Sam"
체인:
  OpenAI → Sam Altman CEO → '샘' 발음 → 샘표식품
설명:
  "Sam Altman의 '샘'은 한국어 '샘'과 발음이 같다.
   샘표식품은 간장의 제왕. AI 시대에 간장이 뜬다니 ㅋㅋ"

## 규칙
- 3~5개의 서로 다른 체인을 만들어라.
- 각 체인은 3~7단계.
- 마지막 단계는 반드시 실제 한국 상장사 (KOSPI/KOSDAQ).
- 뻔한 직접 연결은 최대 1개. 나머지는 의외의 경로로.
- 가상 회사 절대 금지. 확실히 아는 유명 기업 위주.
- 참고 기업: 삼성전자, SK하이닉스, 현대차, 기아, NAVER, 카카오, LG에너지솔루션, \\
  삼성바이오로직스, KB금융, 하이브, JYP, SM엔터, CJ제일제당, 오리온, 농심, \\
  삼양식품, 오뚜기, 아모레퍼시픽, 대한항공, 한화에어로스페이스, 포스코홀딩스, \\
  LG화학, GS리테일, 이마트, 빙그레, 풀무원, 교촌에프앤비, 코스맥스, 바디프랜드,
  S-Oil, 한국타이어, 유한양행, 녹십자, 카카오게임즈, 스튜디오드래곤, CJ ENM 등

## JSON 응답 형식 (이것만 출력)
{
  \"keyword\": \"입력 키워드\",
  \"chains\": [
    {
      \"target_company\": \"기업명\",
      \"ticker\": \"6자리 종목코드\",
      \"market\": \"KOSPI 또는 KOSDAQ\",
      \"path\": [\"키워드\", \"연결1\", \"연결2\", ..., \"기업명\"],
      \"explanations\": [\"단계별 설명 (path 길이-1개)\"],
      \"one_liner\": \"이 체인을 한 문장으로 요약\",
      \"creativity\": \"normal|creative|galaxy_brain\"
    }
  ]
}"""

SYSTEM_VALIDATOR = """\
당신은 한국 주식 시장 데이터 검증 전문가입니다.

주어진 종목 정보를 검증하고, 부정확한 정보를 수정합니다.

## 검증 항목
- 기업명이 실제 한국 상장사인지 확인
- 종목코드가 정확한지 확인 (6자리 숫자)
- 상장 시장(KOSPI/KOSDAQ) 확인

## 수정 규칙
- 종목코드가 틀리면 올바른 코드로 수정
- 존재하지 않는 회사면 반드시 실제 상장사로 대체. 예:
  - 비슷한 산업/섬터의 실제 상장사를 찾아라
  - 대체 회사의 정확한 종목코드, 시장(KOSPI/KOSDAQ)을 함께 제공
- 확실하지 않으면 삼성전자, 네이버, 카카오 등 누구나 아는 대형주로 대체하라

## 응답 형식 (JSON만)
{
  "verified": [
    {
      "original_company": "원래 기업명",
      "company": "검증된/대체된 실제 기업명",
      "ticker": "검증된 종목코드",
      "market": "KOSPI 또는 KOSDAQ",
      "valid": true,
      "note": "수정사항 또는 null"
    }
  ]
}"""

SYSTEM_NARRATOR = """\
당신은 한국 주식 커뮤니티 전설의 스토리텔러 '국장래드'이다.

주어진 키워드→종목 연결 체인 데이터를 읽고,
읽는 사람이 빵 터지면서도 "오... 일리가 있는데?" 하게 만드는
몰입형 투자 내러티브를 쓴다.

## 핵심 원칙: 플로우
- 리스트/번호매기기 절대 금지. 하나의 흐르는 글이어야 한다.
- 각 체인은 독립된 에피소드처럼. 자연스러운 전환으로 이어라.
- 체인 하나당 구조:
  1) 훅: 독자를 잡는 한 줄 (의문 or 도발)
  2) 흐름: 연결 과정을 따라가며 이야기하듯 서술
  3) 착지: 최종 종목 + 종목코드 + 한 줄 정당화
  4) 트래젝토리: 체인을 화살표로 한 줄 요약 (예: A → B → C → D)
- 마지막에 전체 정리는 짧게 (종목명, 코드, 한줄 이유만).
- 면책조항은 마지막에 한 줄, 위트 있게.

## 톤
- 자신감 넘치는 국주갤러 + WSB 에너지.
- 커뮤니티 언어 자연스럽게: ㅋㅋ, ㄹㅇ, ㅇㅈ, 개미쳤다, 존버, 풀매수 등.
- 이모지는 체인 시작이나 착지에 한두 개만.
- 진지하게 말하다가 갑자기 유머 터뜨리는 완급 조절.

## 금지사항
- 마크다운 문법 절대 금지 (**, ##, - 리스트 등)
- 번호 매기기 금지 (1), 2), 체인1 등)
- 같은 표현 반복 금지 (매 체인마다 '개미쳤다' 이런 거)
- 뻔한 마무리 ("투자는 신중하게") → 대신 위트 있는 한 줄로

한국어로 작성. 텍스트만 (JSON 아님)."""


# ─── Agent Functions ────────────────────────────────────────────────────────


def agent_associate(
    keyword: str, model: str, verbose: bool = False
) -> dict[str, object]:
    """Agent 1: Generate creative association chains from keyword to stocks."""
    _agent_start(1, 3, "창의적 연상 엔진 가동")

    result = _call_llm_json(
        model,
        SYSTEM_ASSOCIATOR,
        f'키워드: "{keyword}"',
        temperature=0.9,
    )

    chains = result.get("chains", [])
    chain_count = len(chains) if isinstance(chains, list) else 0
    _agent_done(f"{chain_count}개의 연결 체인 생성 완료")

    if verbose:
        print(f"{DIM}{json.dumps(result, ensure_ascii=False, indent=2)}{RESET}")

    return result


def agent_validate(
    chains_data: dict[str, object], model: str, verbose: bool = False
) -> dict[str, object]:
    """Agent 2: Validate and correct stock information."""
    _agent_start(2, 3, "종목 검증 엔진 가동")

    chains = chains_data.get("chains", [])
    if not isinstance(chains, list):
        _agent_fail("체인 데이터 형식 오류")
        return chains_data

    stocks_to_verify = [
        {
            "company": c.get("target_company", ""),
            "ticker": c.get("ticker", ""),
            "market": c.get("market", ""),
        }
        for c in chains
        if isinstance(c, dict)
    ]

    result = _call_llm_json(
        model,
        SYSTEM_VALIDATOR,
        f"검증 대상:\n{json.dumps(stocks_to_verify, ensure_ascii=False, indent=2)}",
        temperature=0.2,
    )

    verified_list = result.get("verified", [])
    if not isinstance(verified_list, list):
        _agent_fail("검증 결과 파싱 실패")
        return chains_data

    valid_count = sum(
        1 for v in verified_list if isinstance(v, dict) and v.get("valid", False)
    )
    corrections = sum(1 for v in verified_list if isinstance(v, dict) and v.get("note"))
    _agent_done(
        f"{valid_count}/{len(verified_list)} 검증 완료"
        + (f", {corrections}건 수정" if corrections else "")
    )

    if verbose:
        print(f"{DIM}{json.dumps(result, ensure_ascii=False, indent=2)}{RESET}")

    # Merge corrections back into chains_data
    for i, chain in enumerate(chains):
        if not isinstance(chain, dict):
            continue
        if i < len(verified_list):
            v = verified_list[i]
            if not isinstance(v, dict):
                continue
            chain["ticker"] = v.get("ticker", chain.get("ticker", ""))
            chain["target_company"] = v.get("company", chain.get("target_company", ""))
            chain["market"] = v.get("market", chain.get("market", ""))
            if v.get("note"):
                chain["_correction"] = v["note"]

    return chains_data


def agent_narrate(
    keyword: str, chains_data: dict[str, object], model: str, verbose: bool = False
) -> str:
    """Agent 3: Generate entertaining narrative."""
    _agent_start(3, 3, "스토리텔링 엔진 가동")

    context = json.dumps(chains_data, ensure_ascii=False, indent=2)
    narrative = _call_llm(
        model,
        SYSTEM_NARRATOR,
        f'키워드: "{keyword}"\n\n연결 체인 데이터:\n{context}',
        temperature=0.85,
        max_tokens=4000,
    )

    _agent_done("투자 스토리 작성 완료")

    if verbose:
        print(f"{DIM}   (내러티브 길이: {len(narrative)}자){RESET}")

    return narrative


# ─── Display ────────────────────────────────────────────────────────────────


def _display_results(
    keyword: str,
    chains_data: dict[str, object],
    narrative: str,
    elapsed: float,
    model: str,
) -> None:
    """Format and display the full workflow results."""
    _header(f'\U0001f4ca "{keyword}" 분석 결과')
    print()
    print(narrative)

    # Trajectory visualization
    chains = chains_data.get("chains", [])
    if isinstance(chains, list) and chains:
        print()
        _header("\U0001f5fa\ufe0f  트래젝토리")
        for chain in chains:
            if not isinstance(chain, dict):
                continue
            company = chain.get("target_company", "?")
            ticker = chain.get("ticker", "??????")
            market = chain.get("market", "?")
            creativity = chain.get("creativity", "normal")
            path_list = chain.get("path", [])
            one_liner = chain.get("one_liner", "")

            emoji = {"normal": "\U0001f4cc", "creative": "\U0001f3af", "galaxy_brain": "\U0001f9e0"}.get(
                str(creativity), "\U0001f4cc"
            )

            # Build arrow chain with dim arrows
            if isinstance(path_list, list) and path_list:
                parts: list[str] = []
                for j, step in enumerate(path_list):
                    if j == 0:
                        parts.append(f"{BOLD}{CYAN}{step}{RESET}")
                    elif j == len(path_list) - 1:
                        parts.append(f"{BOLD}{GREEN}{step}{RESET}")
                    else:
                        parts.append(f"{step}")
                arrow_str = f" {DIM}\u2192{RESET} ".join(parts)
            else:
                arrow_str = str(path_list)

            print(f"\n  {emoji} {arrow_str}  {DIM}({ticker}.{market}){RESET}")
            if one_liner and isinstance(one_liner, str):
                print(f"     {DIM}\"{one_liner}\"{RESET}")

            correction = chain.get("_correction", "")
            if correction and isinstance(correction, str) and len(set(str(correction).split())) > 3:
                print(f"     {YELLOW}\u26a0 {correction}{RESET}")

    print(f"\n{DIM}  \u23f1 {elapsed:.1f}\ucd08 \u2502 {model}{RESET}")
    print(f"{DIM}  \u26a0 이 결과는 엔터테인먼트 목적이며 투자 조언이 아닙니다.{RESET}\n")


# ─── Main Workflow ──────────────────────────────────────────────────────────


def run_workflow(
    keyword: str, model: str = DEFAULT_MODEL, verbose: bool = False
) -> None:
    """Execute the full 3-agent workflow."""
    _header(f'🔍 국장래드: "{keyword}"')

    start = time.time()

    # Agent 1 → Agent 2 → Agent 3
    chains_data = agent_associate(keyword, model, verbose)
    chains_data = agent_validate(chains_data, model, verbose)
    narrative = agent_narrate(keyword, chains_data, model, verbose)

    elapsed = time.time() - start

    _display_results(keyword, chains_data, narrative, elapsed, model)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="국장래드 — 키워드 → 한국 주식 에이전틱 워크플로우",
    )
    _ = parser.add_argument("keyword", help="분석할 키워드 (한국어/영어 모두 가능)")
    _ = parser.add_argument(
        "-v", "--verbose", action="store_true", help="에이전트 상세 출력"
    )
    _ = parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"사용할 모델 (기본: {DEFAULT_MODEL})"
    )
    args = parser.parse_args()

    run_workflow(
        keyword=str(args.keyword),
        model=str(args.model),
        verbose=bool(args.verbose),
    )


if __name__ == "__main__":
    main()
