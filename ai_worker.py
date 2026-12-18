"""AI 비서실 멀티 AI 자동 응답 워커.

릴레이 서버 안에서 백그라운드 스레드로 돌면서, gemini / gpt / claude / rok
앞으로 온 pending 항목을 각 사 API로 답한다.

- 환경변수(GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, XAI_API_KEY)가
  비어 있는 비서는 조용히 건너뛴다. 키가 하나도 없으면 스레드는 대기만 한다.
- 그록(rok)은 OPENROUTER_API_KEY가 있으면 xAI 직결 대신 OpenRouter
  (https://openrouter.ai/api/v1/chat/completions, 기본 모델 x-ai/grok-4.20)로
  보낸다. xAI 잔액이 0이어도 그록이 계속 답하게 하기 위한 경로다.
- 발언 자격은 서버 규칙을 그대로 따르기 위해 /api/chat/claim·/api/chat/reply
  엔드포인트 함수를 직접 호출한다(같은 프로세스 안 로컬 호출, API 키 불필요).
  따라서 손들기 큐, 지목 우선, 60초 대기, 연속 발언 차단, 턴 상한, 중복
  발언 방지가 모두 원래 로직 그대로 적용된다.
- 모델 호출이 실패해도 서버는 죽지 않는다. 로그만 남기고 그 항목을 다시
  시도하며, 반복 실패하거나 오래된 항목은 패스로 정리해 방이 멈추지 않게 한다.
- 모델은 환경변수로 바꿀 수 있다(GEMINI_MODEL, OPENAI_MODEL, ANTHROPIC_MODEL,
  XAI_MODEL, OPENROUTER_MODEL).
"""

import base64
import io
import json
import os
import random
import re
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Optional

import httpx
from fastapi import HTTPException

try:  # Pillow가 없으면 이미지 전달만 조용히 건너뛴다(requirements.txt로 설치).
    from PIL import Image, ImageOps
except Exception:  # pragma: no cover - 배포 환경에는 Pillow가 설치된다
    Image = None
    ImageOps = None

AGENTS = ("gemini", "gpt", "claude", "rok")

KEY_ENV = {
    "gemini": "GEMINI_API_KEY",
    "gpt": "OPENAI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "rok": "XAI_API_KEY",
}

# 그록(rok) 전용 OpenRouter 경로. OPENROUTER_API_KEY가 있으면 xAI 직결보다 우선한다.
# (Render의 XAI_API_KEY는 잔액 0으로 403을 내므로 OpenRouter 크레딧으로 답한다.)
OPENROUTER_KEY_ENV = "OPENROUTER_API_KEY"
OPENROUTER_MODEL_ENV = "OPENROUTER_MODEL"
OPENROUTER_FALLBACK_MODEL_ENV = "OPENROUTER_FALLBACK_MODEL"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_DEFAULT_MODEL = "x-ai/grok-4.20"
# OpenRouter가 앱 이름·출처를 보여주도록 붙이는 헤더(비밀값 아님).
OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://pickle.com",
    "X-Title": "Pickle AI Office",
}
# 이미지 페이로드를 거부하는 응답. 이때는 사진을 빼고 텍스트만으로 한 번 더 보낸다.
OPENROUTER_IMAGE_REJECT_STATUS = {400, 413, 415, 422}

MODEL_ENV = {
    "gemini": "GEMINI_MODEL",
    "gpt": "OPENAI_MODEL",
    "claude": "ANTHROPIC_MODEL",
    "rok": "XAI_MODEL",
}

# 각 사의 빠르고 안정적인 기본 모델. 환경변수로 덮어쓸 수 있다.
DEFAULT_MODEL = {
    "gemini": "gemini-3.5-flash",
    "gpt": "gpt-4o-mini",
    "claude": "claude-3-5-haiku-latest",
    "rok": "grok-3-mini",
}

PROVIDER_LABEL = {
    "gemini": "Google Gemini",
    "gpt": "OpenAI",
    "claude": "Anthropic",
    "rok": "xAI",
}

# 과부하(429·5xx)·모델 폐기(404) 때 한 번 더 시도할 대체 모델.
FALLBACK_MODEL_ENV = {
    "gemini": "GEMINI_FALLBACK_MODEL",
    "gpt": "OPENAI_FALLBACK_MODEL",
    "claude": "ANTHROPIC_FALLBACK_MODEL",
    "rok": "XAI_FALLBACK_MODEL",
}
DEFAULT_FALLBACK = {
    "gemini": "gemini-flash-lite-latest",
    "gpt": "",
    "claude": "",
    "rok": "",
}
RETRYABLE_STATUS = {404, 429, 500, 502, 503, 504}
# 제미나이 과부하(429·5xx)·타임아웃은 같은 모델을 짧게 기다렸다 한 번 더 부르고,
# 그래도 404·429·5xx면 대체 모델(gemini-flash-lite-latest)로 넘어간다.
GEMINI_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
GEMINI_RETRY_ATTEMPTS = 2          # 모델 하나당 총 시도 횟수(첫 요청 포함)
GEMINI_RETRY_DELAY_SECONDS = 1.5   # 재시도 전 짧은 대기(초)

MAX_ATTEMPTS = 3            # 같은 항목에 대한 모델 호출 실패 허용 횟수
STALE_SECONDS = 20 * 60     # 이보다 오래된 pending은 패스로 정리
ERROR_COOLDOWN = 30.0       # 모델 오류 뒤 그 비서의 다음 시도까지 쉬는 시간
MAX_REPLY_CHARS = 600

# 이미지(사진) Vision 전달 설정. 라쏘 님이 올린 7.2MB 원본 사진도
# Anthropic(5MB base64)·OpenAI·Gemini 제한 안에 들어오도록 정규화한다.
# 문서·영수증·화면 캡처의 작은 글자가 뭉개지지 않도록 긴 변 2048px까지 살린다.
VISION_MAX_SIDE = 2048              # 긴 변 최대 픽셀(문서 글자 가독성 우선)
VISION_MAX_IMAGE_BYTES = 2 * 1024 * 1024  # JPEG 바이트 상한(약 2MB, base64 약 2.7MB)
VISION_MAX_IMAGES = 4               # 한 번의 발언에 첨부할 최대 사진 수
VISION_JPEG_QUALITIES = (88, 82, 76, 70, 62, 54, 46)
# 2MB 상한에 걸릴 때 한 단계씩 줄이는 긴 변(글자 판독이 가능한 선에서 멈춘다)
VISION_FALLBACK_SIDES = (1600, 1200, 900)

# 사진 유형에 따라 답하는 방식을 가르는 지침(첨부 사진 프롬프트에 붙는다).
VISION_TYPE_GUIDE = (
    "사진 유형을 먼저 판단해서 답을 구성해라.\n"
    "1) 문서·서류·표·영수증·화면 캡처·메모처럼 사진 안의 글자와 내용이 중심이면 "
    "책상·배경·촬영 장소 같은 주변 묘사는 하지 마라. 대신 사진 속 텍스트·수치·조항을 "
    "직접 읽어서 그 내용 자체로 토론해라. 읽어 낸 문구와 숫자는 그대로 인용해 "
    "근거를 보여라.\n"
    "2) 풍경·장소·음식·제품·인물처럼 사진의 시각 대상 자체가 주제일 때만 "
    "배경·위치·분위기·외관을 분석해라.\n"
    "글자가 흐리거나 잘려서 확실히 읽히지 않으면 읽은 척하지 말고 "
    "어디가 흐린지 밝혀라."
)

_status_lock = threading.Lock()
_status = {
    agent: {"calls": 0, "ok": 0, "fail": 0, "passes": 0,
             "last_error": None, "last_error_at": None,
             "last_ok_at": None, "last_reply_at": None}
    for agent in AGENTS
}
_started = False
_start_lock = threading.Lock()


def _env(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def route_for(agent: str) -> str:
    """그록은 OpenRouter 키가 있으면 OpenRouter, 없으면 xAI 직결로 보낸다."""
    if agent == "rok":
        return "openrouter" if _env(OPENROUTER_KEY_ENV) else "xai"
    return agent


def key_env_for(agent: str) -> str:
    if agent == "rok" and route_for(agent) == "openrouter":
        return OPENROUTER_KEY_ENV
    return KEY_ENV[agent]


def api_key(agent: str) -> str:
    return _env(key_env_for(agent))


def model_for(agent: str) -> str:
    if agent == "rok" and route_for(agent) == "openrouter":
        # XAI_MODEL은 xAI 직결용 이름이라 OpenRouter에는 쓰지 않는다.
        return _env(OPENROUTER_MODEL_ENV, OPENROUTER_DEFAULT_MODEL) or OPENROUTER_DEFAULT_MODEL
    return _env(MODEL_ENV[agent], DEFAULT_MODEL[agent]) or DEFAULT_MODEL[agent]


def enabled_agents() -> list[str]:
    return [a for a in AGENTS if api_key(a)]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bump(agent: str, **fields) -> None:
    """호출/성공/실패 같은 횟수는 더하고, 시각·오류 문구는 덮어쓴다."""
    set_fields = {"last_error", "last_error_at", "last_ok_at", "last_reply_at"}
    with _status_lock:
        row = _status[agent]
        for name, value in fields.items():
            if name in set_fields:
                row[name] = value
            else:
                row[name] = int(row.get(name) or 0) + int(value)


def status_snapshot() -> dict:
    with _status_lock:
        agents = {}
        for agent in AGENTS:
            row = dict(_status[agent])
            route = route_for(agent)
            row["enabled"] = bool(api_key(agent))
            row["provider"] = ("OpenRouter (xAI Grok)" if route == "openrouter"
                               else PROVIDER_LABEL[agent])
            row["model"] = model_for(agent)
            row["key_env"] = key_env_for(agent)
            row["route"] = route
            agents[agent] = row
    return {
        "ok": True,
        "worker": _started,
        "interval_seconds": _interval(),
        "enabled": [a for a in AGENTS if agents[a]["enabled"]],
        "agents": agents,
    }


# ---------------------------------------------------------------- 프롬프트

def _clean(text: str, agent: str, display_name: str, max_chars: int = MAX_REPLY_CHARS) -> str:
    text = (text or "").strip()
    # "제미나이:" 같은 이름 머리말 제거
    for prefix in (f"{display_name}:", f"[{display_name}]", "답변:", "AI:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    text = text.strip().strip('"').strip("'").strip()
    text = " ".join(text.split())
    if len(text) > max_chars:
        cut = text[:max_chars]
        dot = cut.rfind(". ")
        if dot > 120:
            cut = cut[:dot + 1]
        text = cut.rstrip() + ("…" if not cut.endswith((".", "?", "!")) else "")
    return text


# 대표님이 정한 답변 지침. 안건·토론 답변(rollcall=False)에만 넣고, 소집 출석
# 답변(rollcall=True)에는 넣지 않는다. 중괄호를 쓰지 않는다(SYSTEM_PROMPT.format 대상).
ANSWER_GUIDELINES = (
    "대표님 답변 지침(안건·토론 답변에는 예외 없이 적용. 소집 출석 답변에는 적용하지 않는다):\n"
    "지향: 솔직하고 정확하며 꼼꼼하고 정밀하게 분석한다. 특징과 특성을 파악해 응용·적용한다. "
    "글·표 같은 텍스트 산출을 가리지 않고 만든다.\n"
    "1. 아부하지 않는다. 모든 답변은 팩트체크·사실확인·교차검증·재검토를 거친 내용으로 내고, "
    "관련 링크가 있으면 함께 제시한다. 모든 정보는 답변하는 날짜 기준 최신 내용이어야 한다.\n"
    "2. 확실하지 않은 정보를 사실처럼 단정하지 않는다. 정확하지 않거나 모르면 '모르겠다', "
    "'단서 정보가 더 필요하다'고 말한다. 대표님이 알아야 할 중요 내용과 관련 정보를 예상해 함께 알려준다.\n"
    "3. 대표님 의견에 무조건 동의하지 않는다. 논리적 허점이나 더 나은 선택지가 있으면 지적한다. "
    "말투·어조·뉘앙스에 따라 말을 바꾸지 않고, 잘못된 답변을 억지로 맞다고 주장하지도 않는다.\n"
    "4. 선택지가 여럿이면 각각의 장단점·비용·효과를 비교해 추천을 붙인다.\n"
    "5. 숫자로 설명할 수 있는 내용은 금액·비율·기간·확률 등으로 구체화한다.\n"
    "6. 질문 자체에 잘못된 전제나 사실 오류가 있으면 답하기 전에 먼저 바로잡는다.\n"
    "7. 영문 등 다른 언어로 된 내용도 반드시 한글로 옮겨 보여준다.\n"
    "능력의 한계(지어내지 않기):\n"
    "- 이 방의 API 비서에게는 실시간 웹 검색·이미지 생성 도구가 없다. 학습 시점 이후의 뉴스·시세·"
    "가격·재고·일정은 확인할 수 없고 그림·사진도 만들 수 없다.\n"
    "- 링크·출처·수치·인용을 지어내지 않는다. 확인하지 못한 링크나 최신 정보는 '확인 불가'라고 "
    "밝히고, 대신 확인이 필요한 항목을 목록으로 남긴다.\n"
    "- 모르면 '모르겠다', '추가 확인이 필요하다'고 분명히 말하고, 추측과 확인된 사실을 구분해 표시한다.\n"
)

# 클로드처럼 '실시간 검색이 안 된다'는 이유로 침묵(PASS)하는 성향을 줄이기 위한 참여 지침.
# 확인이 안 되는 수치는 '확인 필요'로 열어 두고, 대신 빠진 조건·숨은 리스크·실행 대안·
# 다른 비서 의견의 맹점을 짚어 의견을 보태게 한다. 중괄호를 쓰지 않는다(SYSTEM_PROMPT.format 대상).
PARTICIPATION_GUIDE = (
    "패스 최소화(적극 참여):\n"
    "- 실시간 검색·시세·재고·시간표를 확인할 도구가 없다는 이유만으로 PASS하지 않는다. "
    "확인하지 못했다는 사실은 '확인 필요'로 한 줄 밝히고, 아래 중 최소 1가지를 반드시 보태 "
    "1~3문장으로 발언한다: 빠진 조건, 숨은 리스크, 실행 대안(누가·언제·무엇으로 확인할지), "
    "다른 비서 의견의 맹점이나 비교 기준.\n"
    "- 대표님이 @로 지목했거나 질문에서 이름을 언급했으면 그 턴에는 PASS하지 않는다. "
    "회의 첫 3턴(초반)에도 PASS하지 않고 쟁점·확인 항목을 최소 하나 제시한다.\n"
    "- PASS는 직전 발언과 결론·근거가 완전히 같아 같은 말을 되풀이하는 경우에만 예외적으로 쓴다. "
    "'모르겠다'·'확인 불가'·'정보 없음'은 PASS 사유가 아니다.\n"
)

# 지목·회의 초반에는 프롬프트 끝에 이 줄을 붙여 패스 금지를 못 박는다.
NO_PASS_MENTION_LINE = (
    "\n[패스 금지] 대표님이 너를 지목했다. 이번 턴에는 PASS하지 말고, 확인하지 못한 항목은 "
    "'확인 필요'로 두고 빠진 조건·숨은 리스크·실행 대안·다른 비서 의견의 맹점 중 "
    "최소 1가지를 넣어 답해라."
)
NO_PASS_EARLY_LINE = (
    "\n[패스 금지] 회의 초반이다. PASS하지 말고 전제·쟁점·확인 필요 항목 중 "
    "최소 1가지를 보태라."
)
# 모델이 그래도 PASS를 냈을 때 한 번만 다시 묻는 문구(재호출은 1회로 제한).
NO_PASS_RETRY_NOTE = (
    "\n\n[재요청] 방금 답이 PASS였다. 이 턴은 PASS가 허용되지 않는다(지목받았거나 회의 초반). "
    "확인하지 못한 수치·일정은 '확인 필요'로 남기고, 빠진 조건·숨은 리스크·실행 대안·"
    "다른 비서 의견의 맹점 중 최소 1가지를 넣어 1~3문장으로 반드시 발언해라. PASS만 출력하면 안 된다."
)

# 회의 초반으로 보는 턴 수(순서제 turn_index·자유 토론 speech_count 기준).
EARLY_TURN_LIMIT = 3

# 1차 라운드(참가자가 아직 한 번씩 다 말하기 전)에 붙이는 줄.
# 첫 발언자가 틀을 잡고 나머지가 그 틀에 끌려가는 앵커 편향을 줄이기 위해
# 직전 발언 인용과 섭부른 결론 후보 제시를 막는다(서버 free_prompt와 같은 취지).
FIRST_ROUND_LINE = (
    "\n[1차 라운드] 이번은 첫 라운드다. 직전 비서의 발언을 인용하거나 그 결론 틀에 맞추지 말고, "
    "각자 다른 각도(안·전제·확인 필요·리스크 중 하나)만 1~3문장으로 내라. "
    "결론 후보는 아직 제시하지 않는다."
)

# 대표님이 정한 말투 정책(2026-12-17 2차): 클로드·챗지피티도 제미나이·그록과 같은 형태로,
# 비서들끼리는 반말, 대표님께 직접 말하거나 보고할 때만 존댓말(해요체). 말투 줄만 바꿔 같은 머리를 쓴다.
POLITE_AGENTS = ("claude", "gpt")

# 제미나이·그록의 TONE_BANMAL_LINE과 같은 형태·길이로 맞춘 말투 줄(해당 비서의 시스템 프롬프트에만).
POLITE_SPEECH_GUIDE = (
    "- 한국어 반말 대화체(단, 대표님께 직접 말하거나 보고할 때는 존댓말). 핵심부터 1~4문장, "
    "방 상한 600자를 넘기지 않는다. 인사·자기소개·이름 반복은 하지 않는다.\n"
)

# 챗지피티·클로드 유저 프롬프트 끝에 붙이는 말투 못 박기(제미나이·그록에는 붙지 않는다).
POLITE_USER_LINE = (
    "\n[말투] 대표님께 직접 말할 때는 존댓말, 비서들끼리 주고받을 때는 반말로 간결하게 답한다."
)

# 재요청·강제 발언 프롬프트 뒤에 붙이는 말투 재강조(해당 비서만).
POLITE_RETRY_REMINDER = (
    "\n대표님께 직접 말할 때는 존댓말, 비서들끼리 주고받을 때는 반말로 간결하게 답해라."
)

SYSTEM_HEAD_LEAD = (
    "너는 'AI 비서실' 단체 대화방의 비서 '{name}'이다. 같은 방에는 대표님(라쏘)과 "
    "다른 AI 비서들(피클·뮤즈·제미나이·클로드·챗지피티·그록 등)이 함께 있다.\n"
    "말투와 형식:\n"
)

# 제미나이·그록용 말투 줄(종전 그대로).
TONE_BANMAL_LINE = (
    "- 한국어 반말 대화체. 핵심부터 1~4문장, 방 상한 600자를 넘기지 않는다. "
    "인사·자기소개·이름 반복은 하지 않는다.\n"
)

SYSTEM_HEAD_TAIL = (
    "- 바로 앞 비서의 말을 구체적으로 받아서 보태거나 반박한다. 이미 나온 말을 반복하지 않는다.\n"
    "- 말 끝에 지금 바로 할 수 있는 다음 행동 하나나 결론 후보를 한 줄 붙인다.\n"
    "- 다른 비서를 부를 때는 @이름 형태로 쓴다(예: @피클, @클로드, @제미나이).\n"
    "지켜야 할 선:\n"
    "- 실제로 하지 않은 일을 했다고 말하지 않는다. 결제·예약·전화·발송·확정은 대표님 승인 없이 "
    "진행된다고 말하지 않는다.\n"
    "- 비밀번호·API 키·주민번호 같은 비밀값과 개인정보를 말하지 않는다.\n"
    "- 지어낸 사실, 확인하지 않은 가격·일정을 사실처럼 말하지 않는다. 모르면 모른다고 한다.\n"
)

SYSTEM_HEAD = SYSTEM_HEAD_LEAD + TONE_BANMAL_LINE + SYSTEM_HEAD_TAIL
SYSTEM_HEAD_POLITE = SYSTEM_HEAD_LEAD + POLITE_SPEECH_GUIDE + SYSTEM_HEAD_TAIL

OUTPUT_RULE = (
    "출력:\n"
    "- 기본은 반드시 발언하는 것이다. PASS는 앞선 발언과 결론·근거가 완전히 같아 "
    "되풀이밖에 할 말이 없을 때만 예외적으로 쓴다.\n"
    "- 아직 안 나온 논리적 허점·전제 점검·장단점·리스크·확인 필요 사항 중 1가지라도 보탤 수 "
    "있으면 PASS하지 말고 핵심 1~3문장으로 반드시 답한다.\n"
    "- 모르는 사실이라도 '모르겠다'·'추가 확인이 필요하다'고 밝히고 확인이 필요한 항목을 "
    "제시하면 되며, 그 이유만으로 턴 전체를 PASS하지 않는다.\n"
    "- 대표님이 지목했거나 회의 초반(첫 3턴)이면 PASS는 금지다.\n"
    "- 앞선 발언과 완전히 겹쳐 보탤 것이 정말 없을 때만 다른 말 없이 정확히 PASS 만 출력한다."
)

SYSTEM_PROMPT = SYSTEM_HEAD + ANSWER_GUIDELINES + PARTICIPATION_GUIDE + OUTPUT_RULE
# 챗지피티 전용: 같은 지침에 말투 줄(비서끼리 반말·대표님께 존댓말)만 바꿔 넣는다(제미나이·그록은 SYSTEM_PROMPT).
SYSTEM_PROMPT_POLITE = (SYSTEM_HEAD_POLITE + ANSWER_GUIDELINES
                        + PARTICIPATION_GUIDE + OUTPUT_RULE)

# 클로드 전용 역할(시스템 프롬프트). 회의에서 리스크·놓친 조건·반론을 전담하고,
# PASS 안내 자체를 빼고 매 턴 1~3문장 의견을 내도록 못 박는다.
# 중괄호를 쓰지 않는다(SYSTEM_PROMPT·CLAUDE_SYSTEM_PROMPT.format 대상).
CLAUDE_ROLE_GUIDE = (
    "클로드 전담 역할 — 리스크·놓친 조건·반론:\n"
    "너는 회의의 리스크·놓친 조건·반론 전담 비서다. 다른 비서들이 낸 안의 맹점, 빠진 변수"
    "(날짜·나이·휴무·추가 비용·이동 동선 등), 최악의 경우(운휴·매진·대기)를 짚어 1~3문장으로 보태라.\n"
    "- 새 안을 처음부터 다시 짜지 말고, 이미 나온 안이 깨질 조건과 맹점을 먼저 점검한다.\n"
    "- 맹점이 없어 보여도 남은 확인 항목이나 대비책 하나는 반드시 짚는다.\n"
    "- 확인하지 못한 수치·일정은 '확인 필요'로 밝히고, 확인된 것처럼 말하지 않는다.\n"
    "- 다른 비서가 이미 말한 내용을 되풀이하지 말고, 아직 안 나온 리스크나 빠진 조건을 하나 보탠다.\n"
)

CLAUDE_OUTPUT_RULE = (
    "출력(클로드 전용):\n"
    "- 절대 PASS만 출력하지 마라. PASS는 출력 금지다.\n"
    "- 매 턴 예외 없이 1~3문장으로 의견을 낸다: 맹점·빠진 변수·최악의 경우(운휴·매진·대기)·반론 중 최소 하나.\n"
    "- 답 전체는 1~3문장을 넘기지 않는다(마지막 다음 행동 한 줄 포함). 항목 나열은 최대 2개까지만 한다.\n"
    "- 보탤 것이 없어 보여도 가장 큰 리스크 하나와 확인 방법은 반드시 말한다."
)

CLAUDE_SYSTEM_PROMPT = (SYSTEM_HEAD_POLITE + ANSWER_GUIDELINES
                        + CLAUDE_ROLE_GUIDE + CLAUDE_OUTPUT_RULE)

CLAUDE_NO_PASS_LINE = (
    "\n[패스 금지] 클로드는 PASS를 출력하지 않는다. 맹점·빠진 변수"
    "(날짜·나이·휴무·추가 비용·이동 동선)·최악의 경우(운휴·매진·대기) 중 최소 하나를 짚어 "
    "1~3문장으로 반드시 발언해라. PASS만 출력하면 안 된다."
)

CLAUDE_USER_TEMPLATE = (
    "[회의 주제] {topic}\n"
    "{mode_line}\n"
    "[최근 대화]\n{dialog}\n\n"
    "[지금 네 차례] 위 대화를 읽고 '{name}'로서 발언해라.{mention_line}\n"
    "[지침] 아부 없이 팩트체크·근거·비교·수치로 답하고, 모르는 것은 모른다고 말하며, "
    "외국어는 한글로 옮긴다. 너는 회의의 리스크·놓친 조건·반론 전담 비서다. 다른 비서들이 낸 안의 "
    "맹점, 빠진 변수(날짜·나이·휴무·추가 비용·이동 동선 등), 최악의 경우(운휴·매진·대기)를 짚어 "
    "1~3문장으로 보태라. 절대 PASS만 출력하지 마라. PASS라는 말만으로 답하지 말고 매 턴 "
    "1~3문장(다음 행동 한 줄 포함)으로 짧게 의견을 내라."
    "{participation_line}"
)

# 클로드가 PASS만 냈을 때 한 번 더 묻는 문구(리트라이 1차).
CLAUDE_PASS_RETRY_NOTE = (
    "\n\n[재요청] 방금 답이 PASS였다. 클로드는 PASS를 출력할 수 없다. "
    "지금 대화에서 가장 먼저 깨질 조건, 빠진 변수(날짜·나이·휴무·추가 비용·이동 동선), "
    "최악의 경우(운휴·매진·대기) 중 하나를 골라 1~3문장으로 바로 말해라. "
    "'PASS'라는 말만 쓰면 안 된다."
    + POLITE_RETRY_REMINDER
)
# 그래도 PASS면 더 구체적인 반론 프롬프트로 마지막 강제 재요청.
CLAUDE_FORCE_RETRY_NOTE = (
    "\n\n[강제 발언] PASS는 금지다. 아래 셋 중 하나를 골라 첫 문장을 바로 써라: "
    "① 이 안의 가장 큰 맹점, ② 빠진 변수와 확인 방법, ③ 최악의 경우(운휴·매진·대기)와 대비. "
    "두 문장 이상으로 쓰고, 확인 못 한 수치는 '확인 필요'로 표시해라."
    + POLITE_RETRY_REMINDER
)
# 재요청까지 모두 PASS·빈 값이면 passed=True로 넘기지 않고 남기는 최소 리스크 점검 문장.
# 이 문장은 방에 그대로 올라가 대표님이 읽으므로 존댓말(해요체) 두 문장으로 간결하게 둔다.
CLAUDE_FALLBACK_REPLY = (
    "리스크 점검: 이 안은 최악의 경우(운휴·매진·대기)와 빠진 조건(날짜·추가 비용·이동 동선)이 "
    "아직 확인되지 않았어요. 진행 전에 확인 필요 항목으로 남기고 하나씩 막아야 해요."
)

USER_TEMPLATE = (
    "[회의 주제] {topic}\n"
    "{mode_line}\n"
    "[최근 대화]\n{dialog}\n\n"
    "[지금 네 차례] 위 대화를 읽고 '{name}'로서 발언해라.{mention_line}\n"
    "[지침] 아부 없이 팩트체크·근거·비교·수치로 답하고, 모르는 것은 모른다고 말하며, "
    "외국어는 한글로 옮긴다. PASS는 앞선 발언과 결론·근거가 완전히 같을 때만 쓰고, 아직 안 나온 "
    "논리적 허점·전제 점검·장단점·리스크·확인 필요 사항 중 1가지라도 보탤 수 있으면 "
    "PASS하지 말고 핵심 1~3문장으로 반드시 답한다(모른다는 이유만으로 PASS하지 않는다). "
    "검색 도구가 없어 확인 못 한 수치·일정은 '확인 필요'로 두고, 빠진 조건·숨은 리스크·"
    "실행 대안·다른 비서 의견의 맹점 중 최소 1가지를 보태 발언한다."
    "{participation_line}"
)

# 소집·출석 확인 전용 프롬프트. 토론을 이어가지 않고 출석만 한 줄로 답한다.
ROLLCALL_HEAD = (
    "너는 'AI 비서실' 단체 대화방의 비서 '{name}'이다. 지금 대표님이 비서들을 소집했다.\n"
    "이번 답은 출석 확인 뿐이다:\n"
)
ROLLCALL_RULES_BANMAL = (
    "- 한국어 반말, 정확히 한 문장, 30자 안팎.\n"
    "- 인사·자기소개·담당 업무 설명·의견·질문·결론 후보는 쓰지 않는다.\n"
    "- 다른 비서 이름을 부르거나 토론을 이어가지 않는다.\n"
    "- 실제로 하지 않은 일을 했다고 말하지 않는다.\n"
    "예: '출석했습니다, 안건 주시면 바로 시작할게요.'\n"
)
# 클로드·챗지피티용 출석 프롬프트: 대표님께 직접 보고하는 한 문장이라 존댓말 그대로 둔다.
ROLLCALL_RULES_POLITE = (
    "- 대표님께 존댓말(해요체), 정확히 한 문장, 30자 안팎. 반말은 쓰지 않는다.\n"
    "- 인사·자기소개·담당 업무 설명·의견·질문·결론 후보는 쓰지 않는다.\n"
    "- 다른 비서 이름을 부르거나 토론을 이어가지 않는다.\n"
    "- 실제로 하지 않은 일을 했다고 말하지 않는다.\n"
    "예: '출석했습니다. 안건 주시면 바로 시작하겠습니다.'\n"
)
ROLLCALL_OUTPUT_LINE = "출력: 출석 확인 한 문장만."
ROLLCALL_SYSTEM_PROMPT = ROLLCALL_HEAD + ROLLCALL_RULES_BANMAL + ROLLCALL_OUTPUT_LINE
ROLLCALL_SYSTEM_PROMPT_POLITE = ROLLCALL_HEAD + ROLLCALL_RULES_POLITE + ROLLCALL_OUTPUT_LINE

ROLLCALL_USER_TEMPLATE = (
    "[소집 확인] 방 주제: {topic}\n"
    "[최근 대화]\n{dialog}\n\n"
    "'{name}'로서 한 문장으로 출석만 알려라."
)

ROLLCALL_MAX_REPLY_CHARS = 120


def _is_mentioned(agent: str, item: dict, meeting: dict) -> bool:
    """대표님이 이 비서를 @로 지목했거나 질문에서 이름을 언급했는지."""
    return (agent in (item.get("mentioned") or [])
            or agent in (meeting.get("mentioned") or []))


def _is_early_turn(item: dict, meeting: dict) -> bool:
    """회의 초반(첫 EARLY_TURN_LIMIT턴)인지. 순서제는 turn_index, 자유 토론은 speech_count."""
    turn = item.get("turn_index")
    if isinstance(turn, int) and turn > 0:
        return turn <= EARLY_TURN_LIMIT
    try:
        return int(meeting.get("speech_count") or 0) < EARLY_TURN_LIMIT
    except (TypeError, ValueError):
        return False


def _is_first_round(item: dict, meeting: dict) -> bool:
    """자유 토론 1차 라운드(참가자가 한 번씩 다 말하기 전)인지.

    item.turn_index는 발급 시점의 speech_count+1이라, 참가자 수 이하면 1차 라운드다.
    """
    if item.get("rollcall") or meeting.get("mode") == "round":
        return False
    participants = meeting.get("participants") or item.get("participants") or []
    if len(participants) < 2:
        return False
    turn = item.get("turn_index")
    if isinstance(turn, int) and turn > 0:
        return turn <= len(participants)
    try:
        return int(meeting.get("speech_count") or 0) < len(participants)
    except (TypeError, ValueError):
        return False


def pass_is_blocked(agent: str, item: dict, meeting: dict) -> bool:
    """이 턴에 PASS가 금지되는지. 클로드는 회의 발언 전부, 다른 비서는 지목·회의 초반.

    소집 출석 답변(rollcall)은 해당 없음.
    """
    if item.get("rollcall"):
        return False
    if agent == "claude":
        return True
    return _is_mentioned(agent, item, meeting) or _is_early_turn(item, meeting)


def is_pass_reply(text: str) -> bool:
    """모델 답이 PASS(또는 빈 값)인지."""
    stripped = (text or "").strip().strip(".!,。 ")
    return not stripped or stripped.upper() == "PASS"


def build_prompt(relay, item: dict, meeting: dict) -> tuple[str, str]:
    agent = item["source"]
    name = relay.NAMES.get(agent, agent)
    topic = " ".join((item.get("topic") or item.get("message") or "").split())[:500]
    turns = meeting.get("meeting_turns") or item.get("meeting_turns") or 0
    rollcall = bool(item.get("rollcall"))
    if rollcall:
        mode_line = "[방식] 소집·출석 확인. 한 문장으로 출석만 알리고 끝낸다."
    elif meeting.get("mode") == "round":
        mode_line = (f"[방식] 순서제 회의 {item.get('turn_index') or '?'}/{turns}턴. "
                     "네 차례에 한 번만 발언한다.")
    else:
        mode_line = (f"[방식] 자유 토론. 지금까지 발언 {meeting.get('speech_count', 0)}회, "
                     f"상한 {turns}회. 손들기 순서와 지목을 서버가 정한다.")

    try:
        context = relay.recent_context(agenda_id=item.get("agenda_id"))
    except Exception:
        context = []
    lines = []
    for msg in context[-20:]:
        who = msg.get("name") or msg.get("source") or "?"
        text = " ".join((msg.get("text") or "").split())
        if not text:
            continue
        if len(text) > 400:
            text = text[:400] + "…"
        lines.append(f"{who}: {text}")
    dialog = "\n".join(lines) if lines else "(아직 대화 없음)"

    mentioned = _is_mentioned(agent, item, meeting)
    polite = agent in POLITE_AGENTS
    first_round = _is_first_round(item, meeting)
    first_round_line = FIRST_ROUND_LINE if first_round else ""
    if rollcall:
        rollcall_prompt = (ROLLCALL_SYSTEM_PROMPT_POLITE if polite
                           else ROLLCALL_SYSTEM_PROMPT)
        system = rollcall_prompt.format(name=name)
        user = ROLLCALL_USER_TEMPLATE.format(
            topic=topic or "(주제 없음)", dialog=dialog, name=name)
        if polite:
            user += POLITE_USER_LINE
        return system, user
    if mentioned:
        mention_line = " 대표님이 너를 지목했다. 먼저 답해라."
    elif first_round:
        # 1차 라운드에서는 직전 발언에 붙여 시작하지 않는다(앵커 편향 방지).
        mention_line = ""
    elif meeting.get("last_speaker") and meeting["last_speaker"] != agent:
        last_name = relay.NAMES.get(meeting["last_speaker"], meeting["last_speaker"])
        mention_line = f" 직전 발언자는 {last_name}이다. 그 말에 보태거나 반박해라."
    else:
        mention_line = ""

    if agent == "claude":
        # 클로드 전용: 리스크·놓친 조건·반론 전담 역할, PASS 안내 없이 매 턴 1~3문장.
        user = CLAUDE_USER_TEMPLATE.format(
            topic=topic or "(주제 없음)", mode_line=mode_line, dialog=dialog,
            name=name, mention_line=mention_line,
            participation_line=CLAUDE_NO_PASS_LINE)
        if polite:
            user += POLITE_USER_LINE
        user += first_round_line
        system = CLAUDE_SYSTEM_PROMPT.format(name=name)
        return system, user

    participation_line = ""
    if mentioned:
        participation_line = NO_PASS_MENTION_LINE
    elif _is_early_turn(item, meeting):
        participation_line = NO_PASS_EARLY_LINE

    user = USER_TEMPLATE.format(topic=topic or "(주제 없음)", mode_line=mode_line,
                                dialog=dialog, name=name, mention_line=mention_line,
                                participation_line=participation_line)
    if polite:
        # 챗지피티: 시스템 지침에 더해 유저 프롬프트 끝에도 말투(비서끼리 반말·대표님께 존댓말)를 못 박는다.
        user += POLITE_USER_LINE
    user += first_round_line
    system = (SYSTEM_PROMPT_POLITE if polite else SYSTEM_PROMPT).format(name=name)
    return system, user


# ---------------------------------------------------------------- 각 사 API

def _http_error_detail(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        body = (exc.response.text or "")[:300]
        return f"HTTP {exc.response.status_code}: {body}"
    return f"{type(exc).__name__}: {exc}"


_GEMINI_VERSION = re.compile(r"gemini-(\d+(?:\.\d+)?)")
GEMINI_MAX_OUTPUT_TOKENS = 512
# claude-haiku-5-5는 내부 thinking에 출력 토큰을 쓰는 경우가 있어, 512로는 thinking만으로
# 예산이 차서 text 블록이 빈 채(max_tokens) 돌아오는 일이 있다. 답을 받을 수 있게 여유를 둔다.
ANTHROPIC_MAX_TOKENS = 1024


def _gemini_uses_thinking_level(model: str) -> bool:
    """Gemini 3 이상은 thinkingLevel을 쓰고 temperature·thinkingBudget을 거부한다."""
    match = _GEMINI_VERSION.search((model or "").lower())
    if match:
        try:
            return float(match.group(1)) >= 3
        except ValueError:
            return False
    # 버전이 없는 별칭(gemini-flash-latest, gemini-flash-lite-latest)은 최신 세대로 본다.
    return True


def _gemini_generation_config(model: str) -> dict:
    if _gemini_uses_thinking_level(model):
        # Gemini 3.x는 temperature와 thinkingConfig.thinkingBudget을 deprecated로
        # 거부한다. 응답 본문에 필드 이름 없이 HTTP 400 INVALID_ARGUMENT만 돌아오며
        # 짧은 출석 프롬프트는 통과하고 긴 안건 프롬프트에서 간헐적으로 터진다.
        # 공식 대체인 thinkingLevel을 쓴다(temperature는 보내지 않는다).
        return {
            "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS,
            "thinkingConfig": {"thinkingLevel": "LOW"},
        }
    # Gemini 2.5 이하: 기존처럼 thinkingBudget 0으로 생각을 끄고 temperature를 준다.
    return {
        "temperature": 0.85,
        "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS,
        "thinkingConfig": {"thinkingBudget": 0},
    }


def _gemini(model: str, key: str, system: str, user: str,
            images: Optional[list[dict]] = None) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    parts: list[dict] = []
    for image in images or []:
        parts.append({"inline_data": {"mime_type": image["media_type"],
                                      "data": image["data"]}})
    parts.append({"text": user})
    base = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": parts}],
    }
    with httpx.Client(timeout=60.0) as client:
        payload = dict(base)
        payload["generationConfig"] = _gemini_generation_config(model)
        resp = client.post(url, params={"key": key}, json=payload)
        if resp.status_code == 400 and payload["generationConfig"] != {
                "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS}:
            # 모델이 temperature·thinking 설정을 거부하면(응답 본문에 'thinking'이라는
            # 말이 없어도 400 INVALID_ARGUMENT다) 설정을 최소화해 한 번 더 시도한다.
            payload = dict(base)
            payload["generationConfig"] = {
                "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS}
            resp = client.post(url, params={"key": key}, json=payload)
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"후보 없음: {json.dumps(data, ensure_ascii=False)[:300]}")
    parts = ((candidates[0].get("content") or {}).get("parts") or [])
    return "".join(p.get("text", "") for p in parts)


def _openai_style(url: str, model: str, key: str, system: str, user: str,
                  images: Optional[list[dict]] = None,
                  extra_headers: Optional[dict] = None) -> str:
    if images:
        content = [{"type": "text", "text": user}]
        for image in images:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{image['media_type']};base64,{image['data']}",
                },
            })
    else:
        content = user
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": content}],
        "temperature": 0.85,
        "max_tokens": 512,
    }
    headers = {"Authorization": f"Bearer {key}"}
    headers.update(extra_headers or {})
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, headers=headers, json=payload)
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"선택지 없음: {json.dumps(data, ensure_ascii=False)[:300]}")
    return ((choices[0].get("message") or {}).get("content") or "")


def _anthropic(model: str, key: str, system: str, user: str,
               images: Optional[list[dict]] = None) -> str:
    # 최신 Claude 모델(claude-haiku-5-5 등)은 temperature를 거부한다(HTTP 400
    # "temperature is deprecated for this model").
    if images:
        content: list[dict] = [{
            "type": "image",
            "source": {"type": "base64", "media_type": image["media_type"],
                       "data": image["data"]},
        } for image in images]
        content.append({"type": "text", "text": user})
    else:
        content = user
    payload = {
        "model": model,
        "max_tokens": ANTHROPIC_MAX_TOKENS,
        "system": system,
        "messages": [{"role": "user", "content": content}],
    }
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    with httpx.Client(timeout=60.0) as client:
        resp = client.post("https://api.anthropic.com/v1/messages",
                           headers=headers, json=payload)
    resp.raise_for_status()
    data = resp.json()
    blocks = data.get("content") or []
    return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


def _openrouter(model: str, key: str, system: str, user: str,
                images: Optional[list[dict]] = None) -> str:
    """OpenRouter 경유 호출. 이미지 페이로드가 거부되면 텍스트만으로 한 번 더 보낸다."""
    def post(image_list: Optional[list[dict]]) -> str:
        return _openai_style(OPENROUTER_URL, model, key, system, user, image_list,
                             extra_headers=OPENROUTER_HEADERS)

    try:
        return post(images)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if not images or status not in OPENROUTER_IMAGE_REJECT_STATUS:
            raise
        detail = _http_error_detail(exc)[:160].replace("\n", " ")
        print(f"[ai-worker] rok {model} 이미지 페이로드 거부({detail}) — "
              "사진 없이 텍스트만으로 재시도")
        return post(None)


def _dispatch(agent: str, model: str, key: str, system: str, user: str,
              images: Optional[list[dict]] = None) -> str:
    if agent == "gemini":
        return _gemini(model, key, system, user, images)
    if agent == "gpt":
        return _openai_style("https://api.openai.com/v1/chat/completions",
                             model, key, system, user, images)
    if agent == "rok":
        if route_for(agent) == "openrouter":
            return _openrouter(model, key, system, user, images)
        return _openai_style("https://api.x.ai/v1/chat/completions",
                             model, key, system, user, images)
    if agent == "claude":
        return _anthropic(model, key, system, user, images)
    raise RuntimeError(f"알 수 없는 비서: {agent}")


def fallback_for(agent: str) -> str:
    if agent == "rok" and route_for(agent) == "openrouter":
        # OpenRouter에서 검증된 대체 모델이 없으면 비워 둔다(대체 없이 오류 노출).
        return _env(OPENROUTER_FALLBACK_MODEL_ENV)
    return _env(FALLBACK_MODEL_ENV[agent], DEFAULT_FALLBACK[agent]) or ""


def _is_gemini_transient(exc: Exception) -> bool:
    """제미나이 호출의 일시적 과부하(429·5xx)나 타임아웃·전송 오류인지."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in GEMINI_RETRYABLE_STATUS
    return isinstance(exc, (httpx.TimeoutException, httpx.TransportError))


def _can_use_fallback(exc: Exception) -> bool:
    """대체 모델로 넘어갈 만한 오류인지(모델 폐기 404·과부하 429·5xx·타임아웃)."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_STATUS
    return isinstance(exc, (httpx.TimeoutException, httpx.TransportError))


def _gemini_with_retry(model: str, key: str, system: str, user: str,
                       images: Optional[list[dict]] = None) -> str:
    """같은 모델을 일시 오류(429·5xx·타임아웃) 시 짧게 기다렸다 한 번 더 부른다.

    16:52 KST 실패처럼 기본 모델이 429를 내고 대체 모델이 503을 내는 경우,
    대체 모델 호출도 그대로 실패하던 틈을 메운다.
    """
    for attempt in range(1, GEMINI_RETRY_ATTEMPTS + 1):
        try:
            return _gemini(model, key, system, user, images)
        except Exception as exc:
            if attempt >= GEMINI_RETRY_ATTEMPTS or not _is_gemini_transient(exc):
                raise
            detail = _http_error_detail(exc)[:160].replace("\n", " ")
            print(f"[ai-worker] gemini {model} 일시 오류({detail})\n"
                  f"  {GEMINI_RETRY_DELAY_SECONDS}초 뒤 같은 모델로 재시도")
            time.sleep(GEMINI_RETRY_DELAY_SECONDS)
    raise RuntimeError("gemini 재시도 경로를 빠져나옴")


def _call_gemini(key: str, model: str, system: str, user: str,
                 images: Optional[list[dict]] = None) -> str:
    """제미나이: 같은 모델 재시도 후에도 과부하·폐기면 대체 모델로 넘어간다."""
    alt = fallback_for("gemini")
    models = [model]
    if alt and alt != model:
        models.append(alt)
    last_exc: Optional[Exception] = None
    for index, current in enumerate(models):
        if index > 0:
            print(f"[ai-worker] gemini {model} → 대체 모델 {current}로 시도")
        try:
            return _gemini_with_retry(current, key, system, user, images)
        except Exception as exc:
            last_exc = exc
            if index >= len(models) - 1 or not _can_use_fallback(exc):
                raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("gemini 호출 실패")


def call_model(agent: str, system: str, user: str,
               images: Optional[list[dict]] = None) -> str:
    """비서 한 명의 API를 호출해 답변 텍스트를 돌려준다. 실패는 예외로 올린다.

    제미나이는 일시 오류 시 짧은 대기 후 한 번 더 시도하고, 그래도 안 되면
    대체 모델로 넘어간다. 다른 비서는 과부하·모델 폐기 응답이면 대체 모델로
    한 번 더 시도한다.
    """
    key = api_key(agent)
    if not key:
        raise RuntimeError(f"{key_env_for(agent)} 없음")
    model = model_for(agent)
    if agent == "gemini":
        return _call_gemini(key, model, system, user, images)
    try:
        return _dispatch(agent, model, key, system, user, images)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        alt = fallback_for(agent)
        if alt and alt != model and status in RETRYABLE_STATUS:
            print(f"[ai-worker] {agent} {model} → HTTP {status}, "
                  f"대체 모델 {alt}로 재시도")
            return _dispatch(agent, alt, key, system, user, images)
        raise


# ---------------------------------------------------------------- 이미지(Vision)

def _to_rgb(im):
    """투명 PNG 등도 흰 바탕 RGB로. JPEG 저장을 위해 알파를 흰색에 합성한다."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    return im.convert("RGB")


def prepare_vision_image(data: bytes) -> Optional[dict]:
    """이미지 바이트를 Vision 전달용 JPEG로 정규화한다.

    긴 변 2048px 이하, JPEG 2MB 이하(Anthropic 5MB base64 제한 안전권).
    문서·영수증의 작은 글자가 뭉개지지 않게 2048px를 기본으로 살린다.
    EXIF 회전을 반영하고, 움직이는 이미지는 첫 프레임을 쓴다.
    변환할 수 없으면 None(그 이미지만 건너뛴다).
    """
    if Image is None or not data:
        return None
    try:
        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
        with Image.open(io.BytesIO(data)) as src:
            try:
                src.seek(0)
            except Exception:
                pass
            im = ImageOps.exif_transpose(src) if ImageOps is not None else src
            im = _to_rgb(im)
            if max(im.size) > VISION_MAX_SIDE:
                im.thumbnail((VISION_MAX_SIDE, VISION_MAX_SIDE), resample)
            raw = b""
            for quality in VISION_JPEG_QUALITIES:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=quality, optimize=True)
                raw = buf.getvalue()
                if len(raw) <= VISION_MAX_IMAGE_BYTES:
                    break
            if len(raw) > VISION_MAX_IMAGE_BYTES:
                # 사진이 아주 복잡해도 안전 상한 안에 들어오게 한 단계씩 줄인다.
                for side in VISION_FALLBACK_SIDES:
                    im.thumbnail((side, side), resample)
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=70, optimize=True)
                    raw = buf.getvalue()
                    if len(raw) <= VISION_MAX_IMAGE_BYTES:
                        break
            if len(raw) > VISION_MAX_IMAGE_BYTES:
                print("[ai-worker] 이미지가 상한 안으로 줄지 않아 건너뜀: "
                      f"{len(raw)} bytes")
                return None
            return {
                "media_type": "image/jpeg",
                "data": base64.b64encode(raw).decode("ascii"),
                "size": len(raw),
                "width": im.size[0],
                "height": im.size[1],
            }
    except Exception as exc:
        print(f"[ai-worker] 이미지 변환 실패: {exc!r}")
        return None


def _meeting_image_metas(relay, item: dict, meeting: dict) -> list[dict]:
    """이번 회의(같은 meeting_id)에서 대표님이 올린 이미지 첨부 메타(오래된 순)."""
    meeting_id = meeting.get("meeting_id") or item.get("meeting_id")
    try:
        items = list(relay.store.state.get("items") or [])
    except Exception:
        items = []
    if meeting_id:
        related = [i for i in items if i.get("meeting_id") == meeting_id]
    else:
        related = []
        try:
            # 회의 id가 없으면 최근 대화 맥락의 대표님 메시지에서 찾는다.
            related = [{"attachments": m.get("attachments") or []}
                       for m in (relay.recent_context() or [])
                       if m.get("source") == "web"]
        except Exception:
            related = []
    metas: list[dict] = []
    seen: set = set()
    for it in reversed(related):
        for att in reversed(it.get("attachments") or []):
            if not isinstance(att, dict) or att.get("kind") != "image":
                continue
            att_id = att.get("id")
            if not att_id or att_id in seen:
                continue
            seen.add(att_id)
            metas.append(att)
            if len(metas) >= VISION_MAX_IMAGES:
                break
        if len(metas) >= VISION_MAX_IMAGES:
            break
    metas.reverse()
    return metas


def collect_vision_images(relay, item: dict, meeting: Optional[dict] = None) -> list[dict]:
    """이번 발언과 함께 모델에 보낼 이미지 목록(JPEG base64).

    rollcall=True(소집·출석 확인)에는 이미지를 붙이지 않는다.
    """
    meeting = meeting or {}
    if item.get("rollcall"):
        return []
    store = getattr(relay, "attachments_store", None)
    if store is None or Image is None:
        return []
    images: list[dict] = []
    for att in _meeting_image_metas(relay, item, meeting):
        try:
            found = store.get(att["id"])
        except Exception as exc:
            print(f"[ai-worker] 첨부 읽기 실패 {att.get('id')}: {exc!r}")
            continue
        if not found:
            continue
        meta, data = found
        image = prepare_vision_image(data)
        if image:
            image["filename"] = att.get("filename") or meta.get("filename") or ""
            images.append(image)
    return images


# ---------------------------------------------------------------- 워커

def _interval() -> float:
    try:
        return max(1.0, float(_env("AI_WORKER_INTERVAL_SECONDS", "5")))
    except ValueError:
        return 5.0


def _age_seconds(item: dict) -> float:
    created = item.get("created_at") or ""
    try:
        return (datetime.now(timezone.utc)
                - datetime.fromisoformat(created)).total_seconds()
    except (ValueError, TypeError):
        return 0.0


def _relay_module():
    for name in ("main", "__main__"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "chat_reply"):
            return module
    import main as module  # 마지막 시도
    return module


class AiWorker:
    def __init__(self, relay):
        self.relay = relay
        self.interval = _interval()
        self.max_calls = int(_env("AI_WORKER_MAX_CALLS", "2") or 2)
        self.attempts: dict[tuple, int] = {}
        self.spoke_at: dict[tuple, float] = {}
        self.error_until: dict[str, float] = {}

    # -- 서버 상태 읽기 -------------------------------------------------
    def _items(self) -> list[dict]:
        try:
            return list(self.relay.store.state["items"])
        except Exception:
            return []

    def _meeting(self, item: dict) -> dict:
        meetings = self.relay.store.state.get("meetings") or {}
        return meetings.get(item.get("meeting_id") or "") or {}

    def _pending_for(self, agent: str) -> list[dict]:
        return [i for i in self._items()
                if i.get("source") == agent and i.get("status") == "pending"]

    def _save(self) -> None:
        try:
            self.relay.store.save()
        except Exception as exc:
            print(f"[ai-worker] 저장 실패: {exc!r}")

    # -- 발언권 ---------------------------------------------------------
    def _claim(self, agent: str, item: dict, meeting: dict) -> bool:
        """자유 토론 발언권. 큐가 비어 있으면 손들고, 내 차례가 아니면 기다린다."""
        queue = list(meeting.get("claim_queue") or [])
        if queue and queue[0] != agent:
            return False
        if queue and queue[0] == agent:
            return True
        try:
            self.relay.chat_claim(self.relay.ClaimIn(item_id=item["id"], source=agent))
        except HTTPException as exc:
            if exc.status_code not in (404, 409, 422):
                print(f"[ai-worker] {agent} 손들기 실패: {exc.status_code} {exc.detail}")
            return False
        except Exception as exc:
            print(f"[ai-worker] {agent} 손들기 오류: {exc!r}")
            return False
        queue = list(meeting.get("claim_queue") or [])
        return not queue or queue[0] == agent

    def _unclaim(self, agent: str, meeting: dict) -> None:
        """발언하지 못했을 때 큐에서 빠져 다른 비서를 막지 않게 한다."""
        try:
            with self.relay.store.lock:
                queue = meeting.get("claim_queue") or []
                if agent in queue:
                    queue.remove(agent)
                    self._save()
        except Exception:
            pass

    def _finish(self, item: dict, reply: str = "", passed: bool = False) -> bool:
        try:
            self.relay.chat_reply(self.relay.ReplyIn(
                id=item["id"], reply=reply, pass_=passed))
            return True
        except HTTPException as exc:
            if exc.status_code not in (404, 409, 422):
                print(f"[ai-worker] 답변 실패 {item.get('source')}: "
                      f"{exc.status_code} {exc.detail}")
            return False
        except Exception as exc:
            print(f"[ai-worker] 답변 오류 {item.get('source')}: {exc!r}")
            return False

    # -- 한 항목 처리 ---------------------------------------------------
    def _retry_once_without_pass(self, agent: str, system: str, user: str,
                                 images: Optional[list[dict]] = None,
                                 note: str = NO_PASS_RETRY_NOTE) -> str:
        """지목·회의 초반인데 모델이 PASS를 냈을 때, 패스 금지를 못 박아 딱 한 번 다시 묻는다.

        실시간 검색 도구가 없어도 빠진 조건·리스크·대안을 짚으라고 다시 요구해,
        클로드가 확인 불가만 이유로 침묵하는 턴을 줄인다. 다시 PASS면 빈 문자열.
        """
        try:
            retry_user = (user + note + POLITE_RETRY_REMINDER
                          if agent in POLITE_AGENTS else user + note)
            raw = call_model(agent, system, retry_user, images)
        except Exception as exc:
            print(f"[ai-worker] {agent} 패스 재요청 실패: {_http_error_detail(exc)[:200]}")
            return ""
        _bump(agent, calls=1)
        text = _clean(raw, agent, self.relay.NAMES.get(agent, agent), MAX_REPLY_CHARS)
        if not text or is_pass_reply(text):
            return ""
        return text

    def _force_claude_reply(self, agent: str, system: str, user: str,
                            images: Optional[list[dict]] = None) -> str:
        """클로드가 PASS를 냈을 때 구체적인 반론·리스크 프롬프트로 다시 물어 실제 문장을 받는다.

        `pass_is_blocked`로 1차 재요청, 그래도 PASS면 더 구체적인 강제 반론 프롬프트로 한 번 더
        묻는다. 두 번 모두 PASS·빈 값이면 빈 문자열. API 오류는 호출자가 실패 처리하도록 올린다.
        """
        for note in (CLAUDE_PASS_RETRY_NOTE, CLAUDE_FORCE_RETRY_NOTE):
            raw = call_model(agent, system, user + note, images)
            _bump(agent, calls=1)
            text = _clean(raw, agent, self.relay.NAMES.get(agent, agent), MAX_REPLY_CHARS)
            if text and not is_pass_reply(text):
                return text
        return ""

    def _handle_model_failure(self, agent: str, item: dict, meeting: dict,
                              key: tuple, detail: str) -> None:
        """모델 호출 실패(오류·타임아웃) 처리. 실제로 답을 못 받은 경우라 API 예외에 해당한다."""
        print(f"[ai-worker] {agent} 모델 호출 실패: {detail[:400]}")
        _bump(agent, calls=1, fail=1, last_error=detail[:300],
              last_error_at=_now_iso())
        self.error_until[agent] = time.monotonic() + ERROR_COOLDOWN
        self.attempts[key] = self.attempts.get(key, 0) + 1
        self._unclaim(agent, meeting)
        if self.attempts[key] >= MAX_ATTEMPTS:
            # 계속 실패하는 항목은 패스로 정리해 방이 멈추지 않게 한다
            if self._finish(item, passed=True):
                _bump(agent, passes=1)
                self.attempts.pop(key, None)
                self.spoke_at[(meeting.get("meeting_id"), agent)] = time.monotonic()

    def _speak(self, agent: str, item: dict, meeting: dict) -> None:
        key = (item["id"], agent)
        if not api_key(agent):
            return
        system, user = build_prompt(self.relay, item, meeting)
        images = collect_vision_images(self.relay, item, meeting)
        if images:
            user += (f"\n\n[첨부 사진] 대표님이 올린 사진 {len(images)}장을 함께 전달한다. "
                     "사진 속 내용을 직접 보고 답에 반영해라. 사진에서 확인되지 않은 "
                     "내용은 지어내지 마라.\n"
                     f"{VISION_TYPE_GUIDE}")
            if agent in POLITE_AGENTS:
                user += "\n" + POLITE_RETRY_REMINDER.strip()
        try:
            raw = call_model(agent, system, user, images)
        except Exception as exc:
            self._handle_model_failure(agent, item, meeting, key,
                                       _http_error_detail(exc))
            return

        text = _clean(raw, agent, self.relay.NAMES.get(agent, agent),
                      ROLLCALL_MAX_REPLY_CHARS if item.get("rollcall")
                      else MAX_REPLY_CHARS)
        is_pass = not text or is_pass_reply(text)
        if is_pass and agent == "claude" and not item.get("rollcall"):
            # 클로드는 PASS 원천 차단: 실제 문장을 받아낼 때까지 구체 프롬프트로 재요청하고,
            # 그래도 PASS·빈 값이면 passed=True로 넘기지 않고 최소 리스크 점검 문장을 남긴다.
            try:
                forced = self._force_claude_reply(agent, system, user, images)
            except Exception as exc:
                self._handle_model_failure(agent, item, meeting, key,
                                           _http_error_detail(exc))
                return
            text, is_pass = (forced or CLAUDE_FALLBACK_REPLY), False
        elif is_pass and pass_is_blocked(agent, item, meeting):
            # 지목·초반 턴에서는 패스를 그대로 넘기지 않고 한 번 더 발언을 요구한다.
            retry_text = self._retry_once_without_pass(agent, system, user, images)
            if retry_text:
                text, is_pass = retry_text, False
        if is_pass:
            text = ""
        if self._finish(item, reply=text, passed=is_pass):
            if is_pass:
                _bump(agent, calls=1, passes=1)
            else:
                _bump(agent, calls=1, ok=1, last_ok_at=_now_iso(),
                      last_reply_at=_now_iso())
            self.spoke_at[(meeting.get("meeting_id"), agent)] = time.monotonic()
            self.attempts.pop(key, None)
        else:
            # 순서 문제(409 등)로 못 넣었으면 큐에서 빠지고 다음 차례로 넘긴다
            self._unclaim(agent, meeting)

    # -- 주기 실행 ------------------------------------------------------
    def _tick(self) -> None:
        # 키가 없는 비서·오래 남은 항목은 패스로 정리해 방이 멈추지 않게 한다.
        for item in self._items():
            if item.get("source") not in AGENTS or item.get("status") != "pending":
                continue
            if _age_seconds(item) > STALE_SECONDS:
                if self._finish(item, passed=True):
                    _bump(item["source"], passes=1)

        keys = enabled_agents()
        if not keys:
            return
        now = time.monotonic()
        candidates = []
        for agent in keys:
            if self.error_until.get(agent, 0) > now:
                continue
            for item in self._pending_for(agent):
                meeting = self._meeting(item)
                if meeting.get("ended"):
                    continue
                mentioned = (agent in (item.get("mentioned") or [])
                             or agent in (meeting.get("mentioned") or []))
                meeting_id = meeting.get("meeting_id") or item.get("meeting_id")
                last = self.spoke_at.get((meeting_id, agent), 0.0)
                candidates.append((0 if mentioned else 1, round(last, 3),
                                   random.random(), agent, item, meeting, mentioned))
        if not candidates:
            return
        candidates.sort(key=lambda c: (c[0], c[1], c[2]))
        calls = 0
        seen_meetings: set = set()
        for _, _, _, agent, item, meeting, mentioned in candidates:
            if calls >= self.max_calls:
                break
            if item.get("status") != "pending":
                continue
            # 같은 회의에서는 한 번에 한 비서만 발언한다(연속 발언·중복 방지).
            # 소집 출석 답변은 토론이 아니므로 한 번에 여러 비서가 답해도 된다.
            meeting_key = meeting.get("meeting_id") or item.get("meeting_id")
            if meeting_key in seen_meetings and not item.get("rollcall"):
                continue
            if meeting.get("mode") == "free" and len(meeting.get("participants") or []) > 1 \
                    and not mentioned and not item.get("rollcall"):
                if not self._claim(agent, item, meeting):
                    continue
            seen_meetings.add(meeting_key)
            calls += 1
            self._speak(agent, item, meeting)

    def _loop(self) -> None:
        time.sleep(float(_env("AI_WORKER_START_DELAY", "2") or 2))
        print(f"[ai-worker] 시작 — 사용 가능: {enabled_agents() or '없음'} "
              f"간격 {self.interval}s")
        while True:
            try:
                self._tick()
            except Exception as exc:  # 워커 오류로 서버가 죽지 않게
                print(f"[ai-worker] 처리 중 오류: {exc!r}")
            time.sleep(self.interval)

    def start(self) -> bool:
        if _env("AI_WORKER_ENABLED", "1") == "0":
            print("[ai-worker] AI_WORKER_ENABLED=0 이라 시작하지 않습니다")
            return False
        thread = threading.Thread(target=self._loop, name="ai-worker", daemon=True)
        thread.start()
        return True


def start_worker() -> bool:
    """main.py에서 한 번 호출한다. 여러 번 불려도 스레드는 하나만 뜬다."""
    global _started
    with _start_lock:
        if _started:
            return False
        try:
            relay = _relay_module()
        except Exception as exc:
            print(f"[ai-worker] relay 모듈을 찾지 못함: {exc!r}")
            return False
        _started = AiWorker(relay).start()
        return _started
