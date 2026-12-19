"""AI 비서실 릴레이 테스트.

실행: pip install -r requirements-dev.txt && pytest -q
"""

import os
import sys
import tempfile

# 테스트는 실행 환경의 실제 키에 흔들리지 않게 고정한다.
os.environ["RELAY_SHARED_KEY"] = "test-shared-key"
os.environ.setdefault("GOOGLE_CLIENT_ID", "test-client-id")
os.environ.setdefault("ALLOWED_EMAILS", "boss@example.com")
os.environ.setdefault("RATE_LIMIT_PER_MIN", "10000")
os.environ["STATE_PATH"] = os.path.join(tempfile.mkdtemp(), "state.json")
os.environ.pop("DATABASE_URL", None)  # 테스트는 파일 저장으로 고정

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import main  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(main.app)
API = {"X-API-Key": "test-shared-key"}


@pytest.fixture(autouse=True)
def fresh_state():
    main.store.state = {"items": [], "meetings": {}}
    main.store.save()
    main._agent_message_rate.clear()
    yield


@pytest.fixture()
def session_headers(monkeypatch):
    async def fake_verify(id_token: str) -> dict:
        return {
            "aud": "test-client-id",
            "email": "boss@example.com",
            "email_verified": "true",
        }

    monkeypatch.setattr(main, "verify_google_token", fake_verify)
    resp = client.post("/api/auth/google", json={"id_token": "fake"})
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['session_token']}"}


def send(headers, **kwargs):
    payload = {"message": "테스트 주제"}
    payload.update(kwargs)
    resp = client.post("/api/chat/send", json=payload, headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


def pending(source):
    resp = client.get(f"/api/chat/pending?source={source}", headers=API)
    assert resp.status_code == 200
    return resp.json()["items"]


def reply(item_id, text="의견입니다", consensus=False):
    resp = client.post(
        "/api/chat/reply",
        json={"id": item_id, "reply": text, "consensus": consensus},
        headers=API,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


# ---------------------------------------------------------------- 로그인 게이트

def test_feed_requires_login():
    assert client.get("/api/chat/feed").status_code == 401


def test_send_requires_login():
    assert client.post("/api/chat/send", json={"message": "x"}).status_code == 401


def test_google_auth_rejects_disallowed_email(monkeypatch):
    async def fake_verify(id_token: str) -> dict:
        return {"aud": "test-client-id", "email": "stranger@example.com",
                "email_verified": "true"}

    monkeypatch.setattr(main, "verify_google_token", fake_verify)
    resp = client.post("/api/auth/google", json={"id_token": "fake"})
    assert resp.status_code == 403


def test_google_auth_rejects_wrong_client(monkeypatch):
    async def fake_verify(id_token: str) -> dict:
        return {"aud": "other-client", "email": "boss@example.com",
                "email_verified": "true"}

    monkeypatch.setattr(main, "verify_google_token", fake_verify)
    resp = client.post("/api/auth/google", json={"id_token": "fake"})
    assert resp.status_code == 401


# ---------------------------------------------------------------- 키 인증

def test_agent_api_requires_key():
    assert client.get("/api/chat/signal?source=muse").status_code == 401
    assert client.get(
        "/api/chat/signal?source=muse", headers={"X-API-Key": "wrong"}
    ).status_code == 401


def test_signal_empty():
    resp = client.get("/api/chat/signal?source=muse", headers=API)
    assert resp.json() == {"has_pending": False, "count": 0}


def test_muse_wake_public_boolean_only(session_headers):
    # 키 없이 호출 가능하고, 내용 없이 boolean 두 개만 반환한다
    resp = client.get("/api/chat/muse-wake")
    assert resp.status_code == 200
    assert resp.json() == {"wake": False, "active": False}

    send(session_headers, participants=["muse", "pickle"],
         meeting_turns=4, mode="round")
    resp = client.get("/api/chat/muse-wake")
    assert resp.json() == {"wake": True, "active": True}

    # 뮤즈가 발언해 차례가 넘어가도 회의가 진행 중이면 active는 True
    reply(pending("muse")[0]["id"])
    resp = client.get("/api/chat/muse-wake")
    assert resp.json() == {"wake": False, "active": True}


# ---------------------------------------------------------------- 회의 순환

def test_meeting_rotation_muse_pickle_rok(session_headers):
    result = send(session_headers, participants=["muse", "pickle", "rok"],
                  meeting_turns=4, mode="round")
    assert result["assignee"] == "muse"

    order = []
    for _ in range(4):
        found = [pending(s) for s in ("muse", "pickle", "rok")]
        current = next(items[0] for items in found if items)
        order.append(current["source"])
        out = reply(current["id"])
    assert order == ["muse", "pickle", "rok", "muse"]
    assert out["meeting_ended"] is True
    assert pending("pickle") == []


def test_consensus_ends_meeting_early(session_headers):
    send(session_headers, participants=["muse", "pickle"], meeting_turns=8, mode="round")
    first = pending("muse")[0]
    reply(first["id"])
    second = pending("pickle")[0]
    out = reply(second["id"], text="합의합니다", consensus=True)
    assert out["meeting_ended"] is True
    assert out["next_turn_id"] is None
    assert pending("muse") == []


def test_extend_revives_finished_meeting(session_headers):
    result = send(session_headers, participants=["muse", "pickle"], meeting_turns=2, mode="round")
    reply(pending("muse")[0]["id"])
    out = reply(pending("pickle")[0]["id"])
    assert out["meeting_ended"] is True

    resp = client.post(
        "/api/chat/extend",
        json={"meeting_id": result["meeting_id"], "add_turns": 4},
        headers=session_headers,
    )
    assert resp.status_code == 200
    assert resp.json()["meeting_turns"] == 6
    assert resp.json()["revived_turn_id"]
    # 3턴째는 다시 muse 몫
    assert pending("muse")[0]["turn_index"] == 3


def test_extend_over_max_rejected(session_headers):
    result = send(session_headers, participants=["muse"], meeting_turns=28)
    resp = client.post(
        "/api/chat/extend",
        json={"meeting_id": result["meeting_id"], "add_turns": 4},
        headers=session_headers,
    )
    assert resp.status_code == 422


def test_duplicate_reply_does_not_create_next_turn(session_headers):
    send(session_headers, participants=["muse", "pickle"], meeting_turns=4, mode="round")
    first = pending("muse")[0]
    reply(first["id"])
    out = reply(first["id"], text="중복 답장")
    assert out["duplicate"] is True
    assert len(pending("pickle")) == 1  # 다음 턴은 하나만


def test_meeting_turns_out_of_range_422(session_headers):
    for bad in (0, 31):
        resp = client.post(
            "/api/chat/send",
            json={"message": "x", "meeting_turns": bad},
            headers=session_headers,
        )
        assert resp.status_code == 422


def test_one_on_one_target(session_headers):
    result = send(session_headers, target="rok", meeting_turns=1)
    assert result["delivered_to"] == ["rok"]
    item = pending("rok")[0]
    assert item["target"] == "rok"
    out = reply(item["id"])
    assert out["meeting_ended"] is True


def test_feed_and_ack(session_headers):
    send(session_headers, participants=["muse"], meeting_turns=1)
    reply(pending("muse")[0]["id"], text="답변")
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    sources = [i["source"] for i in feed["items"]]
    # 1턴 상한 도달로 자동 결론 카드가 함께 남는다.
    assert sources == ["web", "muse", "muse"]
    assert feed["items"][1]["reply"] == "답변"
    assert feed["items"][2]["kind"] == "conclusion"

    ids = [i["id"] for i in feed["items"]]
    resp = client.post("/api/chat/ack", json={"ids": ids}, headers=session_headers)
    assert resp.status_code == 200
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    assert all(i["acked"] for i in feed["items"])


# ---------------------------------------------------------------- 자유 토론

def claim(meeting_id, source):
    resp = client.post("/api/chat/claim",
                       json={"meeting_id": meeting_id, "source": source},
                       headers=API)
    assert resp.status_code == 200, resp.text
    return resp.json()


def pass_reply(item_id):
    resp = client.post("/api/chat/reply",
                       json={"id": item_id, "pass": True}, headers=API)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_free_delivers_to_all_participants(session_headers):
    result = send(session_headers, participants=["muse", "pickle", "rok"])
    assert result["mode"] == "free"
    assert sorted(result["delivered_to"]) == ["muse", "pickle", "rok"]
    for s in ("muse", "pickle", "rok"):
        assert len(pending(s)) == 1


def test_free_pass_recorded_and_all_pass_ends(session_headers):
    send(session_headers, participants=["muse", "pickle"])
    out = pass_reply(pending("muse")[0]["id"])
    assert out["passed"] is True
    assert out["meeting_ended"] is False
    out = pass_reply(pending("pickle")[0]["id"])
    assert out["meeting_ended"] is True


def test_claim_order_speech(session_headers):
    result = send(session_headers, participants=["muse", "pickle", "rok"])
    mid = result["meeting_id"]
    assert claim(mid, "pickle")["position"] == 1
    assert claim(mid, "muse")["position"] == 2
    # 큐 맨 앞이 아닌 muse 발언은 차단
    resp = client.post("/api/chat/reply",
                       json={"id": pending("muse")[0]["id"], "reply": "먼저 말할래"},
                       headers=API)
    assert resp.status_code == 409
    # pickle 발언 후 다음 차례 muse
    out = reply(pending("pickle")[0]["id"], text="피클 의견")
    assert out["claim_queue"] == ["muse"]
    out = reply(pending("muse")[0]["id"], text="뮤즈 의견")
    assert out["speech_count"] == 2


def test_claim_queue_prefers_least_spoken(session_headers, monkeypatch):
    """대표님 승인(2026-12-18): 발언이 적은 비서가 큐 맨 앞으로 간다."""
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    result = send(session_headers, participants=["muse", "pickle", "rok"])
    mid = result["meeting_id"]
    # 피클 2회 발언, 뮤즈 1회, 록미서 0회
    reply(pending("pickle")[0]["id"], text="피클 첫 발언")
    reply(pending("muse")[0]["id"], text="뮤즈 발언")
    reply(pending("pickle")[0]["id"], text="피클 두 번째 발언")
    out = claim(mid, "pickle")
    assert out["speech_counts"]["pickle"] == 2
    assert out["speech_counts"]["muse"] == 1
    assert out["speech_counts"]["rok"] == 0
    # 손든 순서는 피클이 먼저지만, 발언이 적은 록미서가 앞선다
    out = claim(mid, "rok")
    assert out["claim_queue"] == ["rok", "pickle"]
    assert out["position"] == 1  # 발언이 적은 록미서가 먼저


def test_mention_priority_over_claim(session_headers):
    result = send(session_headers, message="@록비서 이거 어떻게 봐?",
                  participants=["muse", "pickle", "rok"])
    assert result["mentioned"] == ["rok"]
    claim(result["meeting_id"], "pickle")
    # 지목받은 rok는 손들기 없이 큐보다 먼저 발언 가능
    out = reply(pending("rok")[0]["id"], text="록비서 의견")
    assert out["speech_count"] == 1


def test_free_speech_when_queue_empty_after_wait(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    send(session_headers, participants=["muse", "pickle"])
    out = reply(pending("muse")[0]["id"], text="손 안 들고 발언")
    assert out["speech_count"] == 1


def test_speech_without_claim_blocked_during_wait(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "60")
    send(session_headers, participants=["muse", "pickle"], meeting_turns=8)
    # 두 비서 모두 발언 0회 → 60초 대기 면제로 먼저 한 번씩 발언한다.
    reply(pending("muse")[0]["id"], text="뮤즈 첫 발언")
    reply(pending("pickle")[0]["id"], text="피클 첫 발언")
    # 이제 muse는 발언 1회 — 손들기 없이 60초 안에 다시 말하면 409
    resp = client.post("/api/chat/reply",
                       json={"id": pending("muse")[0]["id"], "reply": "끼어들기"},
                       headers=API)
    assert resp.status_code == 409


def test_zero_speech_speaks_without_wait_when_queue_empty(session_headers, monkeypatch):
    """대표님 승인(2026-12-18): 발언 0회 비서는 큐가 비어 있으면 60초 대기 면제."""
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "60")
    send(session_headers, participants=["muse", "pickle"], meeting_turns=8)
    # 회의 시작 직후에도 발언 0회 muse는 대기 없이 바로 발언 가능
    out = reply(pending("muse")[0]["id"], text="뮤즈 첫 발언")
    assert out["speech_count"] == 1
    # 직전 활동 직후에도 발언 0회 pickle은 큐가 비어 있으므로 바로 발언 가능
    out = reply(pending("pickle")[0]["id"], text="피클 첫 발언")
    assert out["speech_count"] == 2


def test_spoken_agent_still_waits_when_queue_empty(session_headers, monkeypatch):
    """발언 1회 이상 비서는 큐가 비어 있어도 60초가 지나지 않으면 409 대기."""
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "60")
    send(session_headers, participants=["muse", "pickle"], meeting_turns=8)
    reply(pending("muse")[0]["id"], text="뮤즈 첫 발언")
    reply(pending("pickle")[0]["id"], text="피클 첫 발언")
    # 뮤즈는 발언 1회. 직전 발언자는 pickle이라 연속 발언 차단이 아닌 대기 규칙으로 막힌다.
    assert len(pending("muse")) == 1
    resp = client.post("/api/chat/reply",
                       json={"id": pending("muse")[0]["id"], "reply": "바로 재발언"},
                       headers=API)
    assert resp.status_code == 409
    assert "대기" in resp.json()["detail"]


def test_consecutive_speech_blocked(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    result = send(session_headers, participants=["muse", "pickle"])
    reply(pending("muse")[0]["id"], text="첫 발언")
    # 대표님 개입으로 muse에게 다시 pending이 생겨도 연속 발언은 차단
    client.post("/api/chat/send",
                json={"message": "계속해", "meeting_id": result["meeting_id"]},
                headers=session_headers)
    # 개입은 연속 제한을 해제하므로, 개입 없이 검증: pickle 발언 후 muse 재발언은 허용
    reply(pending("pickle")[0]["id"], text="피클 발언")
    out = reply(pending("muse")[0]["id"], text="뮤즈 후속")
    assert out["speech_count"] == 3


def test_consecutive_speech_blocked_without_intervention(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    send(session_headers, participants=["muse", "pickle", "rok"])
    reply(pending("muse")[0]["id"], text="첫 발언")
    # muse의 옛 pending은 없지만, 새 지시 없이 muse가 다시 말할 경로는 없음.
    # pickle이 발언하면 muse에게 후속 pending이 생기고, 그 전 muse 발언 시도는 불가.
    assert pending("muse") == []
    reply(pending("pickle")[0]["id"], text="피클 발언")
    assert len(pending("muse")) == 1


def test_free_consensus_and_cap_end(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    send(session_headers, participants=["muse", "pickle"], meeting_turns=2)
    reply(pending("muse")[0]["id"], text="의견1")
    out = reply(pending("pickle")[0]["id"], text="의견2")
    assert out["meeting_ended"] is True  # 발언 상한 도달

    send(session_headers, participants=["muse", "pickle"], meeting_turns=12)
    out = reply(pending("muse")[0]["id"], text="합의", consensus=True)
    assert out["meeting_ended"] is True


def test_free_extend_and_end_button(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    result = send(session_headers, participants=["muse", "pickle"],
                  meeting_turns=1)
    out = reply(pending("muse")[0]["id"], text="의견")
    assert out["meeting_ended"] is True
    resp = client.post("/api/chat/extend",
                       json={"meeting_id": result["meeting_id"], "add_turns": 4},
                       headers=session_headers)
    assert resp.status_code == 200
    assert resp.json()["meeting_turns"] == 5
    assert pending("pickle")  # 연장으로 다시 전달
    resp = client.post("/api/chat/end",
                       json={"meeting_id": result["meeting_id"]},
                       headers=session_headers)
    assert resp.json()["meeting_ended"] is True
    assert pending("pickle") == []


# ---------------------------------------------------------------- 참가자 확장 (9명)

NEW_AGENTS = ["click", "butjjang", "bird", "gemini", "claude", "gpt"]


def test_new_agents_signal_and_pending():
    for source in NEW_AGENTS:
        resp = client.get(f"/api/chat/signal?source={source}", headers=API)
        assert resp.status_code == 200, (source, resp.text)
        assert resp.json()["has_pending"] is False
        assert pending(source) == []


def test_new_agents_meeting_delivery_and_reply(session_headers):
    send(session_headers, participants=NEW_AGENTS, mode="free")
    for source in NEW_AGENTS:
        items = pending(source)
        assert len(items) == 1, source
    # 지목 없이 손들기 후 발언
    item = pending("gemini")[0]
    resp = client.post(
        "/api/chat/claim",
        json={"meeting_id": item["meeting_id"], "source": "gemini"},
        headers=API,
    )
    assert resp.status_code == 200, resp.text
    reply(item["id"], "제미나이 의견입니다")


def test_new_agents_mention_aliases(session_headers):
    send(
        session_headers,
        message="@클릭 @붓짱 @버드 @제미나이 @클로드 @챗지피티 의견 주세요",
        participants=NEW_AGENTS,
        mode="free",
    )
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    mentioned = set()
    for entry in feed["items"]:
        mentioned.update(entry.get("mentioned") or [])
    assert set(NEW_AGENTS) <= mentioned


def test_new_agent_one_on_one(session_headers):
    send(session_headers, participants=["claude"], target="claude", meeting_turns=1)
    items = pending("claude")
    assert len(items) == 1
    assert pending("gpt") == []


# ---------------------------------------------------------------- 비우기·요약

def test_clear_requires_login():
    assert client.post("/api/chat/clear").status_code == 401


def test_clear_hides_feed_but_preserves_originals(session_headers):
    send(session_headers, participants=["muse", "pickle"])
    assert pending("muse")
    resp = client.post("/api/chat/clear", headers=session_headers)
    assert resp.status_code == 200
    assert resp.json()["hidden_items"] >= 3
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    assert feed["items"] == []
    assert feed["hidden_count"] >= 3
    # 원본은 에이전트 피드에 그대로 남고, 진행 중 회의도 이어진다
    agent_feed = client.get("/api/chat/agent-feed", headers=API).json()
    assert len(agent_feed["items"]) >= 3
    assert feed["active_meetings"]
    assert pending("muse") and pending("pickle")


def test_summarize_requires_login():
    assert client.post("/api/chat/summarize").status_code == 401


def test_summarize_empty_conversation_422(session_headers):
    resp = client.post("/api/chat/summarize", headers=session_headers)
    assert resp.status_code == 422


def test_summarize_delivers_transcript_to_muse(session_headers):
    send(session_headers, message="신제품 가격 정하자", participants=["muse"],
         meeting_turns=1)
    reply(pending("muse")[0]["id"], text="9만9천원 제안합니다")
    resp = client.post("/api/chat/summarize", headers=session_headers)
    assert resp.status_code == 200, resp.text
    assert resp.json()["duplicate"] is False
    items = pending("muse")
    assert len(items) == 1
    assert items[0]["kind"] == "summary"
    assert "신제품 가격 정하자" in items[0]["message"]
    assert "9만9천원 제안합니다" in items[0]["message"]
    assert "대표님" in items[0]["message"]


def test_summarize_duplicate_guard(session_headers):
    send(session_headers, participants=["muse"], meeting_turns=1)
    reply(pending("muse")[0]["id"])
    first = client.post("/api/chat/summarize", headers=session_headers).json()
    second = client.post("/api/chat/summarize", headers=session_headers).json()
    assert second["duplicate"] is True
    assert second["id"] == first["id"]
    assert len(pending("muse")) == 1


def test_summary_reply_appears_in_feed_as_card(session_headers):
    send(session_headers, participants=["muse"], meeting_turns=1)
    reply(pending("muse")[0]["id"], text="의견")
    client.post("/api/chat/summarize", headers=session_headers)
    summary_item = pending("muse")[0]
    reply(summary_item["id"], text="## 핵심 요약\n- 정리 완료")
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    cards = [i for i in feed["items"] if i.get("kind") == "summary"]
    assert len(cards) == 1
    assert cards[0]["reply"].startswith("## 핵심 요약")
    assert feed["active_meetings"] == []


# ---------------------------------------------------------------- Postgres 저장

def _fake_psycopg_modules(db):
    """실제 DB 없이 PostgresStore를 검증하는 가짜 psycopg."""
    import types

    class FakeCursor:
        def fetchone(self):
            return (db["data"],) if "data" in db else None

    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params=None):
            if sql.startswith("INSERT INTO state"):
                db["data"] = params[0]
            return FakeCursor()

    psycopg = types.ModuleType("psycopg")
    psycopg.connect = lambda url, **kw: FakeConn()
    types_mod = types.ModuleType("psycopg.types")
    json_mod = types.ModuleType("psycopg.types.json")
    json_mod.Jsonb = lambda value: value
    return {"psycopg": psycopg, "psycopg.types": types_mod,
            "psycopg.types.json": json_mod}


def test_postgres_store_persists_across_instances(monkeypatch):
    db = {}
    for name, mod in _fake_psycopg_modules(db).items():
        monkeypatch.setitem(sys.modules, name, mod)
    store1 = main.PostgresStore("postgresql://fake/db")
    assert store1.state["items"] == [] and store1.state["meetings"] == {}
    assert store1.state["agendas"] == []
    store1.state["items"].append({"id": "x", "status": "done", "acked": True})
    store1.save()
    # 재배포 시뮬레이션: 새 인스턴스가 같은 DB에서 복원
    store2 = main.PostgresStore("postgresql://fake/db")
    assert [i["id"] for i in store2.state["items"]] == ["x"]
    assert store2.backend == "postgres"


def test_make_store_falls_back_without_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert isinstance(main.make_store(), main.FileStore)


def test_healthz_reports_storage():
    resp = client.get("/healthz")
    assert resp.json()["ok"] is True
    assert resp.json()["storage"] in ("file", "postgres")


# ---------------------------------------------------------------- 맥락 전달·에이전트 피드

def test_pending_includes_recent_context(session_headers):
    send(session_headers, message="첫 안건입니다",
         participants=["muse"], target="muse", meeting_turns=1)
    reply(pending("muse")[0]["id"], "뮤즈 의견입니다")
    send(session_headers, message="두 번째 안건입니다",
         participants=["pickle"], target="pickle", meeting_turns=1)
    resp = client.get("/api/chat/pending?source=pickle", headers=API)
    assert resp.status_code == 200
    context = resp.json()["context"]
    # 첫 회의는 1턴 상한으로 끝나 자동 결론 카드가 맥락에 함께 남는다.
    assert [(c["source"], c["text"]) for c in context[:2]] == [
        ("web", "첫 안건입니다"),
        ("muse", "뮤즈 의견입니다"),
    ]
    assert context[2]["name"] == "결론 카드"
    assert "턴 상한" in context[2]["text"]
    assert (context[3]["source"], context[3]["text"]) == (
        "web", "두 번째 안건입니다")
    assert context[0]["name"] == "대표님"
    assert context[1]["name"] == "뮤즈"
    assert all(c["at"] for c in context)


def test_pending_context_capped_at_20(session_headers):
    for n in range(25):
        send(session_headers, message=f"지시 {n}",
             participants=["muse"], target="muse", meeting_turns=1)
    resp = client.get("/api/chat/pending?source=muse", headers=API)
    context = resp.json()["context"]
    assert len(context) == 20
    assert context[0]["text"] == "지시 5"
    assert context[-1]["text"] == "지시 24"


def test_pending_context_excludes_pass_and_pending(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    send(session_headers, message="토론 주제",
         participants=["muse", "pickle"], meeting_turns=12)
    muse_item = pending("muse")[0]
    resp = client.post("/api/chat/reply",
                       json={"id": muse_item["id"], "pass": True}, headers=API)
    assert resp.status_code == 200
    context = client.get("/api/chat/pending?source=pickle",
                         headers=API).json()["context"]
    # 패스와 답변 대기 항목은 맥락에서 제외, 대표님 지시만 남는다
    assert [(c["source"], c["text"]) for c in context] == [("web", "토론 주제")]


def test_agent_feed_requires_api_key():
    assert client.get("/api/chat/agent-feed").status_code == 401
    assert client.get("/api/chat/agent-feed",
                      headers={"X-API-Key": "wrong"}).status_code == 401


def test_agent_feed_matches_session_feed(session_headers):
    send(session_headers, message="피드 확인 주제",
         participants=["muse", "pickle"], meeting_turns=12)
    session_feed = client.get("/api/chat/feed", headers=session_headers).json()
    agent_feed = client.get("/api/chat/agent-feed", headers=API).json()
    assert agent_feed == session_feed
    assert agent_feed["active_meetings"]


# ---------------------------------------------------------------- 주도 발언

def agent_message(source="muse", message="참여했습니다!", headers=API):
    return client.post(
        "/api/chat/agent-message",
        json={"source": source, "message": message},
        headers=headers,
    )


def test_agent_message_requires_api_key():
    assert agent_message(headers={}).status_code == 401
    assert agent_message(headers={"X-API-Key": "wrong"}).status_code == 401


def test_agent_message_rejects_unknown_source_and_empty():
    assert agent_message(source="web").status_code == 422
    assert agent_message(message="   ").status_code == 422


def test_agent_message_standalone_appears_in_feed(session_headers):
    resp = agent_message(message="대표님, 뮤즈 참여했습니다!")
    assert resp.status_code == 200, resp.text
    assert resp.json()["meeting_id"] is None
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    item = feed["items"][-1]
    assert item["source"] == "muse"
    assert item["reply"] == "대표님, 뮤즈 참여했습니다!"
    assert item["status"] == "done" and item["replied_at"]


def test_agent_message_joins_active_meeting(session_headers):
    sent = send(session_headers, message="대화에 참여해!!",
                participants=["muse", "pickle"])
    resp = agent_message(source="pickle", message="피클도 왔습니다 @뮤즈")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["meeting_id"] == sent["meeting_id"]
    assert body["speech_count"] == 1
    assert body["meeting_ended"] is False
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    item = [i for i in feed["items"] if i["id"] == body["id"]][0]
    assert item["meeting_id"] == sent["meeting_id"]
    assert item["mentioned"] == ["muse"]
    active = feed["active_meetings"][0]
    assert active["speech_count"] == 1
    assert active["mentioned"] == ["muse"]


def test_agent_message_non_participant_stays_standalone(session_headers):
    send(session_headers, participants=["muse", "pickle"])
    resp = agent_message(source="rok", message="록비서 인사드립니다")
    assert resp.status_code == 200
    assert resp.json()["meeting_id"] is None


def test_agent_message_rate_limited_per_source():
    for _ in range(5):
        assert agent_message().status_code == 200
    resp = agent_message()
    assert resp.status_code == 429
    assert resp.headers.get("Retry-After")
    # 다른 비서는 영향 없음
    assert agent_message(source="pickle").status_code == 200


# ---------------------------------------------------------------- 결론 카드

def test_conclusion_requires_api_key():
    resp = client.post("/api/chat/conclusion", json={"decided": ["결정"]})
    assert resp.status_code == 401


def test_conclusion_rejects_empty():
    resp = client.post("/api/chat/conclusion", json={"decided": [], "held": []},
                       headers=API)
    assert resp.status_code == 422


def test_conclusion_unknown_meeting_404():
    resp = client.post("/api/chat/conclusion",
                       json={"meeting_id": "nope", "decided": ["결정"]},
                       headers=API)
    assert resp.status_code == 404


def test_conclusion_recorded_and_latest_in_feed(session_headers):
    data = send(session_headers, message="운영안 회의")
    mid = data["meeting_id"]
    resp = client.post("/api/chat/conclusion", headers=API, json={
        "meeting_id": mid, "source": "muse",
        "decided": ["결론 카드 고정", "기본 참석 전원"],
        "held": ["이모티콘 댓글"],
        "owners": {"결론 카드 UI": "뮤즈", "서버 저장": "록비서"},
        "approval_needed": True,
    })
    assert resp.status_code == 200, resp.text
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    latest = feed["latest_conclusion"]
    assert latest["decided"] == ["결론 카드 고정", "기본 참석 전원"]
    assert latest["held"] == ["이모티콘 댓글"]
    assert latest["owners"]["결론 카드 UI"] == "뮤즈"
    assert latest["approval_needed"] is True
    assert latest["meeting_id"] == mid
    # agent-feed도 동일
    agent_feed = client.get("/api/chat/agent-feed", headers=API).json()
    assert agent_feed["latest_conclusion"]["id"] == latest["id"]
    # 피드 항목으로도 기록
    cards = [i for i in feed["items"] if i.get("kind") == "conclusion"]
    assert len(cards) == 1


def test_conclusion_objections_and_unknowns(session_headers):
    """대표님 승인(2026-12-18): 반대·미확인을 별도 칸에 저장해야 한다."""
    data = send(session_headers, message="역할 배분 회의")
    mid = data["meeting_id"]
    resp = client.post("/api/chat/conclusion", headers=API, json={
        "meeting_id": mid, "source": "muse",
        "decided": ["역할 고정"],
        "held": [],
        "objections": ["종합 투표로 종료하는 안"],
        "unknowns": ["이미지 생성 가능 여부"],
    })
    assert resp.status_code == 200, resp.text
    latest = resp.json()["latest_conclusion"]
    assert latest["objections"] == ["종합 투표로 종료하는 안"]
    assert latest["unknowns"] == ["이미지 생성 가능 여부"]
    feed = client.get("/api/chat/agent-feed", headers=API).json()
    assert feed["latest_conclusion"]["objections"] == ["종합 투표로 종료하는 안"]
    # 카드 하나만으로도 기록 가능(반대만 있어도 422 아님)
    resp = client.post("/api/chat/conclusion", headers=API,
                       json={"meeting_id": mid, "objections": ["반대만 있는 카드"]})
    assert resp.status_code == 200, resp.text


def test_conclusion_without_new_fields_stays_compatible(session_headers):
    """기존 방식으로 만든 카드도 그대로 읽혀야 한다(하위 호환)."""
    data = send(session_headers, message="하위 호환")
    resp = client.post("/api/chat/conclusion", headers=API, json={
        "meeting_id": data["meeting_id"], "decided": ["기존 카드"],
    })
    assert resp.status_code == 200, resp.text
    latest = resp.json()["latest_conclusion"]
    assert latest["objections"] == []
    assert latest["unknowns"] == []


def test_conclusion_approval_needed_string(session_headers):
    resp = client.post("/api/chat/conclusion", headers=API, json={
        "decided": ["진행"], "approval_needed": "예산 승인 필요",
    })
    assert resp.status_code == 200
    assert resp.json()["latest_conclusion"]["approval_needed"] == "예산 승인 필요"


def test_ended_meeting_conclusion_missing_flag(session_headers):
    data = send(session_headers, message="카드 없는 회의")
    mid = data["meeting_id"]
    client.post("/api/chat/end", json={"meeting_id": mid},
                headers=session_headers)
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    ended = [m for m in feed["ended_meetings"] if m["meeting_id"] == mid]
    assert ended and ended[0]["conclusion_missing"] is True
    assert feed["latest_conclusion"] is None
    # 카드 작성 후 플래그 해제
    client.post("/api/chat/conclusion", headers=API,
                json={"meeting_id": mid, "decided": ["결정"]})
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    ended = [m for m in feed["ended_meetings"] if m["meeting_id"] == mid]
    assert ended[0]["conclusion_missing"] is False


def test_turn_cap_free_meeting_leaves_conclusion_card(session_headers):
    """자유 토론이 턴 상한으로 강제 종료되면 결론 카드가 자동으로 남아야 한다."""
    data = send(session_headers, participants=["muse", "pickle"], meeting_turns=2)
    mid = data["meeting_id"]
    reply(pending("muse")[0]["id"], text="첫 발언")
    out = reply(pending("pickle")[0]["id"], text="둘째 발언")
    assert out["meeting_ended"] is True
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    ended = [m for m in feed["ended_meetings"] if m["meeting_id"] == mid]
    assert ended and ended[0]["conclusion_missing"] is False
    assert ended[0]["consensus"] is False
    latest = feed["latest_conclusion"]
    assert latest["meeting_id"] == mid
    assert latest["decided"] == []
    assert any("턴 상한" in h for h in latest["held"])
    assert any("합의 아님" in o for o in latest["objections"])
    assert latest["unknowns"]


def test_turn_cap_round_meeting_leaves_conclusion_card(session_headers):
    """순서제 회의도 턴 상한 종료 시 결론 카드가 자동으로 남아야 한다."""
    data = send(session_headers, participants=["muse", "pickle"],
                meeting_turns=2, mode="round")
    mid = data["meeting_id"]
    reply(pending("muse")[0]["id"])
    out = reply(pending("pickle")[0]["id"])
    assert out["meeting_ended"] is True
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    latest = feed["latest_conclusion"]
    assert latest["meeting_id"] == mid
    assert any("턴 상한" in h for h in latest["held"])


def test_turn_cap_agent_message_leaves_conclusion_card(session_headers):
    """주도 발언(agent-message)으로 상한에 닿아도 결론 카드가 남아야 한다."""
    data = send(session_headers, participants=["muse", "pickle"], meeting_turns=1)
    mid = data["meeting_id"]
    resp = agent_message(source="muse", message="주도 발언입니다")
    assert resp.status_code == 200, resp.text
    assert resp.json()["meeting_ended"] is True
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    assert feed["latest_conclusion"]["meeting_id"] == mid


def test_consensus_end_does_not_create_turn_cap_card(session_headers):
    """합의 종료 경로는 자동 카드 없이 기존대로 카드 작성을 기다린다."""
    data = send(session_headers, participants=["muse", "pickle"], meeting_turns=8)
    mid = data["meeting_id"]
    out = reply(pending("muse")[0]["id"], text="합의합니다", consensus=True)
    assert out["meeting_ended"] is True
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    ended = [m for m in feed["ended_meetings"] if m["meeting_id"] == mid]
    assert ended[0]["consensus"] is True
    assert ended[0]["conclusion_missing"] is True
    assert feed["latest_conclusion"] is None


def test_free_prompt_includes_speech_rule(session_headers, monkeypatch):
    """1차 라운드는 인용·섭부른 결론 금지, 2차 라운드부터 보태기·결론 후보 규칙."""
    send(session_headers, message="규칙 확인", participants=["muse", "pickle"])
    item = pending("muse")[0]["message"]
    assert "1차 발언 규칙" in item
    assert "결론 후보를 내지 마세요" in item
    # 금지 문구와 보태기·결론 후보 요구가 같은 메시지에 부딪히지 않는다
    assert "결론 후보 한 줄을 함께 제시하세요" not in item

    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    reply(pending("muse")[0]["id"], text="첫 발언")
    reply(pending("pickle")[0]["id"], text="둘째 발언")
    later = pending("muse")[0]["message"]
    assert "직전 의견에 무엇을 보태는지" in later
    assert "결론 후보 한 줄" in later
    assert "1차 발언 규칙" not in later


def test_speech_counts_ignore_summary_cards(session_headers):
    """요약 카드(kind=summary)는 발언으로 세지 않는다."""
    result = send(session_headers, participants=["muse", "pickle"])
    mid = result["meeting_id"]
    main.store.state["items"].append(main.new_item(
        message="", source="muse", kind="summary", status="done", acked=True,
        reply="요약 카드 본문", meeting_id=mid))
    counts = main.meeting_speech_counts(mid, ["muse", "pickle"])
    assert counts == {"muse": 0, "pickle": 0}


def test_legacy_conclusion_card_normalized_in_feed(session_headers):
    """반대·미확인 칸이 없던 예전 카드도 빈 배열로 채워 내려간다."""
    main.store.state["items"].append(main.new_item(
        source="muse", kind="conclusion", status="done", acked=True,
        conclusion={"decided": ["옛 결정"], "held": [], "owners": {},
                    "approval_needed": False}))
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    latest = feed["latest_conclusion"]
    assert latest["objections"] == [] and latest["unknowns"] == []
    card = [i for i in feed["items"] if i.get("kind") == "conclusion"][0]
    assert card["conclusion"]["objections"] == []
    assert card["conclusion"]["unknowns"] == []


def test_worker_first_round_prompt_bans_quoting():
    """워커 프롬프트도 1차 라운드에는 직전 발언에 붙지 말라고 지시한다."""
    import ai_worker

    class FakeRelay:
        NAMES = {"rok": "록비서", "muse": "뮤즈", "web": "대표님"}

        def recent_context(self, agenda_id=None):
            return [{"name": "뮤즈", "source": "muse", "text": "역 앞이 좋아"}]

    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 1,
               "participants": ["muse", "rok"], "mentioned": [],
               "last_speaker": "muse"}
    _, user = ai_worker.build_prompt(
        FakeRelay(), {"source": "rok", "topic": "숙소", "turn_index": 2},
        meeting)
    assert "[1차 라운드]" in user
    assert "직전 발언자는" not in user
    # 2차 라운드에서는 기존처럼 직전 발언에 붙는다
    meeting["speech_count"] = 4
    _, user = ai_worker.build_prompt(
        FakeRelay(), {"source": "rok", "topic": "숙소", "turn_index": 5},
        meeting)
    assert "직전 발언자는 뮤즈" in user
    assert "[1차 라운드]" not in user


# ---------------------------------------------------------------- 답글·안건·화면 비우기

def test_reply_to_quote_on_web_and_agent(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    send(session_headers, message="원본 질문입니다", participants=["muse"])
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    original = next(i for i in feed["items"] if i["source"] == "web")
    out = reply(pending("muse")[0]["id"], text="답변입니다")
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    muse_item = next(i for i in feed["items"] if i["source"] == "muse")
    # 대표님이 졸리 말풍선에 답글
    result = send(session_headers, message="그 부분 더 설명해줘",
                  participants=["muse"], reply_to=muse_item["id"])
    assert result["reply_to"] == muse_item["id"]
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    quoted = [i for i in feed["items"] if i.get("reply_to") == muse_item["id"]]
    assert quoted and quoted[0]["reply_quote"]["name"] == "뮤즈"
    assert "답변입니다" in quoted[0]["reply_quote"]["text"]
    # 없는 원본은 404
    resp = client.post("/api/chat/send", headers=session_headers, json={
        "message": "x", "participants": ["muse"], "reply_to": "nope"})
    assert resp.status_code == 404
    # 비서 주도 발언 답글
    resp = client.post("/api/chat/agent-message", headers=API, json={
        "source": "pickle", "message": "저도 보탭니다",
        "reply_to": original["id"]})
    assert resp.status_code == 200
    assert resp.json()["reply_to"] == original["id"]


def test_agenda_lifecycle_with_meeting(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    resp = client.post("/api/chat/agenda", headers=session_headers,
                       json={"title": "블로그 주제 정하기"})
    assert resp.status_code == 200
    agenda = resp.json()["agenda"]
    assert agenda["status"] == "waiting"
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    assert feed["agendas"][0]["title"] == "블로그 주제 정하기"
    # 안건 선택해 회의 시작 → 진행
    result = send(session_headers, message="안건 회의 시작",
                  participants=["muse"], agenda_id=agenda["id"])
    assert result["agenda_id"] == agenda["id"]
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    assert feed["agendas"][0]["status"] == "active"
    assert feed["active_meetings"][0]["agenda_title"] == "블로그 주제 정하기"
    # 합의 종료 → 완료
    reply(pending("muse")[0]["id"], text="합의", consensus=True)
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    assert feed["agendas"][0]["status"] == "done"
    # 상태 수동 변경 + 비서도 등록 가능
    resp = client.post("/api/chat/agenda/status", headers=session_headers,
                       json={"id": agenda["id"], "status": "waiting"})
    assert resp.json()["agenda"]["status"] == "waiting"
    resp = client.post("/api/chat/agenda", headers=API,
                       json={"title": "비서가 올린 안건"})
    assert resp.status_code == 200
    assert client.post("/api/chat/agenda", json={"title": "x"}).status_code == 401


def test_clear_then_new_messages_visible(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    send(session_headers, message="비우기 전", participants=["muse"])
    reply(pending("muse")[0]["id"], text="전 답변")
    client.post("/api/chat/clear", headers=session_headers)
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    assert feed["items"] == []
    send(session_headers, message="비운 뒤 새 지시", participants=["muse"])
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    texts = [i["message"] for i in feed["items"] if i["source"] == "web"]
    assert texts == ["비운 뒤 새 지시"]
    # 비우기 전 pending이 비운 뒤 답변되면 화면에 보인다
    client.post("/api/chat/clear", headers=session_headers)
    reply(pending("muse")[0]["id"], text="늦은 답변")
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    assert any(i.get("reply") == "늦은 답변" for i in feed["items"])
    # 원본 전체는 에이전트 피드에 보존
    agent_feed = client.get("/api/chat/agent-feed", headers=API).json()
    assert agent_feed["total_items"] > len(feed["items"])


def test_guide_download_counter_public_and_persistent():
    # 로그인 없이 조회·증가. 인증 헤더 없이도 200이어야 한다(공개 카운터).
    first = client.get("/api/public/guide-downloads")
    assert first.status_code == 200
    base = first.json()
    assert base["total"] == 0 and base["today"] == 0

    hit = client.post("/api/public/guide-downloads")
    assert hit.status_code == 200
    assert hit.json()["total"] == 1 and hit.json()["today"] == 1

    client.post("/api/public/guide-downloads")
    after = client.get("/api/public/guide-downloads").json()
    assert after["total"] == 2 and after["today"] == 2

    # 같은 저장소(state)에 남아 재시작 뒤에도 유지된다
    assert main.store.state["guide_downloads"]["total"] == 2
    assert main.store.state["guide_downloads"]["days"][after["day"]] == 2


def test_healthz_reports_version():
    body = client.get("/healthz").json()
    assert body["ok"] is True
    assert body["version"].startswith("2026.")
# ---------------------------------------------------------------- 첨부 파일

def upload(headers, name="photo.png", data=b"\x89PNG-fake", ctype="image/png"):
    return client.post("/api/chat/upload", headers=headers,
                       files={"file": (name, data, ctype)})


def test_upload_requires_auth():
    assert upload({}).status_code == 401


def test_upload_and_serve_with_token(session_headers):
    resp = upload(session_headers, name="사진.png", data=b"img-bytes")
    assert resp.status_code == 200, resp.text
    meta = resp.json()["attachment"]
    assert meta["kind"] == "image" and meta["size"] == 9
    assert meta["filename"] == "사진.png"
    # 서명 토큰 URL로는 헤더 없이 접근 가능 (img 태그용)
    got = client.get(meta["url"])
    assert got.status_code == 200 and got.content == b"img-bytes"
    assert got.headers["content-type"].startswith("image/png")
    # 토큰 없으면 401, 틀린 토큰도 401
    bare = f"/api/chat/attachment/{meta['id']}"
    assert client.get(bare).status_code == 401
    assert client.get(bare + "?t=wrong").status_code == 401
    # API 키·세션으로는 접근 가능
    assert client.get(bare, headers=API).status_code == 200
    assert client.get(bare, headers=session_headers).status_code == 200


def test_upload_size_limits(session_headers, monkeypatch):
    monkeypatch.setitem(main.ATTACHMENT_LIMITS, "image", 10)
    resp = upload(session_headers, data=b"x" * 11)
    assert resp.status_code == 413
    assert "10MB" in resp.json()["detail"] or "MB" in resp.json()["detail"]
    monkeypatch.setitem(main.ATTACHMENT_LIMITS, "video", 10)
    resp = upload(session_headers, name="clip.mp4", data=b"x" * 11,
                  ctype="video/mp4")
    assert resp.status_code == 413
    monkeypatch.setitem(main.ATTACHMENT_LIMITS, "file", 10)
    resp = upload(session_headers, name="doc.pdf", data=b"x" * 11,
                  ctype="application/pdf")
    assert resp.status_code == 413
    assert upload(session_headers, data=b"").status_code == 422


def test_send_with_attachment_and_context(session_headers):
    meta = upload(session_headers, name="보고서.pdf", data=b"pdf",
                  ctype="application/pdf").json()["attachment"]
    assert meta["kind"] == "file"
    # 첨부만으로 전송 가능
    result = send(session_headers, message="", participants=["muse"],
                  attachments=[meta["id"]])
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    web_item = next(i for i in feed["items"] if i["source"] == "web")
    assert web_item["attachments"][0]["filename"] == "보고서.pdf"
    # 비서 pending 프롬프트와 context에 첨부 메타데이터 전달
    item = pending("muse")[0]
    assert "보고서.pdf" in item["message"]
    ctx = client.get("/api/chat/pending?source=muse",
                     headers=API).json()["context"]
    assert ctx[-1]["attachments"][0]["id"] == meta["id"]
    # 없는 첨부 id는 404, 메시지·첨부 둘 다 없으면 422
    resp = client.post("/api/chat/send", headers=session_headers,
                       json={"message": "x", "attachments": ["nope"]})
    assert resp.status_code == 404
    resp = client.post("/api/chat/send", headers=session_headers,
                       json={"message": ""})
    assert resp.status_code == 422


def test_reply_and_agent_message_attachments(session_headers, monkeypatch):
    monkeypatch.setenv("CLAIM_WAIT_SECONDS", "0")
    meta = upload(session_headers).json()["attachment"]
    send(session_headers, message="사진 봐줘", participants=["muse"])
    item = pending("muse")[0]
    client.post("/api/chat/claim", headers=API,
                json={"item_id": item["id"], "source": "muse"})
    resp = client.post("/api/chat/reply", headers=API,
                       json={"id": item["id"], "reply": "확인했어요",
                             "attachments": [meta["id"]]})
    assert resp.status_code == 200, resp.text
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    muse_item = next(i for i in feed["items"] if i["source"] == "muse")
    assert muse_item["attachments"][0]["id"] == meta["id"]
    # agent-message 첨부
    resp = client.post("/api/chat/agent-message", headers=API,
                       json={"source": "pickle", "message": "",
                             "attachments": [meta["id"]]})
    assert resp.status_code == 200, resp.text


def test_attachment_survives_clear_and_delete(session_headers):
    meta = upload(session_headers).json()["attachment"]
    send(session_headers, message="첨부", participants=["muse"],
         attachments=[meta["id"]])
    client.post("/api/chat/clear", headers=session_headers)
    # 화면에서 숨겨져도 파일 원본은 그대로
    assert client.get(meta["url"]).status_code == 200
    # 삭제는 인증 필요, 삭제 후 404
    assert client.delete(f"/api/chat/attachment/{meta['id']}").status_code == 401
    assert client.delete(f"/api/chat/attachment/{meta['id']}",
                         headers=API).status_code == 200
    assert client.get(meta["url"]).status_code == 404


def test_interjection_adds_selected_and_mentioned_participants(session_headers):
    result = send(session_headers, participants=["muse", "pickle", "rok"])
    mid = result["meeting_id"]
    assert pending("click") == [] and pending("butjjang") == []
    # 토글로 클릭 선택 + @붓짱 지목으로 개입하면 둘 다 중간 합류한다
    out = send(session_headers, message="@붓짱, 클릭도 같이 봐줘",
               meeting_id=mid,
               participants=["muse", "pickle", "rok", "click"])
    assert out["added_participants"] == ["click", "butjjang"]
    assert out["participants"] == ["muse", "pickle", "rok", "click", "butjjang"]
    assert len(pending("click")) == 1
    assert len(pending("butjjang")) == 1
    assert pending("butjjang")[0]["mentioned"] == ["butjjang"]
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    active = next(m for m in feed["active_meetings"] if m["meeting_id"] == mid)
    assert active["participants"] == out["participants"]


# ------------------------------------------------ 안건 초대·분리·납돌이

def test_agenda_invitees_join_and_get_mentioned(session_headers):
    resp = client.post("/api/chat/agenda", headers=session_headers,
                       json={"title": "피클 초대 안건",
                             "invitees": ["pickle"]})
    assert resp.status_code == 200, resp.text
    agenda = resp.json()["agenda"]
    assert agenda["invitees"] == ["pickle"]
    result = send(session_headers, message="이 안건으로 회의 시작",
                  participants=["muse"], agenda_id=agenda["id"])
    assert "pickle" in result["delivered_to"]
    assert "pickle" in result["mentioned"]
    items = pending("pickle")
    assert items and items[0]["agenda_id"] == agenda["id"]
    assert "@피클" in items[0]["message"]


def test_agenda_items_survive_clear(session_headers):
    resp = client.post("/api/chat/agenda", headers=session_headers,
                       json={"title": "복원 안건", "invitees": []})
    agenda = resp.json()["agenda"]
    send(session_headers, message="안건 대화", participants=["muse"],
         agenda_id=agenda["id"])
    send(session_headers, message="일반 대화", participants=["muse"])
    client.post("/api/chat/clear", headers=session_headers, json={})
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    texts = [i["message"] for i in feed["items"] if i["source"] == "web"]
    assert "안건 대화" in texts       # 안건 대화는 복원용으로 남는다
    assert "일반 대화" not in texts   # 일반 대화는 비우기 기준선 적용


def test_agenda_delete_hides_from_list_but_preserves_data(session_headers):
    resp = client.post("/api/chat/agenda", headers=session_headers,
                       json={"title": "지울 안건", "invitees": ["pickle"]})
    agenda = resp.json()["agenda"]
    send(session_headers, message="보존될 안건 대화",
         participants=["muse"], agenda_id=agenda["id"])
    # 인증 없이는 못 지운다
    assert client.post("/api/chat/agenda/delete",
                       json={"id": agenda["id"]}).status_code == 401
    resp = client.post("/api/chat/agenda/delete", headers=session_headers,
                       json={"id": agenda["id"]})
    assert resp.status_code == 200, resp.text
    assert resp.json()["hidden_id"] == agenda["id"]
    assert resp.json()["agendas"] == []
    # 목록에서는 사라지지만 안건 레코드와 대화는 서버에 그대로 남는다
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    assert feed["agendas"] == []
    texts = [(i["message"], i.get("agenda_id")) for i in feed["items"]
             if i["source"] == "web"]
    assert ("보존될 안건 대화", agenda["id"]) in texts
    stored = next(a for a in main.store.state["agendas"]
                  if a["id"] == agenda["id"])
    assert stored["hidden"] is True and stored["hidden_at"]
    # 이미 숨긴 안건은 다시 지울 수 없고, 새 회의도 붙일 수 없다
    assert client.post("/api/chat/agenda/delete", headers=session_headers,
                       json={"id": agenda["id"]}).status_code == 404
    resp = client.post("/api/chat/send", headers=session_headers,
                       json={"message": "x", "participants": ["muse"],
                             "agenda_id": agenda["id"]})
    assert resp.status_code == 404


def test_nabdori_signal_mention_and_message(session_headers):
    resp = client.get("/api/chat/signal?source=nabdori", headers=API)
    assert resp.status_code == 200
    send(session_headers, message="@납돌이 안녕", participants=["nabdori"])
    items = pending("nabdori")
    assert items and "nabdori" in items[0]["mentioned"]
    resp = client.post("/api/chat/agent-message", headers=API,
                       json={"source": "nabdori", "message": "납돌이 왔어요"})
    assert resp.status_code == 200, resp.text


# ---------------------------------------------------------------- 소집(집합) 출석 모드
# "집합" 같은 소집 지시에는 비서마다 출석 한 마디(1회)만 받고, 이어지는 토론을
# 걸지 않는다. 이후 실제 안건이 들어오면 원래 방식대로 자유 토론이 돈다.

def test_is_roll_call_detection():
    for text in ("집합", "집합!", "집합해줘", "집합해 주세요", "모여", "모여라",
                 "다들 모여", "소집", "출석", "출석 체크", "출첵",
                 "다 들어왔어", "다들어왔어", "전원 집합", "다모였어"):
        assert main.is_roll_call(text), text
    for text in ("", "   ", "안녕", "집합 건물 관리비 알려줘",
                 "다음 주 김포 출장 숙소 후보 비교해줘",
                 "집합하면 참석자 확인할 수 있게 한 번만 답하게 해줘"):
        assert not main.is_roll_call(text), text


def test_rollcall_answers_once_per_agent(session_headers):
    result = send(session_headers, message="집합",
                  participants=["gemini", "gpt", "muse"])
    assert result["rollcall"] is True
    # 비서마다 딱 1건씩 출석 확인 항목이 간다
    for agent in ("gemini", "gpt", "muse"):
        items = pending(agent)
        assert len(items) == 1
        assert items[0]["rollcall"] is True
        assert "소집" in items[0]["message"] and "토론" in items[0]["message"]

    out = reply(pending("gemini")[0]["id"],
                text="출석했습니다, 안건 주시면 바로 시작할게요.")
    assert out["attendance"] is True
    assert out["speech_count"] == 0        # 출석은 토론 턴을 먹지 않는다
    assert out["meeting_ended"] is False
    # 후속 발언이 걸리지 않는다: 다른 비서에게 새 항목이 생기지 않는다
    assert pending("gemini") == []
    assert len(pending("gpt")) == 1
    assert len(pending("muse")) == 1
    meeting = main.store.state["meetings"][result["meeting_id"]]
    assert meeting["speech_count"] == 0
    assert meeting["ended"] is False


def test_rollcall_reply_does_not_extend_discussion(session_headers):
    send(session_headers, message="모여", participants=["gemini", "gpt"])
    reply(pending("gemini")[0]["id"], text="출석했습니다")
    reply(pending("gpt")[0]["id"], text="출석했습니다")
    # 모두 답해도 토론·후속 항목 없이 조용히 끝난다
    assert pending("gemini") == [] and pending("gpt") == []
    feed = client.get("/api/chat/feed", headers=session_headers).json()
    speech = [i for i in feed["items"]
              if i["source"] != "web" and i.get("reply")]
    assert len(speech) == 2


def test_agenda_after_rollcall_runs_free_discussion(session_headers):
    result = send(session_headers, message="집합", participants=["gemini", "gpt"])
    for agent in ("gemini", "gpt"):
        reply(pending(agent)[0]["id"], text=f"{agent} 출석했습니다")
    assert pending("gemini") == [] and pending("gpt") == []

    # 같은 방에 실제 안건을 올린다 (진행 중 회의에 개입)
    resp = client.post("/api/chat/send", headers=session_headers, json={
        "message": "다음 주 김포 출장 숙소 후보 3곳 비교해줘",
        "meeting_id": result["meeting_id"],
    })
    assert resp.status_code == 200, resp.text
    assert resp.json()["rollcall"] is False
    for agent in ("gemini", "gpt"):
        items = pending(agent)
        assert len(items) == 1
        assert items[0]["rollcall"] is False
        assert "자유 토론" in items[0]["message"]

    # 이제부터는 자유 토론: 한 명이 답하면 다른 비서에게 발언 기회가 간다
    claim(result["meeting_id"], "gemini")
    out = reply(pending("gemini")[0]["id"], text="가격과 조식 기준으로 비교해보자")
    assert out["speech_count"] == 1
    assert len(pending("gpt")) == 1
    meeting = main.store.state["meetings"][result["meeting_id"]]
    assert meeting["rollcall"] is False


def test_rollcall_ignores_round_mode(session_headers):
    result = send(session_headers, message="모여", participants=["muse", "gemini"],
                  mode="round")
    assert result["rollcall"] is True
    assert len(pending("muse")) == 1 and len(pending("gemini")) == 1
    out = reply(pending("muse")[0]["id"], text="출석했습니다")
    assert out["attendance"] is True
    assert out["next_turn_id"] is None      # 순서제 체인이 걸리지 않는다
    assert len(pending("gemini")) == 1


def test_rollcall_bad_credit_failure_keeps_meeting_open(session_headers):
    """출석 답변이 실패해 패스로 정리돼도 회의가 끝나지 않는다(안건 받을 수 있게)."""
    result = send(session_headers, message="출석", participants=["gemini", "gpt"])
    out = client.post("/api/chat/reply", headers=API,
                      json={"id": pending("gemini")[0]["id"], "pass": True})
    assert out.status_code == 200, out.text
    assert out.json()["passed"] is True and out.json()["attendance"] is True
    meeting = main.store.state["meetings"][result["meeting_id"]]
    assert meeting["ended"] is False
    assert len(pending("gpt")) == 1


def test_worker_rollcall_prompt_stays_on_attendance():
    import ai_worker

    class FakeRelay:
        NAMES = {"gemini": "제미나이", "web": "대표님"}

        def recent_context(self, agenda_id=None):
            return [{"name": "대표님", "source": "web", "text": "집합"}]

    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 0,
               "participants": ["gemini", "gpt"], "mentioned": []}
    system, user = ai_worker.build_prompt(
        FakeRelay(), {"source": "gemini", "topic": "집합", "rollcall": True},
        meeting)
    assert "출석" in system and "한 문장" in system
    assert "출석만" in user
    assert "자유 토론" not in user

    # 일반 안건은 기존 자유 토론 프롬프트 그대로
    system, user = ai_worker.build_prompt(
        FakeRelay(),
        {"source": "gemini", "topic": "숙소 비교", "rollcall": False},
        meeting)
    assert "자유 토론" in user


def test_worker_agenda_prompt_applies_answer_guidelines():
    """일반 안건·토론 답변에는 대표님 맞춤 답변 지침 7개가 시스템 프롬프트에 다 들어간다."""
    import ai_worker

    class FakeRelay:
        NAMES = {"gemini": "제미나이", "web": "대표님"}

        def recent_context(self, agenda_id=None):
            return [{"name": "대표님", "source": "web", "text": "숙소 비교해줘"}]

    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 0,
               "participants": ["gemini", "gpt"], "mentioned": []}
    system, user = ai_worker.build_prompt(
        FakeRelay(),
        {"source": "gemini", "topic": "숙소 비교", "rollcall": False},
        meeting)

    # 지침 1~7 각각의 핵심 문구가 모두 반영된다
    for keyword in ("아부하지 않는다",                 # 1
                    "팩트체크", "사실확인", "교차검증", "재검토",
                    "관련 링크", "답변하는 날짜 기준 최신",
                    "사실처럼 단정하지 않는다", "모르겠다",
                    "단서 정보가 더 필요하다", "알아야 할 중요 내용",
                    "무조건 동의하지 않는다", "논리적 허점",
                    "뉘앙스에 따라 말을 바꾸지",                 # 3
                    "장단점", "비용", "효과", "추천",           # 4
                    "금액", "비율", "기간", "확률",             # 5
                    "전제", "사실 오류", "먼저 바로잡는다",      # 6
                    "한글로"):                                   # 7
        assert keyword in system, keyword

    # 도구가 없는 환경 보완 문구: 실시간 검색·이미지 생성 불가, 링크를 지어내지 않는다
    assert "웹 검색" in system and "이미지 생성" in system
    assert "지어내지 않는다" in system
    assert "추가 확인이 필요하다" in system
    assert "PASS" in system            # 패스 규칙은 그대로 남는다
    assert "{name}" not in system      # 이름 치환 흔적이 남지 않는다

    # 유저 턴에도 지침을 한 줄 상기시킨다
    assert "자유 토론" in user
    assert "지침" in user and "모르는 것은 모른다고" in user


def test_worker_rollcall_prompt_excludes_answer_guidelines():
    """소집·출석 답변에는 답변 지침을 넣지 않고 한 문장 출석 규칙만 유지한다."""
    import ai_worker

    class FakeRelay:
        NAMES = {"gemini": "제미나이", "web": "대표님"}

        def recent_context(self, agenda_id=None):
            return [{"name": "대표님", "source": "web", "text": "집합"}]

    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 0,
               "participants": ["gemini", "gpt"], "mentioned": []}
    system, user = ai_worker.build_prompt(
        FakeRelay(), {"source": "gemini", "topic": "집합", "rollcall": True},
        meeting)
    for keyword in ("아부하지 않는다", "팩트체크", "논리적 허점", "장단점",
                    "웹 검색", "이미지 생성"):
        assert keyword not in system, keyword
    assert "출석" in system and "한 문장" in system
    assert len(system) < 400            # 출석 답변이 길어지지 않는다
    assert "지침" not in user


def test_worker_answers_rollcall_once_then_discusses(session_headers, monkeypatch):
    """워커까지 포함한 전체 흐름: 소집은 1회씩, 이후 안건은 자유 토론."""
    import ai_worker

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        attendance = "출석만" in user
        calls.append((agent, "attendance" if attendance else "discussion"))
        if attendance:
            return "출석했습니다, 안건 주시면 바로 시작할게요."
        return f"{agent} 의견입니다. 결론 후보: A안이 낫다."

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)

    result = send(session_headers, message="집합", participants=["gemini", "gpt"])
    for _ in range(4):
        worker._tick()

    # 소집에는 비서마다 딱 한 번만, 토론 호출 없이 답한다
    assert sorted(c[0] for c in calls) == ["gemini", "gpt"]
    assert [c[1] for c in calls] == ["attendance", "attendance"]
    assert pending("gemini") == [] and pending("gpt") == []

    # 이후 안건은 자유 토론으로 이어진다
    calls.clear()
    resp = client.post("/api/chat/send", headers=session_headers, json={
        "message": "김포 출장 숙소 후보를 비교해줘",
        "meeting_id": result["meeting_id"],
    })
    assert resp.status_code == 200, resp.text
    for _ in range(4):
        worker._tick()
    meeting = main.store.state["meetings"][result["meeting_id"]]
    assert meeting["speech_count"] >= 2
    assert all(kind == "discussion" for _, kind in calls)


def test_worker_anthropic_payload_omits_temperature(monkeypatch):
    """최신 Claude 모델은 temperature를 거부하므로 Anthropic 요청에 넣지 않는다."""
    import ai_worker

    captured = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"content": [{"type": "text", "text": "확인"}]}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return FakeResponse()

    monkeypatch.setattr(ai_worker.httpx, "Client", FakeClient)
    text = ai_worker._anthropic("claude-haiku-5-5", "test-key", "시스템", "사용자")

    assert text == "확인"
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    payload = captured["json"]
    assert "temperature" not in payload
    assert payload["model"] == "claude-haiku-5-5"
    assert payload["max_tokens"] == ai_worker.ANTHROPIC_MAX_TOKENS == 1024
    assert payload["system"] == "시스템"
    assert payload["messages"] == [{"role": "user", "content": "사용자"}]
    assert captured["headers"]["x-api-key"] == "test-key"


def test_rollcall_interrupts_running_discussion(session_headers):
    """토론 중 "집합"이 들어오면 남은 항목도 출석 확인으로 바뀌고 토론이 멈춘다."""
    result = send(session_headers, message="숙소 비교해줘",
                  participants=["gemini", "gpt"])
    claim(result["meeting_id"], "gemini")
    reply(pending("gemini")[0]["id"], text="가격부터 보자")   # gpt에게 후속 항목
    assert len(pending("gpt")) == 1

    resp = client.post("/api/chat/send", headers=session_headers, json={
        "message": "집합", "meeting_id": result["meeting_id"]})
    assert resp.status_code == 200
    assert resp.json()["rollcall"] is True
    # 남아 있던 gpt 항목이 새로 늘지 않고 출석 확인으로 바뀐다
    items = pending("gpt")
    assert len(items) == 1
    assert items[0]["rollcall"] is True
    assert "소집" in items[0]["message"]
    # 이미 말한 gemini도 출석 확인 항목을 하나 받는다
    gemini_items = pending("gemini")
    assert len(gemini_items) == 1 and gemini_items[0]["rollcall"] is True

    out = reply(items[0]["id"], text="출석했습니다")
    assert out["attendance"] is True
    reply(gemini_items[0]["id"], text="출석했습니다")
    assert pending("gemini") == [] and pending("gpt") == []
    meeting = main.store.state["meetings"][result["meeting_id"]]
    assert meeting["speech_count"] == 1        # 토론 발언은 늘지 않는다
    assert meeting["ended"] is False


def test_worker_gemini3_payload_omits_deprecated_fields(monkeypatch):
    """Gemini 3.x는 temperature와 thinkingBudget을 거부한다(HTTP 400 INVALID_ARGUMENT).

    출석처럼 짧은 프롬프트는 통과하다가 긴 안건 프롬프트에서 400이 났으므로,
    Gemini 3.x 요청에는 그 두 필드를 보내지 않고 thinkingLevel만 보낸다.
    """
    import ai_worker

    calls = []

    class FakeResponse:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = str(body)

        def raise_for_status(self):
            if self.status_code >= 400:
                raise AssertionError(f"Gemini 400: {self.text}")

        def json(self):
            return self._body

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, params=None, json=None):
            calls.append({"url": url, "params": params, "json": json})
            gc = (json or {}).get("generationConfig") or {}
            deprecated = ("temperature" in gc or "topP" in gc or "topK" in gc
                          or "thinkingBudget" in (gc.get("thinkingConfig") or {}))
            if deprecated:
                return FakeResponse(400, {"error": {
                    "code": 400, "status": "INVALID_ARGUMENT",
                    "message": "Request contains an invalid argument."}})
            return FakeResponse(200, {"candidates": [
                {"content": {"parts": [{"text": "확인"}]}}]})

    monkeypatch.setattr(ai_worker.httpx, "Client", FakeClient)
    long_user = "[회의 주제] 집합\n" + "긴 안건 프롬프트 " * 400
    text = ai_worker._gemini("gemini-3.5-flash", "test-key", "시스템", long_user)

    assert text == "확인"
    assert len(calls) == 1          # 400 재시도 없이 첫 요청이 통과해야 한다
    assert calls[0]["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.5-flash:generateContent")
    assert calls[0]["params"] == {"key": "test-key"}
    payload = calls[0]["json"]
    assert payload["system_instruction"] == {"parts": [{"text": "시스템"}]}
    assert payload["contents"] == [
        {"role": "user", "parts": [{"text": long_user}]}]
    gc = payload["generationConfig"]
    assert "temperature" not in gc
    assert gc["maxOutputTokens"] == 512
    assert "thinkingBudget" not in gc["thinkingConfig"]
    assert gc["thinkingConfig"]["thinkingLevel"] in {
        "MINIMAL", "LOW", "MEDIUM", "HIGH"}


def test_worker_gemini_retries_without_generation_config_on_400(monkeypatch):
    """모델이 thinking 설정까지 거부해 400을 돌려도 설정을 뺀 두 번째 요청으로 답한다."""
    import ai_worker

    calls = []

    class FakeResponse:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = str(body)

        def raise_for_status(self):
            if self.status_code >= 400:
                raise AssertionError(f"Gemini 400: {self.text}")

        def json(self):
            return self._body

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, params=None, json=None):
            calls.append(json)
            if len(calls) == 1:
                return FakeResponse(400, {"error": {
                    "code": 400, "status": "INVALID_ARGUMENT",
                    "message": "Request contains an invalid argument."}})
            return FakeResponse(200, {"candidates": [
                {"content": {"parts": [{"text": "확인"}]}}]})

    monkeypatch.setattr(ai_worker.httpx, "Client", FakeClient)
    text = ai_worker._gemini("gemini-3.5-flash", "test-key", "시스템", "사용자")

    assert text == "확인"
    assert len(calls) == 2
    assert "temperature" not in calls[0]["generationConfig"]
    assert "thinkingBudget" not in calls[0]["generationConfig"]["thinkingConfig"]
    assert calls[1]["generationConfig"] == {"maxOutputTokens": 512}


def test_worker_gemini_legacy_model_keeps_thinking_budget():
    """Gemini 2.5 이하 모델은 기존처럼 temperature와 thinkingBudget 0을 쓴다."""
    import ai_worker

    gc = ai_worker._gemini_generation_config("gemini-2.5-flash")
    assert gc["temperature"] == 0.85
    assert gc["maxOutputTokens"] == 512
    assert gc["thinkingConfig"] == {"thinkingBudget": 0}


# --- 제미나이 503 과부하 재시도·폴백 안전장치 ---------------------------

_GEMINI_OK_BODY = {"candidates": [{"content": {"parts": [{"text": "답변"}]}}]}
_GEMINI_503_BODY = {"error": {
    "code": 503, "status": "UNAVAILABLE",
    "message": "This model is currently experiencing high demand."}}
_GEMINI_429_BODY = {"error": {
    "code": 429, "status": "RESOURCE_EXHAUSTED",
    "message": "Too Many Requests"}}


def _fake_gemini_calls(monkeypatch, responses):
    """Gemini 가짜 클라이언트. responses의 (상태코드, 본문) 또는 (예외, None)를
    호출 순서대로 돌려주고, 호출된 모델 이름 목록을 반환한다."""
    import json

    import httpx

    import ai_worker

    calls = []

    class FakeResponse:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = json.dumps(body, ensure_ascii=False)

        def raise_for_status(self):
            if self.status_code >= 400:
                request = httpx.Request(
                    "POST", "https://generativelanguage.googleapis.com")
                raise httpx.HTTPStatusError(
                    f"HTTP {self.status_code}", request=request,
                    response=httpx.Response(self.status_code, request=request,
                                            text=self.text))

        def json(self):
            return self._body

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, params=None, json=None):
            calls.append(url.split("/models/")[1].split(":")[0])
            status, body = responses.pop(0)
            if isinstance(status, Exception):
                raise status
            return FakeResponse(status, body)

    monkeypatch.setattr(ai_worker.httpx, "Client", FakeClient)
    return calls


def _gemini_env(monkeypatch):
    import ai_worker

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_FALLBACK_MODEL", raising=False)
    sleeps = []
    monkeypatch.setattr(ai_worker.time, "sleep", sleeps.append)
    return sleeps


def test_worker_gemini_503_retries_same_model_before_fallback(monkeypatch):
    """503 과부하는 곧바로 대체 모델로 넘기지 않고 짧게 기다렸다 같은 모델을
    한 번 더 부른다. 재시도에서 성공하면 대체 모델은 부르지 않는다."""
    import ai_worker

    sleeps = _gemini_env(monkeypatch)
    calls = _fake_gemini_calls(monkeypatch, [
        (503, _GEMINI_503_BODY), (200, _GEMINI_OK_BODY)])

    text = ai_worker.call_model("gemini", "시스템", "사용자")

    assert text == "답변"
    assert calls == ["gemini-3.5-flash", "gemini-3.5-flash"]
    assert sleeps == [ai_worker.GEMINI_RETRY_DELAY_SECONDS]
    assert 1.0 <= ai_worker.GEMINI_RETRY_DELAY_SECONDS <= 2.0


def test_worker_gemini_falls_back_to_lite_after_503_retries(monkeypatch):
    """503이 재시도에서도 계속되면 보조 모델(gemini-flash-lite-latest)로 폴백한다."""
    import ai_worker

    sleeps = _gemini_env(monkeypatch)
    calls = _fake_gemini_calls(monkeypatch, [
        (503, _GEMINI_503_BODY), (503, _GEMINI_503_BODY),
        (200, _GEMINI_OK_BODY)])

    text = ai_worker.call_model("gemini", "시스템", "사용자")

    assert text == "답변"
    assert calls == ["gemini-3.5-flash", "gemini-3.5-flash",
                     "gemini-flash-lite-latest"]
    assert sleeps == [ai_worker.GEMINI_RETRY_DELAY_SECONDS]


def test_worker_gemini_retries_fallback_after_429_then_503(monkeypatch):
    """16:52 KST 실패 재현: 기본 모델 429 → 보조 모델 503이어도 보조 모델을
    짧게 기다렸다 다시 불러 답을 받는다."""
    import ai_worker

    sleeps = _gemini_env(monkeypatch)
    calls = _fake_gemini_calls(monkeypatch, [
        (429, _GEMINI_429_BODY), (429, _GEMINI_429_BODY),
        (503, _GEMINI_503_BODY), (200, _GEMINI_OK_BODY)])

    text = ai_worker.call_model("gemini", "시스템", "사용자")

    assert text == "답변"
    assert calls == ["gemini-3.5-flash", "gemini-3.5-flash",
                     "gemini-flash-lite-latest", "gemini-flash-lite-latest"]
    assert sleeps == [ai_worker.GEMINI_RETRY_DELAY_SECONDS,
                      ai_worker.GEMINI_RETRY_DELAY_SECONDS]


def test_worker_gemini_timeout_is_retried(monkeypatch):
    """타임아웃도 일시 오류로 보고 짧게 기다렸다 같은 모델을 한 번 더 부른다."""
    import httpx

    import ai_worker

    sleeps = _gemini_env(monkeypatch)
    calls = _fake_gemini_calls(monkeypatch, [
        (httpx.ReadTimeout("timed out"), None), (200, _GEMINI_OK_BODY)])

    text = ai_worker.call_model("gemini", "시스템", "사용자")

    assert text == "답변"
    assert calls == ["gemini-3.5-flash", "gemini-3.5-flash"]
    assert sleeps == [ai_worker.GEMINI_RETRY_DELAY_SECONDS]


def test_worker_gemini_gives_up_after_bounded_retry_and_fallback(monkeypatch):
    """재시도와 폴백이 모두 실패하면 무한 반복하지 않고 오류를 올린다."""
    import httpx

    import ai_worker

    sleeps = _gemini_env(monkeypatch)
    calls = _fake_gemini_calls(monkeypatch, [
        (503, _GEMINI_503_BODY), (503, _GEMINI_503_BODY),
        (503, _GEMINI_503_BODY), (503, _GEMINI_503_BODY)])

    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        ai_worker.call_model("gemini", "시스템", "사용자")

    assert exc_info.value.response.status_code == 503
    assert calls == ["gemini-3.5-flash", "gemini-3.5-flash",
                     "gemini-flash-lite-latest", "gemini-flash-lite-latest"]
    assert sleeps == [ai_worker.GEMINI_RETRY_DELAY_SECONDS,
                      ai_worker.GEMINI_RETRY_DELAY_SECONDS]


def test_worker_pass_rule_is_narrowed():
    """PASS는 앞선 발언과 완전히 겹칠 때만 — '모른다'는 이유만으로 턴을 넘기지 않는다.

    클로드에는 PASS 규칙 자체가 빠지므로(별도 테스트 참조) 일반 비서(제미나이)로 검증한다.
    """
    import ai_worker

    class FakeRelay:
        NAMES = {"gemini": "제미나이", "web": "대표님"}

        def recent_context(self, agenda_id=None):
            return [{"name": "대표님", "source": "web", "text": "안건을 토론해줘"}]

    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 0,
               "participants": ["gemini", "claude"], "mentioned": []}
    system, user = ai_worker.build_prompt(
        FakeRelay(), {"source": "gemini", "topic": "안건", "rollcall": False},
        meeting)

    for text in (system, user):
        assert "PASS는 앞선 발언과 결론·근거가 완전히 같" in text
        assert "논리적 허점·전제 점검·장단점·리스크·확인 필요 사항" in text
        assert "PASS하지 말고 핵심 1~3문장으로 반드시 답한다" in text
    # 모르면 모른다고 밝히는 원칙은 유지하되, 그것만으로 PASS하지 않는다
    assert "'모르겠다', '추가 확인이 필요하다'" in system
    assert "그 이유만으로 턴 전체를 PASS하지 않는다" in system
    assert "모른다는 이유만으로 PASS하지 않는다" in user
    # 예전의 넓은 PASS 규칙은 사라졌다
    assert "보탤 말이 없거나 이미 정리된 내용이면" not in system

    # 출석 확인 프롬프트에는 PASS 규칙이 들어가지 않는다
    rs, ru = ai_worker.build_prompt(
        FakeRelay(), {"source": "gemini", "topic": "집합", "rollcall": True},
        meeting)
    assert "PASS" not in rs and "PASS" not in ru


def _prompt_relay():
    class FakeRelay:
        NAMES = {"claude": "클로드", "gemini": "제미나이", "web": "대표님"}

        def recent_context(self, agenda_id=None):
            return [{"name": "대표님", "source": "web", "text": "숙소 요금 비교해줘"}]

    return FakeRelay()


def test_worker_participation_guide_allows_no_pass_without_search():
    """검색 도구가 없다는 이유만으로 PASS하지 않고 대안·리스크·맹점을 보태라고 지침에 못 박는다.

    이 참여 지침은 클로드가 아닌 일반 비서에게 적용된다(클로드는 PASS 자체가 금지).
    """
    import ai_worker

    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 6,
               "participants": ["gemini", "claude"], "mentioned": []}
    item = {"source": "gemini", "topic": "숙소 요금", "turn_index": 7,
            "rollcall": False}
    system, user = ai_worker.build_prompt(_prompt_relay(), item, meeting)

    # 시스템·유저 양쪽에 '확인 필요로 열어 두고 대신 보탠다'는 참여 지침이 있다
    for text in (system, user):
        assert "빠진 조건" in text and "숨은 리스크" in text and "실행 대안" in text
        assert "1가지라도" in text or "최소 1가지" in text
    assert "실시간 웹 검색" in system and "도구가 없다는 이유만으로 PASS하지 않는다" in system
    assert "검색 도구가 없어" in user
    assert "다른 비서 의견의 맹점" in system
    assert "'모르겠다'·'확인 불가'·'정보 없음'은 PASS 사유가 아니다" in system
    # 중반 이후·지목 없음 → 패스 금지 줄은 붙지 않는다
    assert "[패스 금지]" not in user
    assert ai_worker.pass_is_blocked("gemini", item, meeting) is False


def test_worker_mention_and_early_turn_forbid_pass():
    """대표님이 지목했거나 회의 첫 3턴이면 PASS 금지 줄이 붙고, 패스가 막힌다(일반 비서)."""
    import ai_worker

    relay = _prompt_relay()
    base = {"mode": "free", "meeting_turns": 12, "speech_count": 6,
            "participants": ["gemini", "claude"]}

    # ① 대표님이 @제미나이로 지목
    meeting = dict(base, mentioned=["gemini"])
    item = {"source": "gemini", "topic": "숙소", "turn_index": 7, "rollcall": False,
            "mentioned": ["gemini"]}
    _system, user = ai_worker.build_prompt(relay, item, meeting)
    assert "[패스 금지]" in user and "지목" in user
    assert ai_worker.pass_is_blocked("gemini", item, meeting) is True

    # ② 회의 첫 3턴(초반) — 지목 없음
    meeting = dict(base, mentioned=[], speech_count=0)
    item = {"source": "gemini", "topic": "숙소", "turn_index": 1, "rollcall": False}
    _system, user = ai_worker.build_prompt(relay, item, meeting)
    assert "[패스 금지]" in user and "회의 초반" in user
    assert ai_worker.pass_is_blocked("gemini", item, meeting) is True

    # ③ 4턴 이후·지목 없음 → 막지 않는다
    item = {"source": "gemini", "topic": "숙소", "turn_index": 4, "rollcall": False}
    _system, user = ai_worker.build_prompt(relay, item, dict(base, mentioned=[]))
    assert "[패스 금지]" not in user
    assert ai_worker.pass_is_blocked("gemini", item, dict(base, mentioned=[])) is False

    # 소집 출석 답변은 초반이어도 패스 금지 대상이 아니다
    rollcall_item = {"source": "gemini", "topic": "집합", "turn_index": 1,
                     "rollcall": True}
    assert ai_worker.pass_is_blocked("gemini", rollcall_item, dict(base, mentioned=[])) is False


def test_worker_retries_once_when_early_turn_reply_is_pass(session_headers, monkeypatch):
    """회의 초반에 클로드가 PASS를 내면, 패스 금지를 못 박아 한 번 더 물어 발언을 받아낸다."""
    import ai_worker

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        calls.append(user)
        if "[재요청]" in user:
            return ("요금은 실시간 확인이 안 되니 '확인 필요'로 두고, 후보의 조식·주차 포함 여부와 "
                    "2박 총액 기준 비교가 빠졌어. 오늘 밤 각 사 예약 페이지에서 총액만 확인하면 돼.")
        return "PASS"

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)

    send(session_headers, message="김포 숙소 후보를 비교해줘", participants=["claude"])
    worker._tick()

    items = [i for i in main.store.state["items"] if i["source"] == "claude"]
    answered = [i for i in items if i["status"] == "done"]
    assert len(answered) == 1
    assert answered[0]["passed"] is False          # 패스로 끝나지 않았다
    assert "확인 필요" in answered[0]["reply"]
    assert len(calls) == 2 and "[재요청]" in calls[1]


def test_worker_keeps_pass_on_late_unmentioned_turn(session_headers, monkeypatch):
    """지목도 없고 회의 중반이면 같은 말을 되풀이하지 않도록 PASS를 그대로 인정한다(일반 비서)."""
    import ai_worker

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        calls.append(user)
        return "PASS"

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)

    result = send(session_headers, message="김포 숙소 후보를 비교해줘", participants=["gemini"])
    for item in main.store.state["items"]:
        if item["source"] == "gemini":
            item["turn_index"] = 9
    main.store.state["meetings"][result["meeting_id"]]["speech_count"] = 8
    worker._tick()

    items = [i for i in main.store.state["items"] if i["source"] == "gemini"]
    assert items[0]["status"] == "done"
    assert items[0]["passed"] is True
    assert len(calls) == 1                       # 재요청 없이 한 번만 호출


def test_worker_does_not_retry_pass_on_rollcall(session_headers, monkeypatch):
    """소집 출석 답변은 초반이어도 패스로 정리되고 재요청하지 않는다."""
    import ai_worker

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        calls.append(user)
        return "PASS"

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)

    send(session_headers, message="집합", participants=["claude"])
    worker._tick()

    items = [i for i in main.store.state["items"] if i["source"] == "claude"]
    assert items[0]["status"] == "done" and items[0]["passed"] is True
    assert len(calls) == 1


def test_worker_claude_role_guide_and_no_pass_prompt():
    """클로드에게만 리스크·놓친 조건·반론 전담 역할을 넣고, PASS 허용 안내 없이 매 턴 발언을 못 박는다."""
    import ai_worker

    relay = _prompt_relay()
    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 8,
               "participants": ["claude", "gemini"], "mentioned": []}
    item = {"source": "claude", "topic": "롯데월드 방문", "turn_index": 9,
            "rollcall": False}
    system, user = ai_worker.build_prompt(relay, item, meeting)

    for text in (system, user):
        assert "리스크·놓친 조건·반론 전담" in text
        assert "빠진 변수" in text and "날짜·나이·휴무·추가 비용·이동 동선" in text
        assert "최악의 경우(운휴·매진·대기)" in text
        assert "1~3문장" in text
        assert "절대 PASS만 출력하지 마라" in text
    # PASS를 허용하는 안내(예외적 PASS 사용)는 클로드 프롬프트에서 빠진다
    for text in (system, user):
        assert "PASS는 앞선 발언과 결론·근거가 완전히 같" not in text
        assert "예외적으로 쓴다" not in text
        assert "정확히 PASS 만 출력한다" not in text
    assert "[패스 금지]" in user

    # 다른 비서(제미나이)에게는 클로드 전담 역할이 들어가지 않는다
    other_item = {"source": "gemini", "topic": "롯데월드 방문", "turn_index": 9,
                  "rollcall": False}
    other_system, other_user = ai_worker.build_prompt(relay, other_item, meeting)
    assert "리스크·놓친 조건·반론 전담" not in other_system
    assert "리스크·놓친 조건·반론 전담" not in other_user

    # 소집 출석 답변에는 클로드 역할 지침이 들어가지 않는다
    rs, ru = ai_worker.build_prompt(
        relay, {"source": "claude", "topic": "집합", "rollcall": True}, meeting)
    assert "리스크·놓친 조건·반론 전담" not in rs and "리스크·놓친 조건·반론 전담" not in ru
    assert "PASS" not in rs and "PASS" not in ru


def test_worker_claude_pass_blocked_on_every_turn():
    """클로드는 지목·초반이 아니어도 모든 회의 턴에서 PASS가 금지된다(출석 답변 제외)."""
    import ai_worker

    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 8,
               "participants": ["claude", "gemini"], "mentioned": []}
    late = {"source": "claude", "topic": "숙소", "turn_index": 9, "rollcall": False}
    assert ai_worker.pass_is_blocked("claude", late, meeting) is True
    assert ai_worker.pass_is_blocked("gemini", dict(late, source="gemini"), meeting) is False
    rollcall = {"source": "claude", "topic": "집합", "turn_index": 1, "rollcall": True}
    assert ai_worker.pass_is_blocked("claude", rollcall, meeting) is False


def test_worker_claude_forces_concrete_retry_when_first_retry_passes(session_headers, monkeypatch):
    """클로드가 중반 턴에서 PASS를 내면 1차 재요청 → 그래도 PASS면 강제 반론 프롬프트로 문장을 받는다."""
    import ai_worker

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        calls.append(user)
        if "[강제 발언]" in user:
            return ("주말 오후엔 대기가 길고 운휴 가능성도 있어. 입장권 시간 지정과 대체 일정을 "
                    "미리 정해 두는 게 안전해. 대기 시간은 확인 필요야.")
        return "PASS"

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)

    result = send(session_headers, message="롯데월드 주말 방문 계획", participants=["claude"])
    for item in main.store.state["items"]:
        if item["source"] == "claude":
            item["turn_index"] = 9
    main.store.state["meetings"][result["meeting_id"]]["speech_count"] = 8
    worker._tick()

    items = [i for i in main.store.state["items"] if i["source"] == "claude"]
    assert items[0]["status"] == "done"
    assert items[0]["passed"] is False           # 중반 턴이어도 클로드는 패스하지 않는다
    assert "운휴" in items[0]["reply"] and "대기" in items[0]["reply"]
    assert len(calls) == 3
    assert "[재요청]" in calls[1] and "[강제 발언]" in calls[2]


def test_worker_claude_never_finishes_as_pass(session_headers, monkeypatch):
    """모델이 재요청에도 계속 PASS·빈 값을 내도 클로드는 passed=True로 넘기지 않고 발언을 확보한다."""
    import ai_worker

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        calls.append(user)
        return "PASS." if len(calls) < 3 else "   "

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)

    send(session_headers, message="김포 숙소 후보를 비교해줘", participants=["claude"])
    worker._tick()

    items = [i for i in main.store.state["items"] if i["source"] == "claude"]
    assert items[0]["status"] == "done"
    assert items[0]["passed"] is False
    assert items[0]["reply"] == ai_worker.CLAUDE_FALLBACK_REPLY
    assert "리스크 점검" in items[0]["reply"]
    assert len(calls) == 3


def test_worker_claude_api_error_is_exempt_from_pass_block(session_headers, monkeypatch):
    """클로드라도 API 오류·타임아웃은 예외 — 재요청 루프 없이 기존 실패 처리(MAX_ATTEMPTS 뒤 패스 정리)."""
    import ai_worker

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []

    def failing_call_model(agent, system, user, images=None):
        calls.append(user)
        raise RuntimeError("upstream timeout")

    monkeypatch.setattr(ai_worker, "call_model", failing_call_model)
    worker = ai_worker.AiWorker(main)

    send(session_headers, message="김포 숙소 후보를 비교해줘", participants=["claude"])
    for _ in range(ai_worker.MAX_ATTEMPTS):
        worker.error_until.clear()               # 쿨다운을 건너뛰고 시도 횟수를 채운다
        worker._tick()

    items = [i for i in main.store.state["items"] if i["source"] == "claude"]
    assert items[0]["status"] == "done"
    assert items[0]["passed"] is True             # API 실패는 예외 — 방이 멈추지 않게 패스로 정리
    assert not items[0].get("reply")
    assert len(calls) == ai_worker.MAX_ATTEMPTS  # 재요청 프롬프트 없이 시도 횟수만큼


# ---------------------------------------------------------------- 말투(존댓말)

def _tone_relay():
    class FakeRelay:
        NAMES = {"claude": "클로드", "gpt": "챗지피티", "gemini": "제미나이",
                 "rok": "그록", "web": "대표님"}

        def recent_context(self, agenda_id=None):
            return [{"name": "대표님", "source": "web", "text": "김포 숙소 비교해줘"}]

    return FakeRelay()


def test_worker_claude_and_gpt_match_gemini_rok_tone_with_polite_to_ceo():
    """클로드·챗지피티는 제미나이·그록과 같은 반말 대화체를 쓰고, 대표님께 직접 말할 때만
    존댓말(해요체)을 쓰도록 못 박는다(전면 존댓말 강제는 없어졌다)."""
    import ai_worker

    relay = _tone_relay()
    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 6,
               "participants": ["claude", "gpt", "gemini", "rok"], "mentioned": []}
    for agent in ("claude", "gpt"):
        #① 회의 발언 — 제미나이·그록과 같은 말투 줄
        item = {"source": agent, "topic": "김포 숙소 비교", "turn_index": 7,
                "rollcall": False}
        system, user = ai_worker.build_prompt(relay, item, meeting)
        for text in (system, user):
            assert "존댓말" in text
            assert "반말" in text
        assert "한국어 반말 대화체" in system
        assert "대표님께 직접 말하거나 보고할 때는 존댓말" in system
        assert "핵심부터 1~4문장" in system and "600자" in system
        assert "답변 전체를 존댓말" not in system      # 전면 존댓말 강제가 남아 있으면 안 된다
        assert "반말은 금지" not in system
        assert "[말투]" in user
        assert "비서들끼리 주고받을 때는 반말" in user

        #② 1:1 단독 요청(회의 없이 그 비서에게만 온 항목) — 대표님께 직접 답하므로 존댓말
        solo = {"source": agent, "message": "김포 숙소 후보 정리해줘", "rollcall": False}
        solo_system, solo_user = ai_worker.build_prompt(
            relay, solo, {"mode": "free", "meeting_turns": 0, "speech_count": 0,
                          "participants": [agent], "mentioned": []})
        assert "한국어 반말 대화체" in solo_system
        assert "대표님께 직접 말하거나 보고할 때는 존댓말" in solo_system
        assert "[말투]" in solo_user
        assert "답변 전체를 존댓말" not in solo_system

        #③ 소집·출석 답변 — 대표님께 직접 보고하는 한 문장이라 존댓말 그대로
        rs, ru = ai_worker.build_prompt(
            relay, {"source": agent, "topic": "집합", "rollcall": True}, meeting)
        assert "대표님께 존댓말(해요체), 정확히 한 문장" in rs
        assert "반말은 쓰지 않는다" in rs
        assert "한국어 반말, 정확히 한 문장" not in rs
        assert "[말투]" in ru


def test_worker_polite_tone_line_mirrors_gemini_rok_tone_line():
    """존댓말 비서의 말투 줄이 제미나이·그록의 말투 줄과 같은 형태·길이·리듬을 쓴다."""
    import ai_worker

    banmal = ai_worker.TONE_BANMAL_LINE
    polite = ai_worker.POLITE_SPEECH_GUIDE
    # 같은 불릿 한 줄로 시작·끝나고, 양끝 공백을 뺀 길이 차이가 크지 않다
    assert banmal.startswith("- ") and polite.startswith("- ")
    assert banmal.endswith("인사·자기소개·이름 반복은 하지 않는다.\n")
    assert polite.endswith("인사·자기소개·이름 반복은 하지 않는다.\n")
    assert "핵심부터 1~4문장, 방 상한 600자를 넘기지 않는다." in polite
    assert abs(len(polite) - len(banmal)) <= 40
    # 시스템 머리는 말투 줄만 다르고 나머지는 같다
    assert ai_worker.SYSTEM_HEAD_POLITE == ai_worker.SYSTEM_HEAD.replace(
        ai_worker.TONE_BANMAL_LINE, ai_worker.POLITE_SPEECH_GUIDE)


def test_worker_gemini_and_rok_keep_banmal():
    """제미나이·그록은 종전대로 반말 — 존댓말 지침이 섞이지 않는다."""
    import ai_worker

    relay = _tone_relay()
    meeting = {"mode": "free", "meeting_turns": 12, "speech_count": 6,
               "participants": ["gemini", "rok", "claude", "gpt"], "mentioned": []}
    for agent in ("gemini", "rok"):
        item = {"source": agent, "topic": "김포 숙소 비교", "turn_index": 7,
                "rollcall": False}
        system, user = ai_worker.build_prompt(relay, item, meeting)
        assert "한국어 반말 대화체" in system
        assert "존댓말" not in system and "존댓말" not in user
        assert "[존댓말]" not in user

        rs, ru = ai_worker.build_prompt(
            relay, {"source": agent, "topic": "집합", "rollcall": True}, meeting)
        assert "- 한국어 반말, 정확히 한 문장, 30자 안팎." in rs
        assert "존댓말" not in rs and "존댓말" not in ru
    # 제미나이·그록이 쓰는 공용 프롬프트는 종전 그대로다
    assert ai_worker.SYSTEM_PROMPT == (
        ai_worker.SYSTEM_HEAD + ai_worker.ANSWER_GUIDELINES
        + ai_worker.PARTICIPATION_GUIDE + ai_worker.OUTPUT_RULE)
    assert "한국어 반말 대화체" in ai_worker.SYSTEM_PROMPT
    assert "존댓말" not in ai_worker.SYSTEM_PROMPT


def test_worker_polite_tone_survives_claude_retries_and_fallback():
    """클로드 재요청·강제 발언 프롬프트에도 말투(비서끼리 반말·대표님께 존댓말)가 따라가고,
    대체 문장은 대표님이 읽으므로 존댓말이다."""
    import ai_worker

    for note in (ai_worker.CLAUDE_PASS_RETRY_NOTE, ai_worker.CLAUDE_FORCE_RETRY_NOTE):
        assert "존댓말" in note and "반말" in note
    assert "존댓말" in ai_worker.POLITE_RETRY_REMINDER
    assert "반말" in ai_worker.POLITE_RETRY_REMINDER
    # 재요청까지 모두 PASS면 이 문장이 그대로 대표님께 올라간다 → 반말이면 안 된다
    assert ai_worker.CLAUDE_FALLBACK_REPLY.endswith("막아야 해요.")
    assert "야 해." not in ai_worker.CLAUDE_FALLBACK_REPLY
    assert "확인되지 않았어." not in ai_worker.CLAUDE_FALLBACK_REPLY


def test_worker_claude_forced_retry_prompts_keep_polite_tone(session_headers, monkeypatch):
    """클로드 재요청 호출마다 말투 지침(대표님께 존댓말)이 실려 나간다."""
    import ai_worker

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        calls.append(user)
        if "[강제 발언]" in user:
            return "주말 오후엔 대기가 길어요. 입장권 시간 지정을 미리 해 두시는 게 안전해요."
        return "PASS"

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)

    result = send(session_headers, message="롯데월드 주말 방문 계획", participants=["claude"])
    for item in main.store.state["items"]:
        if item["source"] == "claude":
            item["turn_index"] = 9
    main.store.state["meetings"][result["meeting_id"]]["speech_count"] = 8
    worker._tick()

    assert len(calls) == 3
    for text in calls:
        assert "존댓말" in text


def test_worker_gpt_pass_retry_keeps_polite_tone(session_headers, monkeypatch):
    """챗지피티가 PASS를 내 다시 물을 때도 말투 지침(대표님께 존댓말)이 붙는다."""
    import ai_worker

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        calls.append((system, user))
        if len(calls) == 1:
            return "PASS"
        return "2박 7만 원대 후보부터 비교해 보시는 게 좋겠습니다."

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)

    send(session_headers, message="김포 숙소 후보 비교", participants=["gpt"])
    # 회의 초반(첫 3턴)이라 PASS가 막힌다 → 1회 재요청
    worker._tick()

    items = [i for i in main.store.state["items"] if i["source"] == "gpt"]
    assert items[0]["status"] == "done"
    assert items[0]["passed"] is False
    assert len(calls) == 2
    assert "대표님께 직접 말하거나 보고할 때는 존댓말" in calls[0][0]
    assert "[말투]" in calls[0][1]
    assert "존댓말" in calls[1][1]          # 재요청 문구에도 말투 재강조


# ---------------------------------------------------------------- 이미지(Vision)

def test_worker_prepare_vision_image_resizes_large_photo():
    """7MB급 큰 사진도 긴 변 2048px 이하·2MB 이하 JPEG(base64)로 줄인다."""
    import base64
    import io

    from PIL import Image

    import ai_worker

    # 원본: 4000x3000 노이즈 JPEG — 2MB를 훌쩍 넘는다
    big = Image.effect_noise((4000, 3000), 64).convert("RGB")
    buf = io.BytesIO()
    big.save(buf, format="JPEG", quality=95)
    raw = buf.getvalue()
    assert len(raw) > ai_worker.VISION_MAX_IMAGE_BYTES

    out = ai_worker.prepare_vision_image(raw)
    assert out is not None
    assert out["media_type"] == "image/jpeg"
    assert out["size"] <= ai_worker.VISION_MAX_IMAGE_BYTES
    assert max(out["width"], out["height"]) <= ai_worker.VISION_MAX_SIDE
    decoded = Image.open(io.BytesIO(base64.b64decode(out["data"])))
    assert decoded.format == "JPEG"
    assert max(decoded.size) <= ai_worker.VISION_MAX_SIDE
    assert ai_worker.VISION_MAX_SIDE >= 2048
    # 작은 사진과 투명 PNG도 JPEG로 정규화된다
    small = io.BytesIO()
    Image.new("RGBA", (320, 200), (255, 0, 0, 0)).save(small, format="PNG")
    out2 = ai_worker.prepare_vision_image(small.getvalue())
    assert out2 is not None and out2["media_type"] == "image/jpeg"
    assert (out2["width"], out2["height"]) == (320, 200)
    # 깨진 데이터는 조용히 건너뛴다
    assert ai_worker.prepare_vision_image(b"not-an-image") is None


def test_worker_vision_type_guide_distinguishes_document_and_scene():
    """사진 유형 구분 지침: 글자 중심 사진은 배경 묘사 금지·텍스트 직접 읽기,
    시각 대상이 주제인 사진만 배경·분위기 분석."""
    import ai_worker

    guide = ai_worker.VISION_TYPE_GUIDE
    # 1) 문서·영수증·화면 캡처 등 글자 중심
    for word in ("문서", "서류", "표", "영수증", "화면 캡처", "메모"):
        assert word in guide
    assert "책상·배경·촬영 장소" in guide
    assert "주변 묘사는 하지 마라" in guide
    assert "텍스트·수치·조항" in guide
    assert "직접 읽어서" in guide
    assert "인용" in guide
    # 2) 시각 대상이 주제인 사진만 배경·위치·분위기 분석
    for word in ("풍경", "장소", "음식", "제품", "인물"):
        assert word in guide
    assert "배경·위치·분위기·외관" in guide
    # 읽히지 않는 글자는 읽은 책하지 않는다
    assert "흐리" in guide and "밝혀라" in guide


def test_worker_vision_type_guide_absent_without_images(
        session_headers, monkeypatch):
    """사진이 없는 일반 텍스트 발언에는 사진 유형 지침이 붙지 않는다."""
    import ai_worker

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        calls.append({"user": user, "images": list(images or [])})
        return "확인했다."

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)
    send(session_headers, message="사진 없는 안건 토론을 시작합니다",
         participants=["gemini"])
    worker._tick()
    assert len(calls) == 1
    assert calls[0]["images"] == []
    assert "첨부 사진" not in calls[0]["user"]
    assert "주변 묘사는 하지 마라" not in calls[0]["user"]


def test_worker_gemini_includes_inline_image(monkeypatch):
    """Gemini 페이로드에 inline_data(이미지) 파트가 텍스트와 함께 들어간다."""
    import ai_worker

    captured = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"candidates": [
                {"content": {"parts": [{"text": "사진 확인"}]}}]}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, params=None, json=None):
            captured["json"] = json
            return FakeResponse()

    monkeypatch.setattr(ai_worker.httpx, "Client", FakeClient)
    images = [{"media_type": "image/jpeg", "data": "QUJD"}]
    text = ai_worker._gemini("gemini-3.5-flash", "test-key", "시스템", "사용자", images)

    assert text == "사진 확인"
    parts = captured["json"]["contents"][0]["parts"]
    assert {"inline_data": {"mime_type": "image/jpeg", "data": "QUJD"}} in parts
    assert parts[-1] == {"text": "사용자"}


def test_worker_openai_compat_includes_image_url(monkeypatch):
    """OpenAI·xAI 페이로드의 user content가 텍스트 + image_url(data URI) 목록이 된다."""
    import ai_worker

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)  # 이 테스트는 xAI 직결 경로 고정
    captured = []

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": "사진 확인"}}]}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, headers=None, json=None):
            captured.append((url, json))
            return FakeResponse()

    monkeypatch.setattr(ai_worker.httpx, "Client", FakeClient)
    images = [{"media_type": "image/jpeg", "data": "QUJD"}]
    ai_worker._openai_style("https://api.openai.com/v1/chat/completions",
                            "gpt-4o-mini", "test-key", "시스템", "사용자", images)
    ai_worker._dispatch("rok", "grok-3-mini", "test-key", "시스템", "사용자", images)

    assert captured[0][0] == "https://api.openai.com/v1/chat/completions"
    assert captured[1][0] == "https://api.x.ai/v1/chat/completions"
    for _, payload in captured:
        content = payload["messages"][1]["content"]
        assert isinstance(content, list)
        assert content[0] == {"type": "text", "text": "사용자"}
        assert content[1] == {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,QUJD"},
        }


def test_worker_anthropic_includes_base64_image(monkeypatch):
    """Anthropic 페이로드에 type=image(base64 source) 블록이 들어간다."""
    import ai_worker

    captured = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"content": [{"type": "text", "text": "사진 확인"}]}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, headers=None, json=None):
            captured["json"] = json
            return FakeResponse()

    monkeypatch.setattr(ai_worker.httpx, "Client", FakeClient)
    images = [{"media_type": "image/jpeg", "data": "QUJD"}]
    text = ai_worker._anthropic("claude-haiku-5-5", "test-key", "시스템", "사용자", images)

    assert text == "사진 확인"
    payload = captured["json"]
    assert "temperature" not in payload
    content = payload["messages"][0]["content"]
    assert content[0] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"},
    }
    assert content[1] == {"type": "text", "text": "사용자"}


def test_worker_vision_sends_image_on_discussion_but_not_rollcall(
        session_headers, monkeypatch):
    """소집(rollcall)에는 이미지를 붙이지 않고, 일반 안건/토론에는 회의의 사진을 보낸다."""
    import base64
    import io as _io

    from PIL import Image

    import ai_worker

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []

    def fake_call_model(agent, system, user, images=None):
        calls.append({"agent": agent, "user": user, "images": list(images or [])})
        return "사진 확인했다."

    monkeypatch.setattr(ai_worker, "call_model", fake_call_model)
    worker = ai_worker.AiWorker(main)

    buf = _io.BytesIO()
    Image.new("RGB", (2400, 1800), (20, 120, 200)).save(buf, format="PNG")
    meta = upload(session_headers, name="photo.png", data=buf.getvalue(),
                  ctype="image/png").json()["attachment"]

    # 1) 소집: 사진이 같은 회의에 있어도 이미지를 보내지 않는다
    result = send(session_headers, message="집합", participants=["gemini"])
    worker._tick()
    assert len(calls) == 1
    assert calls[0]["images"] == []
    assert "첨부 사진" not in calls[0]["user"]

    # 2) 같은 회의에 사진 말풍선 개입 → 일반 토론 항목에는 사진 1장이 붙는다
    resp = client.post("/api/chat/send", headers=session_headers, json={
        "message": "사진 내용 좀 봐줘",
        "meeting_id": result["meeting_id"],
        "attachments": [meta["id"]],
    })
    assert resp.status_code == 200, resp.text
    worker._tick()
    assert len(calls) == 2
    sent = calls[1]["images"]
    assert len(sent) == 1
    assert sent[0]["media_type"] == "image/jpeg"
    assert sent[0]["size"] <= ai_worker.VISION_MAX_IMAGE_BYTES
    decoded = Image.open(_io.BytesIO(base64.b64decode(sent[0]["data"])))
    assert max(decoded.size) <= ai_worker.VISION_MAX_SIDE
    assert "첨부 사진" in calls[1]["user"]
    # 사진 유형 구분 지침도 함께 들어간다
    assert "문서·서류·표·영수증·화면 캡처·메모" in calls[1]["user"]
    assert "주변 묘사는 하지 마라" in calls[1]["user"]
    assert "풍경·장소·음식·제품·인물" in calls[1]["user"]

    # 3) 다시 소집이 들어오면 같은 회의의 사진이 있어도 붙이지 않는다
    resp = client.post("/api/chat/send", headers=session_headers, json={
        "message": "집합", "meeting_id": result["meeting_id"],
    })
    assert resp.status_code == 200, resp.text
    assert resp.json()["rollcall"] is True
    worker._tick()
    assert len(calls) == 3
    assert calls[2]["images"] == []


# ------------------------------------------------ 그록(rok) OpenRouter 경로
def _capture_openai_compat(monkeypatch, ai_worker, statuses=None):
    """OpenAI 호환 호출을 가로채 URL·헤더·본문을 모은다.

    statuses를 주면 호출 순서대로 그 상태 코드를 돌려준다(그 뒤는 200).
    """
    calls = []
    queue = list(statuses or [])

    class FakeResponse:
        def __init__(self, status_code):
            self.status_code = status_code
            self.text = '{"error": {"message": "payload rejected"}}'

        def raise_for_status(self):
            if self.status_code >= 400:
                import httpx

                request = httpx.Request("POST", "https://example.test")
                raise httpx.HTTPStatusError("error", request=request, response=self)

        def json(self):
            return {"choices": [{"message": {"content": "그록 확인"}}]}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, headers=None, json=None):
            status = queue.pop(0) if queue else 200
            calls.append({"url": url, "headers": headers, "json": json, "status": status})
            return FakeResponse(status)

    monkeypatch.setattr(ai_worker.httpx, "Client", FakeClient)
    return calls


def test_worker_rok_prefers_openrouter_when_key_present(monkeypatch):
    """OPENROUTER_API_KEY가 있으면 그록은 xAI 직결이 아니라 OpenRouter로 간다.

    Render의 XAI_API_KEY는 잔액 0으로 403을 내므로, xAI를 먼저 부르지 않아야 한다.
    """
    import ai_worker

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-key")

    calls = _capture_openai_compat(monkeypatch, ai_worker)
    text = ai_worker.call_model("rok", "시스템", "사용자")

    assert text == "그록 확인"
    assert len(calls) == 1                     # xAI 직결 시도 없이 한 번만 호출
    assert calls[0]["url"] == ai_worker.OPENROUTER_URL
    assert calls[0]["json"]["model"] == "x-ai/grok-4.20"
    assert calls[0]["headers"]["Authorization"] == "Bearer or-key"
    assert calls[0]["headers"]["HTTP-Referer"] == "https://pickle.com"
    assert calls[0]["headers"]["X-Title"] == "Pickle AI Office"
    assert ai_worker.route_for("rok") == "openrouter"
    assert ai_worker.api_key("rok") == "or-key"


def test_worker_rok_uses_xai_direct_without_openrouter_key(monkeypatch):
    """OpenRouter 키가 없을 때만 기존 xAI 직결 경로를 쓴다."""
    import ai_worker

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("XAI_API_KEY", "xai-key")
    monkeypatch.delenv("XAI_MODEL", raising=False)

    calls = _capture_openai_compat(monkeypatch, ai_worker)
    ai_worker.call_model("rok", "시스템", "사용자")

    assert calls[0]["url"] == "https://api.x.ai/v1/chat/completions"
    assert calls[0]["json"]["model"] == ai_worker.DEFAULT_MODEL["rok"]
    assert calls[0]["headers"]["Authorization"] == "Bearer xai-key"
    assert ai_worker.route_for("rok") == "xai"
    assert ai_worker.key_env_for("rok") == "XAI_API_KEY"


def test_worker_rok_openrouter_model_env_overrides_xai_model(monkeypatch):
    """OpenRouter 경로에서는 XAI_MODEL(xAI 모델명) 대신 OPENROUTER_MODEL을 쓴다."""
    import ai_worker

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-key")
    monkeypatch.setenv("XAI_MODEL", "grok-3-mini")
    monkeypatch.setenv("OPENROUTER_MODEL", "x-ai/grok-4.20-fast")

    calls = _capture_openai_compat(monkeypatch, ai_worker)
    ai_worker.call_model("rok", "시스템", "사용자")

    assert calls[0]["json"]["model"] == "x-ai/grok-4.20-fast"


def test_worker_rok_status_reports_openrouter_route(monkeypatch):
    """/api/chat/ai-status: OpenRouter 키만 있어도 rok이 enabled·준비 상태로 보여야 한다."""
    import ai_worker

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_MODEL", raising=False)

    snapshot = ai_worker.status_snapshot()
    row = snapshot["agents"]["rok"]

    assert row["enabled"] is True
    assert "rok" in snapshot["enabled"]
    assert row["route"] == "openrouter"
    assert row["key_env"] == "OPENROUTER_API_KEY"
    assert row["provider"] == "OpenRouter (xAI Grok)"
    assert row["model"] == "x-ai/grok-4.20"

    # XAI_API_KEY만 있을 때는 기존대로 xAI 직결로 보고한다
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("XAI_API_KEY", "xai-key")
    row = ai_worker.status_snapshot()["agents"]["rok"]
    assert row["enabled"] is True
    assert row["route"] == "xai"
    assert row["provider"] == "xAI"


def test_worker_rok_openrouter_falls_back_to_text_only_on_image_error(monkeypatch):
    """OpenRouter가 이미지 페이로드를 거부하면 사진을 빼고 텍스트만으로 한 번 더 보낸다."""
    import ai_worker

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    calls = _capture_openai_compat(monkeypatch, ai_worker, statuses=[400])

    images = [{"media_type": "image/jpeg", "data": "QUJD"}]
    text = ai_worker.call_model("rok", "시스템", "사용자", images)

    assert text == "그록 확인"
    assert len(calls) == 2
    assert calls[0]["url"] == ai_worker.OPENROUTER_URL
    first = calls[0]["json"]["messages"][1]["content"]
    assert isinstance(first, list)                  # 첫 요청에는 사진이 실린다
    assert first[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    second = calls[1]["json"]["messages"][1]["content"]
    assert second == "사용자"                        # 두 번째는 텍스트만
    assert calls[1]["headers"]["X-Title"] == "Pickle AI Office"


def test_worker_rok_openrouter_other_errors_do_not_drop_images(monkeypatch):
    """401·402(키·크레딧 문제)는 사진과 무관하므로 텍스트 재시도로 숨기지 않고 그대로 올린다."""
    import ai_worker
    import httpx

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    calls = _capture_openai_compat(monkeypatch, ai_worker, statuses=[402])

    images = [{"media_type": "image/jpeg", "data": "QUJD"}]
    with pytest.raises(httpx.HTTPStatusError):
        ai_worker.call_model("rok", "시스템", "사용자", images)
    assert len(calls) == 1


def test_worker_rok_openrouter_fallback_model_ignores_xai_setting(monkeypatch):
    """OpenRouter 경로의 대체 모델은 OPENROUTER_FALLBACK_MODEL만 본다."""
    import ai_worker

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.delenv("XAI_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_FALLBACK_MODEL", raising=False)
    assert ai_worker.fallback_for("rok") == ""
    monkeypatch.setenv("OPENROUTER_FALLBACK_MODEL", "x-ai/grok-4.20")
    assert ai_worker.fallback_for("rok") == "x-ai/grok-4.20"


# ---------------------------------------------------------------- 동일 본문 해시 차단

LONG_BODY = "피클 검수 의견입니다. 회의가 제 발언 전에 종료되어 검수표를 남기지 못했습니다."


def test_agent_message_duplicate_long_body_blocked():
    assert agent_message(source="pickle", message=LONG_BODY).status_code == 200
    resp = agent_message(source="pickle", message=LONG_BODY)
    assert resp.status_code == 409
    # 공백만 다른 재전송도 같은 본문으로 본다
    resp = agent_message(source="pickle", message=LONG_BODY.replace(" ", "  "))
    assert resp.status_code == 409
    # 다른 발언자의 같은 본문은 막지 않는다
    assert agent_message(source="muse", message=LONG_BODY).status_code == 200


def test_agent_message_short_repeat_allowed():
    # 출석 인사 같은 짧은 반복은 정당한 반복이라 막지 않는다
    assert agent_message(source="muse", message="출석했습니다, 안건 주시면 바로 시작할게요.").status_code == 200
    assert agent_message(source="muse", message="출석했습니다, 안건 주시면 바로 시작할게요.").status_code == 200


def test_reply_duplicate_long_body_blocked(session_headers):
    send(session_headers, message="중복 차단 테스트", mode="free",
         participants=["muse", "pickle"], turns=12)
    muse_items = pending("muse")
    assert muse_items
    reply(muse_items[0]["id"], LONG_BODY)
    # 같은 회의에서 같은 발언자가 동일 본문을 다시 게시하면 차단
    muse_items = pending("muse")
    if muse_items:
        resp = client.post("/api/chat/reply",
                           json={"id": muse_items[0]["id"], "reply": LONG_BODY},
                           headers=API)
        assert resp.status_code == 409


def test_reset_all_deletes_originals_and_resets_seq(session_headers):
    # 키 없이는 호출 불가
    assert client.post("/api/chat/reset-all").status_code == 401
    send(session_headers, participants=["muse", "pickle"],
         meeting_turns=4, mode="round")
    assert client.get("/api/chat/agent-feed", headers=API).json()["total_items"] > 0
    resp = client.post("/api/chat/reset-all", headers=API)
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True and body["total_items"] == 0
    assert body["deleted_items"] > 0 and body["deleted_meetings"] == 1
    feed = client.get("/api/chat/agent-feed", headers=API).json()
    assert feed["total_items"] == 0 and feed["items"] == []
    assert feed["active_meetings"] == [] and feed["ended_meetings"] == []
    assert feed["agendas"] == []
    assert client.get("/api/chat/muse-wake").json() == {"wake": False, "active": False}
    assert main.store.state["next_seq"] == 1
