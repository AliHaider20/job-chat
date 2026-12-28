"""Tests for the interview brain — phase logic, message building, and streaming — no LLM."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import pytest

from config import ConfigError
from interview import (
    KICKOFF,
    CLOSING_LINE,
    PHASES,
    PROVIDER_BASE_URLS,
    PROVIDER_DEFAULT_MODELS,
    _Session,
    advance_phase,
    build_messages,
    is_end_request,
    make_interviewer,
    provider_candidates,
    resolve_provider,
    select_provider,
)

ALL_KEYS = {"openrouter": "or-k", "groq": "gq-k", "google": "gg-k"}


# ── advance_phase ────────────────────────────────────────────────────────────

def test_advance_phase_moves_after_cap():
    s = _Session(asked_in_phase=3)
    advance_phase(s, max_per_phase=3)
    assert s.phase_index == 1
    assert s.asked_in_phase == 0


def test_advance_phase_waits_below_cap():
    s = _Session(asked_in_phase=2)
    advance_phase(s, max_per_phase=3)
    assert s.phase_index == 0


def test_advance_phase_never_past_last():
    s = _Session(phase_index=len(PHASES) - 1, asked_in_phase=99)
    advance_phase(s, max_per_phase=3)
    assert s.phase_index == len(PHASES) - 1


# ── build_messages ─────────────────────────────────────────────────────────

def test_build_messages_grounds_and_maps_roles():
    msgs = build_messages(
        "SYS", "PROFILE", "JOBDESC", "technical",
        [("candidate", "hi"), ("interviewer", "welcome")], "my answer",
    )
    assert isinstance(msgs[0], SystemMessage)
    assert "technical" in msgs[0].content
    assert "PROFILE" in msgs[0].content and "JOBDESC" in msgs[0].content
    assert isinstance(msgs[1], HumanMessage) and msgs[1].content == "hi"
    assert isinstance(msgs[2], AIMessage) and msgs[2].content == "welcome"
    assert isinstance(msgs[3], HumanMessage) and msgs[3].content == "my answer"


def test_build_messages_adds_kickoff_when_nothing_from_candidate_yet():
    # Gemini 400s on a system-only request, so there must always be a user turn.
    msgs = build_messages("SYS", "P", "J", "intro", [], "   ")
    assert len(msgs) == 2
    assert isinstance(msgs[1], HumanMessage) and msgs[1].content == KICKOFF


def test_build_messages_always_contains_a_user_turn():
    histories = [[], [("interviewer", "hi")], [("candidate", "yo")]]
    for history in histories:
        msgs = build_messages("SYS", "P", "J", "intro", history, "")
        assert any(isinstance(m, HumanMessage) for m in msgs), history


# ── make_interviewer ─────────────────────────────────────────────────────────

class _FakeChunk:
    def __init__(self, content):
        self.content = content


class _FakeLLM:
    def __init__(self, pieces):
        self.pieces = pieces
        self.calls = []  # messages passed to each .stream()

    def stream(self, messages):
        self.calls.append(messages)
        return iter(_FakeChunk(p) for p in self.pieces)


def test_make_interviewer_streams_and_advances_phase():
    llm = _FakeLLM(["Tell me ", "about X."])
    respond = make_interviewer(llm, "PROFILE", "JD", max_per_phase=1)

    assert list(respond("", "t1")) == ["Tell me ", "about X."]
    assert "Current phase: intro" in llm.calls[0][0].content  # first question is intro

    assert list(respond("here is my background", "t1")) == ["Tell me ", "about X."]
    assert "Current phase: behavioral" in llm.calls[1][0].content  # cap=1 → advanced
    assert any(getattr(m, "content", "") == "here is my background" for m in llm.calls[1])


def test_make_interviewer_isolates_threads():
    llm = _FakeLLM(["Q."])
    respond = make_interviewer(llm, "P", "J", max_per_phase=1)
    list(respond("a", "one"))
    list(respond("b", "two"))
    # thread "two" is still in intro — thread "one" advancing must not leak into it
    assert "Current phase: intro" in llm.calls[-1][0].content


def test_make_interviewer_records_transcript():
    llm = _FakeLLM(["Welcome."])
    respond = make_interviewer(llm, "P", "J")
    list(respond("hello", "t1"))
    assert respond.transcript("t1") == [("candidate", "hello"), ("interviewer", "Welcome.")]
    assert respond.ended("t1") is False


# ── ending the interview ─────────────────────────────────────────────────────

def test_provider_defaults_to_openrouter_when_all_keys_present():
    choice = select_provider(ALL_KEYS)
    assert choice.name == "openrouter"
    assert choice.base_url == PROVIDER_BASE_URLS["openrouter"]
    assert choice.model == PROVIDER_DEFAULT_MODELS["openrouter"]


def test_provider_falls_through_to_google_when_it_is_the_only_key():
    choice = select_provider({"google": "gg-k"})
    assert choice.name == "google"
    assert "generativelanguage.googleapis.com" in choice.base_url
    assert choice.model == PROVIDER_DEFAULT_MODELS["google"]


def test_provider_can_be_forced_past_openrouter():
    choice = select_provider(ALL_KEYS, forced="google")
    assert choice.name == "google" and choice.api_key == "gg-k"


def test_model_override_wins_over_provider_default():
    assert select_provider(ALL_KEYS, model_override="my/model").model == "my/model"


def test_unknown_forced_provider_is_rejected():
    with pytest.raises(ConfigError, match="INTERVIEW_PROVIDER"):
        select_provider(ALL_KEYS, forced="openai")


def test_forced_provider_without_its_key_is_rejected():
    with pytest.raises(ConfigError, match="not set"):
        select_provider({"openrouter": "or-k"}, forced="google")


def test_no_keys_at_all_is_rejected():
    with pytest.raises(ConfigError, match="No interview LLM key"):
        select_provider({})


# ── provider preflight and fallback ──────────────────────────────────────────

def test_candidates_are_ordered_openrouter_first():
    assert [c.name for c in provider_candidates(ALL_KEYS)] == ["openrouter", "groq", "google"]


def test_candidates_skip_providers_without_a_key():
    assert [c.name for c in provider_candidates({"groq": "g", "google": "x"})] == ["groq", "google"]


def test_resolve_falls_back_when_the_first_provider_fails():
    tried = []

    def probe(choice):  # openrouter is rate-limited, groq has no key here
        tried.append(choice.name)
        return "429 free-models-per-day" if choice.name == "openrouter" else None

    choice = resolve_provider(keys={"openrouter": "or-k", "google": "gg-k"},
                              forced="", model_override="", probe_fn=probe)
    assert tried == ["openrouter", "google"]
    assert choice.name == "google"


def test_resolve_uses_the_first_provider_that_answers():
    choice = resolve_provider(keys=ALL_KEYS, forced="", model_override="",
                              probe_fn=lambda c: None)
    assert choice.name == "openrouter"


def test_resolve_reports_every_failure_when_none_answer():
    with pytest.raises(ConfigError, match="No interview LLM provider answered"):
        resolve_provider(keys=ALL_KEYS, forced="", model_override="",
                         probe_fn=lambda c: f"{c.name} down")


def test_resolve_can_skip_probing():
    choice = resolve_provider(verify=False, keys=ALL_KEYS, forced="", model_override="",
                              probe_fn=lambda c: pytest.fail("must not probe"))
    assert choice.name == "openrouter"


def test_is_end_request_detects_phrases():
    assert is_end_request("ok end the interview please")
    assert is_end_request("I think that's all for me")
    assert not is_end_request("I ended the migration early")
    assert not is_end_request("")


def test_end_request_closes_out_without_calling_the_model():
    llm = _FakeLLM(["should not be used"])
    respond = make_interviewer(llm, "P", "J")
    assert list(respond("please end the interview", "t1")) == [CLOSING_LINE]
    assert llm.calls == []            # no model call on the closing turn
    assert respond.ended("t1") is True
    assert respond.transcript("t1")[-1] == ("interviewer", CLOSING_LINE)
