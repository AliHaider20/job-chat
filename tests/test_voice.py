"""Tests for the voice loop — pure logic only, no FastRTC or models required.

`transcribe`/`speak`/`build_voice_stream` are thin glue over FastRTC and are intentionally
not tested here (they'd mean mocking an external lib whose API isn't pinned yet). What is
worth testing is the sentence batching and the per-turn control flow, both of which run
without the dependency.
"""

import sys
import types

import pytest

import voice


# ── iter_sentences: the one piece of real new logic ──────────────────────────

def test_iter_sentences_splits_across_pieces():
    pieces = ["Hello the", "re. How ar", "e you?", " I'm good"]
    assert list(voice.iter_sentences(iter(pieces))) == ["Hello there.", "How are you?", "I'm good"]


def test_iter_sentences_multiple_terminators_in_one_piece():
    assert list(voice.iter_sentences(iter(["One. Two! Three?"]))) == ["One.", "Two!", "Three?"]


def test_iter_sentences_emits_unterminated_tail():
    assert list(voice.iter_sentences(iter(["no terminator"]))) == ["no terminator"]


def test_iter_sentences_empty_stream():
    assert list(voice.iter_sentences(iter([]))) == []


def test_iter_sentences_ignores_whitespace_only_tail():
    assert list(voice.iter_sentences(iter(["Done.", "   "]))) == ["Done."]


# ── make_handler: the per-turn control flow, with a fake FastRTC ─────────────

@pytest.fixture
def fake_fastrtc(monkeypatch):
    """Inject a stand-in `fastrtc` module so make_handler imports without the real dependency."""
    mod = types.ModuleType("fastrtc")

    class AdditionalOutputs:
        def __init__(self, data):
            self.data = data

    mod.AdditionalOutputs = AdditionalOutputs
    monkeypatch.setitem(sys.modules, "fastrtc", mod)
    return AdditionalOutputs


def test_handler_transcribes_runs_brain_then_speaks(fake_fastrtc, monkeypatch):
    monkeypatch.setattr(voice, "transcribe", lambda audio: "tell me about yourself")
    monkeypatch.setattr(voice, "speak", lambda text: iter([(16000, text)]))  # 1 "audio" chunk = the text

    def brain(answer, thread_id):
        assert (answer, thread_id) == ("tell me about yourself", "t1")
        yield "Sure. "
        yield "Here goes."

    out = list(voice.make_handler(brain, "t1")(audio=(16000, b"...")))

    extras = [o for o in out if isinstance(o, fake_fastrtc)]
    audio = [o for o in out if not isinstance(o, fake_fastrtc)]
    assert extras[0].data == {"role": "user", "content": "tell me about yourself"}
    assert extras[-1].data == {"role": "assistant", "content": "Sure. Here goes."}
    assert audio == [(16000, "Sure."), (16000, "Here goes.")]  # one chunk per batched sentence


def test_handler_skips_noise(fake_fastrtc, monkeypatch):
    monkeypatch.setattr(voice, "transcribe", lambda audio: "   ")
    ran = []

    def brain(answer, thread_id):
        ran.append(answer)
        yield "x"

    assert list(voice.make_handler(brain, "t1")(audio=(16000, b""))) == []
    assert ran == []  # brain must not run on empty speech
