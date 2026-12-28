"""Voice loop for the mock interviewer.

A voice turn is just three steps:

    candidate audio ──▶ speech-to-text ──▶ the interview brain (text) ──▶ text-to-speech ──▶ audio

FastRTC owns the hard parts we do NOT write here: WebRTC transport, Silero VAD, turn
detection (it calls our handler once the candidate stops speaking), and barge-in (it cuts
our audio off the moment they start talking again).

Two deliberate design choices:

* **Provider seam.** Everything provider-specific lives in `transcribe()` and `speak()`.
  They call the Deepgram REST API (Nova-3 for STT, Aura-2 for TTS); swapping to local
  Moonshine/Kokoro, or any other vendor, is a change to just those two functions.
* **FastRTC loads lazily.** FastRTC is imported only inside the functions that build the
  stream, so the test suite and the pure sentence logic below run without it installed.
"""

import logging
import re
from collections.abc import Callable, Iterator
from functools import lru_cache

import httpx
import numpy as np

from config import ConfigError, get_settings

logger = logging.getLogger(__name__)

# Deepgram endpoints and defaults. Aura returns raw little-endian 16-bit PCM at this rate,
# which FastRTC plays directly; swap the model/voice names here to change accent or language.
_STT_URL = "https://api.deepgram.com/v1/listen"
_TTS_URL = "https://api.deepgram.com/v1/speak"
_STT_MODEL = "nova-3"
_TTS_MODEL = "aura-2-thalia-en"
_TTS_SAMPLE_RATE = 24000

# A reply callable: given the candidate's words and their conversation thread id, yield the
# interviewer's reply as text pieces — one token, one sentence, or the whole string all work.
# It is injected (app.py wires it to the LangGraph interview nodes) so this file never imports
# the graph and stays testable on its own.
Brain = Callable[[str, str], Iterator[str]]


# ── Provider seam: local now; Deepgram later changes only these two functions ────────────────

@lru_cache(maxsize=1)
def _client() -> httpx.Client:
    return httpx.Client(timeout=30.0)


def _api_key() -> str:
    key = get_settings(require_api_key=False).deepgram_api_key
    if not key:
        raise ConfigError("DEEPGRAM_API_KEY is not set; it is required for the voice interviewer.")
    return key


def _to_pcm16(samples) -> bytes:
    """FastRTC's audio array → little-endian 16-bit PCM bytes for Deepgram."""
    arr = np.asarray(samples).flatten()
    if np.issubdtype(arr.dtype, np.floating):  # FastRTC may hand us float32 in [-1, 1]
        arr = np.clip(arr, -1.0, 1.0) * 32767.0
    return arr.astype("<i2").tobytes()


def transcribe(audio) -> str:
    """Candidate audio `(sample_rate, samples)` → text, via Deepgram Nova-3."""
    sample_rate, samples = audio
    resp = _client().post(
        _STT_URL,
        params={"model": _STT_MODEL, "encoding": "linear16", "sample_rate": sample_rate,
                "channels": 1, "smart_format": "true"},
        headers={"Authorization": f"Token {_api_key()}", "Content-Type": "application/octet-stream"},
        content=_to_pcm16(samples),
    )
    resp.raise_for_status()
    alternatives = resp.json()["results"]["channels"][0]["alternatives"]
    return alternatives[0]["transcript"] if alternatives else ""


def speak(text: str):
    """Text → a stream of `(sample_rate, samples)` audio chunks, via Deepgram Aura-2."""
    with _client().stream(
        "POST", _TTS_URL,
        params={"model": _TTS_MODEL, "encoding": "linear16",
                "sample_rate": _TTS_SAMPLE_RATE, "container": "none"},
        headers={"Authorization": f"Token {_api_key()}", "Content-Type": "application/json"},
        json={"text": text},
    ) as resp:
        resp.raise_for_status()
        buffer = b""
        for chunk in resp.iter_bytes():
            buffer += chunk
            aligned = len(buffer) - len(buffer) % 2  # yield whole 16-bit samples only
            if aligned:
                yield _TTS_SAMPLE_RATE, np.frombuffer(buffer[:aligned], dtype="<i2").reshape(1, -1)
                buffer = buffer[aligned:]


# ── Sentence batching: speak sentence 1 while the brain is still writing sentence 2 ──────────

# shortcut: splits on . ! ? so a decimal ("3.14") or abbreviation can break mid-sentence —
# at worst TTS pauses oddly. Upgrade to a real sentence tokenizer only if the audio sounds choppy.
_SENTENCE_END = re.compile(r"(.+?[.!?])(?:\s+|$)", re.DOTALL)


def iter_sentences(pieces: Iterator[str]) -> Iterator[str]:
    """Regroup a stream of text pieces into whole sentences so TTS can start early.

    Flushes each sentence as soon as its terminator arrives; emits whatever is left at the end.
    This is the only genuinely new logic in the file — hence the self-check at the bottom.
    """
    buffer = ""
    for piece in pieces:
        buffer += piece
        while (m := _SENTENCE_END.match(buffer)):
            yield m.group(1).strip()
            buffer = buffer[m.end():]
    tail = buffer.strip()
    if tail:
        yield tail


# ── The handler FastRTC calls once per candidate turn ────────────────────────────────────────

def make_handler(respond: Brain, thread_id: str, on_turn_end=None):
    """Build the per-turn generator for one interview session.

    `on_turn_end(answer, reply, thread_id)` may return extra markdown to SHOW (not speak) —
    used to drop the end-of-interview scorecard on screen without reading it aloud.
    """
    from fastrtc import AdditionalOutputs  # non-audio payloads for the transcript UI

    def interview_turn(audio):
        answer = transcribe(audio)
        if not answer.strip():
            return  # VAD caught noise, not speech — say nothing
        logger.info("[voice] candidate: %.80s", answer)
        yield AdditionalOutputs({"role": "user", "content": answer})

        reply = ""
        for sentence in iter_sentences(respond(answer, thread_id)):
            reply += sentence + " "
            for chunk in speak(sentence):
                yield chunk  # audio out — FastRTC interrupts this stream on barge-in
        logger.info("[voice] interviewer: %.80s", reply)
        yield AdditionalOutputs({"role": "assistant", "content": reply.strip()})

        if on_turn_end:
            extra = on_turn_end(answer, reply.strip(), thread_id)
            if extra:
                yield AdditionalOutputs({"role": "assistant", "content": extra})

    return interview_turn


def build_voice_stream(respond: Brain, thread_id: str, concurrency_limit: int = 2, on_turn_end=None):
    """A send/receive audio Stream wired to the interview brain, with a live transcript.

    FastRTC currently pins gradio<6, so this runs as its OWN app/Space, separate from app.py
    (gradio 6), until FastRTC supports 6. The AdditionalOutputs the handler yields feed the
    transcript chatbot via additional_outputs_handler.
    """
    import gradio as gr
    from fastrtc import ReplyOnPause, Stream

    return Stream(
        handler=ReplyOnPause(make_handler(respond, thread_id, on_turn_end)),
        modality="audio",
        mode="send-receive",
        concurrency_limit=concurrency_limit,  # your per-box concurrency ceiling lives here
        additional_outputs=[gr.Chatbot(label="Transcript", type="messages")],
        additional_outputs_handler=lambda prev, msg: (prev or []) + [msg],
    )


# ── self-check: run `python voice.py` (no FastRTC needed) ────────────────────────────────────

if __name__ == "__main__":
    got = list(iter_sentences(iter(["Hello the", "re. How ar", "e you?", " I'm good"])))
    assert got == ["Hello there.", "How are you?", "I'm good"], got
    assert list(iter_sentences(iter(["no terminator"]))) == ["no terminator"]
    assert list(iter_sentences(iter([]))) == []
    print("iter_sentences OK")
