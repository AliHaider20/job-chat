"""Live Deepgram round-trip smoke test — no microphone, no FastRTC.

Uses Deepgram TTS to synthesize a sentence, then feeds that audio straight back into
Deepgram STT. If the text comes back, then STT, TTS, the PCM conversion and the sample
rate are all correct. Needs DEEPGRAM_API_KEY in .env / ~/.env.

    python voice_smoke.py
"""

import wave

import numpy as np

from voice import _TTS_SAMPLE_RATE, speak, transcribe

TEXT = "Hello, this is a test of the voice interviewer."


def main() -> None:
    # 1) TTS: collect the streamed chunks into one int16 array.
    audio = np.concatenate([arr.reshape(-1) for _sr, arr in speak(TEXT)])
    sr = _TTS_SAMPLE_RATE

    # Save it so you can LISTEN — chipmunk/slow playback means the sample rate is wrong.
    with wave.open("tts_out.wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(audio.astype("<i2").tobytes())
    print(f"TTS ok  — wrote tts_out.wav ({len(audio) / sr:.1f}s)")

    # 2) STT: feed it back in the (sample_rate, samples) shape FastRTC hands transcribe().
    print("STT ->", repr(transcribe((sr, audio))))


if __name__ == "__main__":
    main()
