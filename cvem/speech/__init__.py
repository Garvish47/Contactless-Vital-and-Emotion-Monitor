"""Speech emotion modality — microphone -> VAD -> wav2vec2 SER -> SharedState.

Layered so each piece is replaceable and the pure parts are testable without a
microphone or a model:

    capture.py   MicCapture          sounddevice -> queue of 512-sample chunks
    vad.py       SpeechDetector      Silero VAD, one verdict per chunk
    window.py    AudioWindowBuffer   ring of chunks + verdicts -> AudioWindow   (pure)
    ser.py       SpeechEmotionRecognizer   audio -> label/confidence/probs
    pipeline.py  SpeechPipeline      threads, EMA smoothing, publication

Only `pipeline` is wired into the app; everything else is an implementation
detail behind it. Nothing outside this package imports speechbrain, torch, or
sounddevice (Speech_Module_Handoff.md — "the rest of the application should
never directly depend on SpeechBrain").
"""
