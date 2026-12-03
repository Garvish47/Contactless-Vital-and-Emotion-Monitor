"""EEG arousal modality (docs/eeg_module.md).

Added 2026-12-01, when the radar part could not be sourced. EEG is a contact
sensor: it feeds the fusion engine's AROUSAL axis only (fusion_contract.md
§1.1 keeps arousal physiology-only, and EEG is physiology). Frontal alpha
asymmetry is computed and logged but is never fused into valence, which stays
"what the face and voice express".

Layer map (mirrors cvem/radar):
    source.py     EegSource interface + open_source() factory
    synthetic.py  simulated headset (MindWave layout by default) with artifact scenarios
    thinkgear.py  NeuroSky ThinkGear packet parser + serial source (MindWave Mobile 2)
    replay.py     SAM 40 stress dataset loader + replay source (Fp1 only)
    evaluation.py scores our arousal index on SAM 40: task vs relax
    dsp.py        filtering, band powers, artifact metrics (pure functions)
    validity.py   per-epoch artifact classification + the reason shown on the EEG tile
    estimator.py  EegEstimator: buffering, epochs, smoothing, session baseline. No clock
    worker.py     EegWorker: the EEG thread, started by the Connect toggle

Only the source implementations know about a specific headset; everything
downstream sees EegSample.
"""
