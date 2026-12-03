"""Radar vitals modality (docs/radar_module.md).

Layer map:
    source.py     RadarSource interface + open_source() factory
    synthetic.py  simulated chest-phase radar, used until hardware arrives and in tests
    dsp.py        our phase-based HR/BR estimator (pure functions)
    validity.py   rule gate: valid + the reason shown on the Radar tile
    estimator.py  RadarEstimator: buffering + both estimators + gate, no clock
    worker.py     RadarWorker: the radar thread, started by the Connect toggle
    replay.py     safe loader + replay source for the public Zenodo dataset
    evaluation.py scores our DSP against the dataset's ECG / accelerometer references

The vitals selector (radar first, camera fallback) is cvem/vitals.py. Later
phases add recorder.py and the serial driver for the chosen part.
Only the source implementations know about a specific device; everything
downstream sees RadarSample.
"""
