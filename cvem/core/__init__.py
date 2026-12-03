"""Cross-cutting infrastructure shared by every CVEM modality.

Only genuinely modality-agnostic concerns live here: configuration loading and
session logging. Modality-specific code (camera, speech, radar) stays in the
`cvem` package alongside its siblings.

`contracts.py` and `state.py` deliberately remain outside `core/` until at least
two modalities are implemented — designing common contracts against a single
modality is how you get abstractions that fit nothing.
"""
