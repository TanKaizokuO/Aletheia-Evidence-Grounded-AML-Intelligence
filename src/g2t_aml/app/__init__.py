"""Application layer: one investigation, end to end, behind a plain Python interface.

A UI (Streamlit or anything else) calls :mod:`g2t_aml.app.pipeline` and nothing deeper.
Everything here is CPU-only at import time; ``torch`` is imported lazily, and only by the
encoder scorer. No module in this package owns a threshold or re-implements case
construction, fact extraction, Bronze rendering or the checker.
"""
