"""Colophon — a content-channel watermark for per-user traitor tracing in LLM
chatbot text, designed to survive paraphrase.

The signature lives in *which* near-equivalent content atoms an answer uses and
*in what order* (a keyed green/red assignment), not in surface word choice, so
it survives rewording. The scheme admits an exact, distribution-free null and
handles collusion with Tardos fingerprinting codes.

Public API
----------
    from colophon import Colophon
    wm = Colophon(secret_key=b"owner-secret", n_users=100)
    ids = wm.add_atoms(tips, namespace="sleep")
    text = wm.generate(user_id=7, candidate_atom_ids=ids, k=6, render_fn=my_llm)
    result = wm.accuse(leaked_texts)     # -> top_user, z_fused, p_value, accused

Lower-level building blocks live in submodules and are imported explicitly:
    colophon.ordering    ordering channel + exact-null tests
    colophon.selection   selection channel + surplus curve
    colophon.tardos      collusion-resistant Tardos codes
    colophon.bridge      real-text pipeline (LLM client, embedder, atom library)

(The submodules pull in matplotlib/sentence-transformers; install the
``experiments`` extra to use them — ``pip install -e ".[experiments]"``.)
"""

from .watermark import Colophon, Detection, AccuseResult

__version__ = "1.0.0"
__all__ = ["Colophon", "Detection", "AccuseResult", "__version__"]
