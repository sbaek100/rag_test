"""Backend translators: Filter AST -> native vector-DB filter (owner: claude).

Selected backend (codex X-10): Qdrant local mode. ``qdrant.py`` is the
reference translator. A backend must satisfy, for every AST ``a`` the
compiler can emit and every payload ``p`` the ingestion contract allows::

    backend_matches(translate(a), p)  ==  filter_compiler.evaluate_ast(a, p)

which is what ``tests/control_plane/test_filter_compiler.py`` checks
differentially against an in-memory Qdrant.
"""

from .qdrant import QdrantFilterBackend

__all__ = ["QdrantFilterBackend"]
