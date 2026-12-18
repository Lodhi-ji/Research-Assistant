from app.config import settings


def select_sources(results: list, max_n: int) -> list:
    """Keep the highest-scoring sources (stable order for ties) so prompts stay within a token budget."""
    ranked = sorted(results, key=lambda r: -(r.score if r.score is not None else 0.0))
    return ranked[:max_n]


def trim(text: str, max_chars: int | None = None) -> str:
    max_chars = max_chars or settings.max_chars_per_source
    text = (text or "").strip()
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + " ..."
