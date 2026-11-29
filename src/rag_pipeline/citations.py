"""Citation tag helpers shared by retrieve CLI and answer generation."""


def format_citation(file_name: str, page: int, kind: str) -> str:
    """StudyBuddy citation tag, e.g. [notes.pdf - p.7 - TABLE]."""
    label = {"text": "TEXT", "table": "TABLE", "image": "IMAGE"}.get(kind, kind.upper())
    return f"[{file_name} - p.{page} - {label}]"
