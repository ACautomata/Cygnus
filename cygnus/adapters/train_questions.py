import json
from pathlib import Path


class TrainQuestionReader:
    """Read exact training question strings from a local JSONL artifact."""

    def read(self, path: str | Path | None) -> tuple[str, ...]:
        if path is None:
            return ()
        path = Path(path)
        questions = []
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not isinstance(
                        row.get("question"), str
                    ):
                        raise TypeError("each row needs a string question")
                except (json.JSONDecodeError, TypeError) as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
                questions.append(row["question"])
        return tuple(questions)
