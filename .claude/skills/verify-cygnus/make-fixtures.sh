#!/bin/sh
# Build the saved-artifact fixtures the verification journeys drive.
#
# Usage: ./make-fixtures.sh <target-dir>
#
# Writes, inside <target-dir>:
#   cli-rollouts.jsonl  two rollouts, one well formed, one without tags
#   cli-scorer.json     scripted scoring segments for both rollouts
#   health_metrics.jsonl  two aggregate-only health rows (legacy T10 shape)
#
# The fixtures mirror examples/ and the historical aggregate-only checkpoints.
# They are verification scaffolding, not product data.

set -eu

TARGET="${1:?usage: make-fixtures.sh <target-dir>}"
mkdir -p "$TARGET"

cat > "$TARGET/cli-rollouts.jsonl" <<'JSONL'
{"rollout_id": "a1", "group_id": "g1", "question": "1+1?", "solve_segment": "<think>1+1=2</think>\n<answer>2</answer>", "gold_answer": "2"}
{"rollout_id": "a2", "group_id": "g1", "question": "1+1?", "solve_segment": "The answer is 2.", "gold_answer": "2"}
JSONL

cat > "$TARGET/cli-scorer.json" <<'JSON'
{
  "a1": {
    "score": "<analysis>1. The step is certain. 2. 1+1=2 is correct. 3. A recount agrees. 4. The answer is 2.</analysis>\n<confidence>0.7</confidence>",
    "reask": "70"
  },
  "a2": {
    "score": "<analysis>No numeric confidence is given.</analysis>",
    "reask": "90"
  }
}
JSON

cat > "$TARGET/health_metrics.jsonl" <<'JSONL'
{"step": 0, "data": {"health/n": 4, "health/auroc": 0.5497600}}
{"step": 10, "data": {"health/n": 4, "health/auroc": 0.5893516}}
JSONL

printf 'fixtures written to %s\n' "$TARGET"
