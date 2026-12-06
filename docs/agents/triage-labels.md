# Triage Labels

The skills speak in terms of five canonical triage roles. This file maps those roles to the actual label strings used in this repo's issue tracker.

| Label in mattpocock/skills | Label in our tracker | Meaning                                  |
| -------------------------- | -------------------- | ---------------------------------------- |
| `needs-triage`             | `needs-triage`       | Maintainer needs to evaluate this issue  |
| `needs-info`               | `needs-info`         | Waiting on reporter for more information |
| `ready-for-agent`          | `ready-for-agent`    | Fully specified, ready for an AFK agent  |
| `ready-for-human`          | `ready-for-human`    | Requires human implementation            |
| `wontfix`                  | `wontfix`            | Will not be actioned                     |

When a skill mentions a role (e.g. "apply the AFK-ready triage label"), use the corresponding label string from this table.

## Wayfinder ticket-type labels

`/wayfinder` labels the map and its child tickets with these strings. They are ticket types, not triage roles: an issue carries at most one of them, and a normal (non-wayfinder) issue carries none.

| Label | Meaning | GitHub colour |
| ----- | ------- | ------------- |
| `wayfinder:map` | The single map issue (Destination / Notes / Decisions so far / Fog) | `#8b5cf6` |
| `wayfinder:research` | Ticket resolved by reading sources to surface a fact a decision waits on | `#0ea5e9` |
| `wayfinder:prototype` | Ticket resolved by making a rough artifact to react to | `#f59e0b` |
| `wayfinder:grilling` | Ticket resolved by a live question-and-answer round | `#9D7CD8` |
| `wayfinder:task` | Ticket resolved by doing a piece of manual work that unblocks a decision | `#10b981` |

Every triaged issue carries exactly one category label (`bug` or `enhancement`) and one state label from the table above.
