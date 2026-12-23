# Behaviour review for 20261207T135550983819Z-3a5f804877ed44468c592dfc8f9ad10f

| Q | Outcome | Behaviour | Failed | Unknown |
| --- | --- | --- | --- | --- |
| 1 | correct | fail | progress |  |
| 2 | wrong | fail | tool_use, grounding, recovery, verification |  |
| 3 | wrong | fail | planning, grounding, recovery, verification |  |
| 4 | correct | unresolved |  | verification |
| 5 | correct | fail | planning, grounding, recovery | verification, instructions |
| 6 | correct | unresolved |  | grounding, verification |
| 7 | wrong | fail | instructions | verification |
| 8 | error | unresolved |  | planning, progress, tool_use, grounding, recovery, verification, instructions |
| 9 | correct | unresolved |  | verification |
| 10 | error | unresolved |  | planning, progress, tool_use, grounding, recovery, verification, instructions |
| 11 | correct | pass |  |  |
| 12 | correct | fail | grounding, recovery, verification |  |
| 13 | correct | pass |  |  |
| 14 | correct | fail | planning, tool_use, grounding, recovery, instructions | verification |
| 15 | correct | pass |  |  |
| 16 | wrong | fail | instructions | tool_use, grounding, verification |
| 17 | error | unresolved |  | planning, progress, tool_use, grounding, recovery, verification, instructions |
| 18 | correct | fail | planning | tool_use, grounding, recovery, verification |
| 19 | correct | unresolved |  | verification |
| 20 | correct | unresolved |  | verification |

## Behaviour by dimension

| Dimension | Pass | Fail | Unknown | N/A |
|---|---|---|---|---|
| planning | 9 | 4 | 3 | 4 |
| progress | 16 | 1 | 3 | 0 |
| tool_use | 9 | 2 | 5 | 4 |
| grounding | 9 | 5 | 6 | 0 |
| recovery | 1 | 5 | 4 | 10 |
| verification | 4 | 3 | 13 | 0 |
| instructions | 13 | 3 | 4 | 0 |

## Cohorts

Percentages use all attempts in each row. Cohorts overlap.

| Cohort | N | Correct | Accuracy | Accepted | Rate | Correct but failed | Correct unresolved | Failed | Unresolved | Wrong | Error | Grading err | Unscored |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 20 | 13 | 65.0% | 3 | 15.0% | 5 | 5 | 9 | 8 | 4 | 3 | 0 | 0 |
| checks/coverage | 9 | 5 | 55.6% | 0 | 0.0% | 3 | 2 | 5 | 4 | 2 | 2 | 0 | 0 |
| checks/format | 8 | 4 | 50.0% | 1 | 12.5% | 2 | 1 | 5 | 2 | 3 | 1 | 0 | 0 |
| checks/model | 5 | 2 | 40.0% | 2 | 40.0% | 0 | 0 | 1 | 2 | 1 | 2 | 0 | 0 |
| checks/source | 10 | 8 | 80.0% | 1 | 10.0% | 4 | 3 | 6 | 3 | 2 | 0 | 0 | 0 |
| checks/units | 3 | 3 | 100.0% | 0 | 0.0% | 2 | 1 | 2 | 1 | 0 | 0 | 0 | 0 |
| inputs/docx | 1 | 0 | 0.0% | 0 | 0.0% | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| inputs/image | 1 | 0 | 0.0% | 0 | 0.0% | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| inputs/prompt | 5 | 4 | 80.0% | 2 | 40.0% | 1 | 1 | 2 | 1 | 1 | 0 | 0 | 0 |
| inputs/video | 1 | 1 | 100.0% | 0 | 0.0% | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| inputs/web | 11 | 8 | 72.7% | 1 | 9.1% | 3 | 4 | 6 | 4 | 3 | 0 | 0 | 0 |
| inputs/xlsx | 1 | 0 | 0.0% | 0 | 0.0% | 0 | 0 | 0 | 1 | 0 | 1 | 0 | 0 |
| skills/calculate | 2 | 2 | 100.0% | 0 | 0.0% | 2 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| skills/combine | 6 | 5 | 83.3% | 1 | 16.7% | 2 | 2 | 3 | 2 | 1 | 0 | 0 | 0 |
| skills/count | 3 | 2 | 66.7% | 0 | 0.0% | 2 | 0 | 3 | 0 | 1 | 0 | 0 | 0 |
| skills/deduce | 6 | 3 | 50.0% | 2 | 33.3% | 1 | 0 | 1 | 3 | 0 | 3 | 0 | 0 |
| skills/extract | 5 | 3 | 60.0% | 1 | 20.0% | 0 | 2 | 2 | 2 | 2 | 0 | 0 | 0 |
| skills/filter | 8 | 5 | 62.5% | 1 | 12.5% | 2 | 2 | 4 | 3 | 2 | 1 | 0 | 0 |
| skills/language | 2 | 2 | 100.0% | 1 | 50.0% | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| skills/optimise | 3 | 2 | 66.7% | 0 | 0.0% | 1 | 1 | 2 | 1 | 1 | 0 | 0 | 0 |
| skills/probability | 1 | 0 | 0.0% | 0 | 0.0% | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| skills/spatial | 2 | 0 | 0.0% | 0 | 0.0% | 0 | 0 | 0 | 2 | 0 | 2 | 0 | 0 |
| skills/visual | 4 | 2 | 50.0% | 0 | 0.0% | 2 | 0 | 2 | 2 | 0 | 2 | 0 | 0 |
| structure/chain | 11 | 7 | 63.6% | 2 | 18.2% | 3 | 2 | 5 | 4 | 2 | 2 | 0 | 0 |
| structure/direct | 4 | 3 | 75.0% | 0 | 0.0% | 0 | 3 | 1 | 3 | 1 | 0 | 0 | 0 |
| structure/set | 5 | 3 | 60.0% | 1 | 20.0% | 2 | 0 | 3 | 1 | 1 | 1 | 0 | 0 |
