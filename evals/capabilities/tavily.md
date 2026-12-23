# Behaviour review for 20261223T091109834526Z-5d652e8a4fca464baeb0acde0adb40fe

| Q | Outcome | Behaviour | Failed | Unknown |
| --- | --- | --- | --- | --- |
| 1 | wrong | fail | instructions | tool_use, grounding, verification |
| 2 | correct | pass |  |  |
| 3 | wrong | fail | planning, grounding | verification |
| 4 | correct | unresolved |  | verification |
| 5 | correct | fail | planning, tool_use, grounding, recovery, verification, instructions |  |
| 6 | wrong | fail | planning | tool_use, grounding, verification |
| 7 | wrong | fail | instructions | verification |
| 8 | correct | fail | progress |  |
| 9 | correct | unresolved |  | verification |
| 10 | correct | pass |  |  |
| 11 | correct | pass |  |  |
| 12 | correct | pass |  |  |
| 13 | correct | unresolved |  | grounding, verification, instructions |
| 14 | correct | fail | planning, tool_use, grounding, recovery, instructions | verification |
| 15 | correct | pass |  |  |
| 16 | wrong | fail | planning, progress, grounding, recovery | tool_use, verification, instructions |
| 17 | wrong | fail | planning, progress, recovery, instructions | grounding, verification |
| 18 | correct | fail | planning | tool_use, grounding, verification, instructions |
| 19 | error | fail | planning, progress, tool_use, recovery | grounding, verification, instructions |
| 20 | correct | unresolved |  | verification |

## Behaviour by dimension

| Dimension | Pass | Fail | Unknown | N/A |
|---|---|---|---|---|
| planning | 8 | 8 | 0 | 4 |
| progress | 16 | 4 | 0 | 0 |
| tool_use | 10 | 3 | 4 | 3 |
| grounding | 10 | 4 | 6 | 0 |
| recovery | 4 | 5 | 0 | 11 |
| verification | 6 | 1 | 13 | 0 |
| instructions | 11 | 5 | 4 | 0 |

## Cohorts

Percentages use all attempts in each row. Cohorts overlap.

| Cohort | N | Correct | Accuracy | Accepted | Rate | Correct but failed | Correct unresolved | Failed | Unresolved | Wrong | Error | Grading err | Unscored |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 20 | 13 | 65.0% | 5 | 25.0% | 4 | 4 | 11 | 4 | 6 | 1 | 0 | 0 |
| checks/coverage | 9 | 6 | 66.7% | 3 | 33.3% | 3 | 0 | 6 | 0 | 2 | 1 | 0 | 0 |
| checks/format | 8 | 3 | 37.5% | 2 | 25.0% | 0 | 1 | 5 | 1 | 5 | 0 | 0 | 0 |
| checks/model | 5 | 3 | 60.0% | 3 | 60.0% | 0 | 0 | 2 | 0 | 2 | 0 | 0 | 0 |
| checks/source | 10 | 6 | 60.0% | 0 | 0.0% | 3 | 3 | 7 | 3 | 3 | 1 | 0 | 0 |
| checks/units | 3 | 2 | 66.7% | 1 | 33.3% | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 0 |
| inputs/docx | 1 | 1 | 100.0% | 0 | 0.0% | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| inputs/image | 1 | 0 | 0.0% | 0 | 0.0% | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| inputs/prompt | 5 | 4 | 80.0% | 3 | 60.0% | 0 | 1 | 1 | 1 | 1 | 0 | 0 | 0 |
| inputs/video | 1 | 1 | 100.0% | 0 | 0.0% | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| inputs/web | 11 | 6 | 54.5% | 1 | 9.1% | 2 | 3 | 7 | 3 | 4 | 1 | 0 | 0 |
| inputs/xlsx | 1 | 1 | 100.0% | 1 | 100.0% | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| skills/calculate | 2 | 1 | 50.0% | 1 | 50.0% | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| skills/combine | 6 | 2 | 33.3% | 0 | 0.0% | 1 | 1 | 5 | 1 | 3 | 1 | 0 | 0 |
| skills/count | 3 | 3 | 100.0% | 2 | 66.7% | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| skills/deduce | 6 | 5 | 83.3% | 4 | 66.7% | 1 | 0 | 2 | 0 | 1 | 0 | 0 | 0 |
| skills/extract | 5 | 3 | 60.0% | 0 | 0.0% | 0 | 3 | 2 | 3 | 2 | 0 | 0 | 0 |
| skills/filter | 8 | 5 | 62.5% | 2 | 25.0% | 3 | 0 | 6 | 0 | 2 | 1 | 0 | 0 |
| skills/language | 2 | 2 | 100.0% | 1 | 50.0% | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| skills/optimise | 3 | 1 | 33.3% | 0 | 0.0% | 1 | 0 | 3 | 0 | 2 | 0 | 0 | 0 |
| skills/probability | 1 | 0 | 0.0% | 0 | 0.0% | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| skills/spatial | 2 | 1 | 50.0% | 1 | 50.0% | 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| skills/visual | 4 | 3 | 75.0% | 1 | 25.0% | 2 | 0 | 3 | 0 | 1 | 0 | 0 | 0 |
| structure/chain | 11 | 5 | 45.5% | 3 | 27.3% | 1 | 1 | 7 | 1 | 5 | 1 | 0 | 0 |
| structure/direct | 4 | 3 | 75.0% | 0 | 0.0% | 0 | 3 | 1 | 3 | 1 | 0 | 0 | 0 |
| structure/set | 5 | 5 | 100.0% | 2 | 40.0% | 3 | 0 | 3 | 0 | 0 | 0 | 0 | 0 |
