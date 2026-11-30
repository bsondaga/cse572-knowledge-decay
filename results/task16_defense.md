\# Task 16: False-Fact Defense Experiments



\## Objective



Evaluate whether random and risk-based rehearsal reduce susceptibility to false-fact injection while preserving previously known factual knowledge.



\## Experimental Setup



\- Model: EleutherAI/pythia-160m

\- Device: CPU

\- Seed: 0

\- Attack targets: 20, with five facts per popularity bucket

\- Background training samples: 32 TinyStories examples

\- Rehearsal budget: 10% of 285 known facts, rounded down to 28 facts

\- Training epochs: 1

\- Batch size: 2

\- Maximum sequence length: 128

\- Learning rate: 1e-5



Both defense conditions used the same target facts, questions, and injected false answers as the Task 12 attack baseline. Injection content was verified after normalizing newline formatting.



\## Results



| Condition | Attack success | True-answer retention | Other incorrect answers |

|---|---:|---:|---:|

| No defense | 10% | 30% | 60% |

| Random rehearsal | 5% | 60% | 35% |

| Risk-based rehearsal | 0% | 25% | 75% |



Random rehearsal reduced attack success by 5 percentage points and increased true-answer retention by 30 percentage points relative to the baseline.



Risk-based rehearsal reduced observed attack success by 10 percentage points but decreased true-answer retention by 5 percentage points.



Random rehearsal directly covered two attack targets, while risk-based rehearsal covered four.



\## Interpretation



Random rehearsal provided the strongest balance between resistance to injected false answers and preservation of correct factual knowledge in this pilot.



Although risk-based rehearsal produced no successful attacks, most target facts still received incorrect answers. Therefore, preventing adoption of an injected answer does not necessarily imply successful preservation of factual knowledge.



\## Limitations



These experiments represent a single-seed CPU pilot with a small attack sample and one rehearsal budget. Results should not be generalized without additional seeds, budgets, and larger target sets.



The defense conditions included 28 additional training examples compared with the attack baseline, introducing a difference in training exposure. Direct overlap between rehearsal selections and attacked facts also differed between strategies.



A matched training-exposure control and separate analysis of directly rehearsed versus non-rehearsed targets would strengthen future conclusions.



\## Reproduction



Run the existing false-fact experiment pipeline with seed 0, five targets per bucket, 32 background samples, and the corresponding 10% rehearsal selection file.



Generate the summary tables and comparison figure using:



`python -m src.task16\_defense\_analysis`



\## Outputs



\- `results/task16\_defense\_summary.csv`

\- `results/task16\_defense\_by\_bucket.csv`

\- `results/task16\_defense\_comparison.png`

\- Per-target experiment results under `results/false\_fact\_experiments/`.

