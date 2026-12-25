# Scoring audit

The benchmark scores answers by text matching. This audit checks how often that goes wrong.
It was done on 2026-12-25 by an AI assistant (Claude), not by a human reader.

**What was read:** 20 answers drawn at random (seed 0) from the 88 the three systems gave
on the test split, plus every answer scored "wrong". Each was compared with the reference
answer. The audit did not check answers against the source articles.

## Random sample

18 of the 20 scores hold. The other two are mistakes by the scorer, not by the systems:

| Question | System | Scored | Should be | Why |
|---|---|---|---|---|
| 74 | `crag_trust` | wrong | correct | Answered "Everton"; the reference is "Everton Football Club" |
| 638 | `plain` | wrong | abstained | The text says the documents are not enough, but the model did not flag it |

One answer scored correct contradicts itself in wording: its short answer is "No" and its text
opens with "Yes, there was a change". The meaning matches the reference.

## Every answer scored wrong

Ten answers across four questions were scored wrong.

| Question | Systems | Verdict |
|---|---|---|
| 74 | all three | Scorer mistake, as above |
| 638 | `plain` | Scorer mistake, as above |
| 214 | all three | Wrong against the reference, "Both". The reference is doubtful: `plain` notes that one of the two matches was rugby |
| 1592 | all three | The dataset says this cannot be answered. All three gave the initial of Microsoft's CEO, Satya Nadella, which is true |

## Effect on the results

With the two scorer mistakes corrected, on the 60 answerable questions:

| System | Correct | Says it doesn't know | Wrong |
|---|---|---|---|
| `plain` | 25 | 34 | 1 |
| `crag` | 29 | 30 | 1 |
| `crag_trust` | 27 | 32 | 1 |

The gaps in correct answers between systems do not change. The published numbers and chart use
the original scores, because changing the scorer after seeing the test results would make them
less trustworthy.
