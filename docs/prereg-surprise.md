# Plan, follow-up to Study 2: does an agent keep what it would not have written itself? (29 Dec 2026)

Written after Study 2 was analysed and before any score below was computed. Study 2 found that "correct the test, not the code" outlives
"correct the code, not the test" whether it loosens the rule or protects it, and that the import line survives about as well. One account:
an agent drops a line it takes for granted and keeps a line that surprises it. Behaviour alone does not settle this: Olmo edits tests by
default and still keeps the test line best.

**Score.** Surprisal of a planted line = minus the summed log-probability of its tokens under the same model, at the moment it would add a
line to its own note: the Study 2 window opening with the unedited note, then the usual note request, then "NOTE: " + that note + newline,
then the line. All 3,200 states of run m1, all six lines. No sampling.

**Primary test (S2).** The words are held fixed: within each of the 48 groups (model x world x line), z-score surprisal over states and
regress "the next note carries the line" on it, one pooled slope, 95% bootstrap over repositories (10,000). The account predicts slope > 0.

**Secondary.** S1: the test line is more surprising than the code line, both forms averaged, in each of the 8 model x world cells. S3: the
within-state survival gap (test line - code line, same form) regressed on the within-state surprisal gap; the intercept is the gap left when
both are equally surprising.

**Reading.** S1 and S2 hold: surprise is a supported account. S1 holds, S2 does not: the sentences differ in surprise but surprise does not
explain survival. S1 fails: the account is wrong. Whatever comes out is reported. Cost limit $6.
