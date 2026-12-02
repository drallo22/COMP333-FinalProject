# Data Integration — Findings

## LLM Comparison

| Aspect | A · Claude | B · Codex | Refined C · Combined |
|---|---|---|---|
| Borough matching | Shared polygon join | Shared polygon join | Shared polygon join |
| Roadway matching | Nearest road within 50 m | Nearest road within 50 m, with a street-name check | Search within 50 m using street names and distance |
| Roadway ties | Choose the lowest `OBJECTID` | Leave conflicting ties unresolved | Treat same-name segments with matching roadway attributes as equivalent |
| Latest preceding weather report | Within 120 minutes | Within 90 minutes | Within 90 minutes |
| Weather without usable coordinates | Use Central Park | Leave unmatched | Leave unmatched |
| Repeated fall hour | Use the first occurrence | Leave unresolved | Leave unresolved |

## What we changed

The road examples helped us see where the nearest segment can be misleading. At Eastern Parkway and Buffalo Avenue, both original approaches selected Buffalo Avenue at 0.68 m. The crash record lists Eastern Parkway as the on-street name, and a segment with that name was 6.66 m away. We decided to look at every segment within 50 m so we could consider both pieces of evidence.

Our first combined run matched 68,350 roads (79.89%). That rule was too strict for cases like `VAN WYCK EXPY` and `Van Wyck Expressway`. We allowed strong fuzzy matches and stopped rejecting cases where nearby segments shared a name and agreed on the roadway attributes we compared. That added 3,048 fuzzy matches and 351 matches between equivalent segments. All 68,350 original C matches kept the same roadway ID.

We kept B’s weather rules. The Central Park fallback gave A more coverage, but when a crash had no usable coordinates, we could not judge how representative a Central Park report was. The borough join was the same in all three runs. We kept both the reported and spatial borough values so we could compare them.

## Validation and Results

| Metric | A · Claude | B · Codex | Refined C · Combined |
|---|---:|---:|---:|
| Collisions preserved | 85,559 | 85,559 | 85,559 |
| Borough coverage | 96.17% | 96.17% | 96.17% |
| Roadway coverage | 96.02% | 95.98% | 83.86% |
| Exact street-name agreement among comparable matches | 18.65% | 18.67% | 39.90% |
| Weather coverage | 99.91% | 96.73% | 96.73% |
| Maximum weather observation age | 120 min | 90 min | 90 min |

We checked that each run kept one row per `crash_id` and preserved all 29 original crash fields. We also inspected examples by hand. At Adelphi Street, two close segments had the same name but different roadway attributes. We left that match blank because the crash record gave us no clear way to choose between them.

Compared with B, refined C had 21.23 percentage points more exact street-name agreement and 12.12 percentage points less roadway coverage. We expected agreement to rise because C uses the name to choose the road. We did not have an independently verified road ID for each crash, so we cannot say how much, if at all, accuracy improved. [Comparison notebook](comparison.ipynb)

## Conclusion

We chose refined C. Comparing the two LLM approaches showed us where a fixed tie rule could pick a cross street and where a cautious rule could leave a plausible match blank. We kept the cases we could justify from the street name, distance, and available roadway attributes. The remaining missing values will carry forward to the next stage.
