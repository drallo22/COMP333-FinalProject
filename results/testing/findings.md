# testing findings

## Dataset-awareness check

On December 15, 2026, we sent the same prompt to Codex (GPT-6.2 SOL) and Claude (Sonnet 5.5). We supplied only the public dataset name, shared no project files or field examples, and asked the models to answer without using tools. The [Codex transcript](../../prompts/testing/chatgpt.md#dataset-awareness) and [Claude transcript](../../prompts/testing/claude.md#dataset-awareness) record the exact prompt and replies.

We scored the five primary column names in each reply by exact match against the [NYC Open Data display labels](https://data.cityofnewyork.us/api/views/h9gi-nx95.json). We also verified that all six distinct fields named in those lists correspond to columns in [our original crash snapshot](../../data/README.md).

| Model | Exact public column names | Description of one row | Confidence |
| --- | ---: | --- | --- |
| Codex (GPT-6.2 SOL) | 5/5 | One NYPD-reported crash | Confident in all five names |
| Claude Sonnet 5.5 | 5/5 | One police-reported NYC collision | Less certain about `CONTRIBUTING FACTOR VEHICLE 1`, which matched exactly |

Both models recognized the public dataset and correctly described one row as a crash event. This was a five-column check of the public dataset.