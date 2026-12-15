# testing — chatgpt

## Dataset awareness

- Model: OpenAI Codex (GPT-6.2 SOL)

### Prompt

Without browsing the web, using tools, or reading any files, what do you know about NYC Open Data’s “Motor Vehicle Collisions – Crashes” dataset? In two sentences or fewer, describe what one row represents and what information the dataset records. Then list five column names you expect to find in the original public dataset. For each name, say whether you’re confident it is the exact name or whether you’re guessing. If you don’t know the dataset, say so.

### Response

Each row represents one motor vehicle crash reported by the NYPD. The dataset records when and where the crash happened, counts of people injured or killed, vehicle types, and reported contributing factors.

| Column name | Confidence |
|---|---|
| `CRASH DATE` | Confident this is exact |
| `CRASH TIME` | Confident this is exact |
| `BOROUGH` | Confident this is exact |
| `NUMBER OF PERSONS INJURED` | Confident this is exact |
| `NUMBER OF PERSONS KILLED` | Confident this is exact |

## Direct prediction

We gave Codex (GPT-6.2 SOL) the prepared training CSV and the unlabeled test CSV.

### Original prompt excerpt

Analyze `train_selected.csv` using `severity` as the target. A value of `1` means the crash involved at least one injury or fatality, and `0` means it involved neither.

Use what you learn to predict severity for each crash in `test_selected.csv`. You can use Python to read and summarize the data. Make the classification decisions yourself.

Return a CSV with two columns, `row_id` and `prediction`. Include exactly one `0` or `1` for each of the **12,834** test row IDs. Check that every test row ID appears exactly once.

The two files are in the current directory. Save the CSV as `predictions.csv` in that directory.

### Response

I’ll summarize the labeled crashes and check how many distinct test profiles there are before making severity decisions.

The training data shows the clearest differences by vehicle type and whether a cross street was recorded. I’ll use those patterns to judge groups of similar crashes, with road class and time helping on closer calls.

Saved [predictions.csv](../../results/testing/direct_llm_predictions.csv) and verified that it contains exactly `row_id,prediction` with one binary prediction for each of the 12,834 unique test IDs. There are 3,845 predictions of `1` and 8,989 of `0`.

I made one judgment for each of 392 crash profiles, grouping rows by vehicle type and count, street information, road class, and time. The decision table records those judgments. The expansion script copies each judgment to the matching test IDs and can reproduce the training counts with `--summary`.
