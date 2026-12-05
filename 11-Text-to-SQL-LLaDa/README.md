# Text-to-SQL with LLaDA-8B-Instruct

This project fine-tunes a **masked diffusion language model** to generate SQL from a database schema and a natural-language question. It uses **4-bit NF4 quantization** and **LoRA** for supervised fine-tuning, then generates queries with a custom blockwise denoising sampler inspired by [LLaDA’s official `generate.py`](https://github.com/ML-GSAI/LLaDA/blob/main/generate.py).

The [notebook](Text-to-SQL-LLaDa.ipynb) contains the implementation and saved outputs. The recorded one-epoch run achieved **12.98% normalized exact match (26/201)**. An alternate normalization that also strips `AS <identifier>` reached **18.41% (37/201)** on the same predictions. Neither score measures whether the queries execute correctly.

## Run the notebook

Use Python **3.12** (the notebook uses nested f-string quoting) and a CUDA GPU compatible with `bitsandbytes` 4-bit loading and BF16 compute. Open [`Text-to-SQL-LLaDa.ipynb`](Text-to-SQL-LLaDa.ipynb) in Jupyter or Colab, then run the cells in order. The first cell installs the dependencies; the notebook pins `transformers==4.38.2`, `peft==0.12.0`, and `accelerate==1.0.1`, and also uses PyTorch, `datasets`, and `bitsandbytes`. The model and dataset are downloaded from Hugging Face. Model loading uses `trust_remote_code=True`, so review the model repository code before running it.

The scores below come from the saved notebook outputs. The notebook does not set a random seed, so reruns may differ. The recorded run used **one epoch**.

## Data and chat formatting

The notebook takes three non-overlapping slices from the upstream `train` split of [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql):

| Local split | Source rows (zero-indexed) | Examples |
| --- | --- | ---: |
| Train | `0:1000` | 1,000 |
| Validation | `1000:1300` | 300 |
| Test | `1300:1600` | 300 |

In the training split, schemas average **271.67 characters** (max **894**) and questions average **83.15 characters** (max **190**). The test loop processes the first **201** rows of the local test split because the stop condition is `i == 200` after appending the prediction.

The tokenizer’s `apply_chat_template` formats the following messages:

| Role | Content |
| --- | --- |
| System | `You are an expert SQL assistant. Output ONLY the SQL query.` |
| User | `Schema:` followed by the schema, then `Question:` followed by the natural-language question |
| Assistant | Gold SQL during training; an empty response after the assistant header at inference |

For example, the intended message **content** looks like this (illustrative; the saved notebook does not print a rendered prompt with the tokenizer’s role markers):

```text
System: You are an expert SQL assistant. Output ONLY the SQL query.
User:
Schema:
CREATE TABLE students (id INT, name TEXT, age INT);

Question: List the names of students older than 20.
Assistant: SELECT name FROM students WHERE age > 20;
```

During training, the notebook renders the full exchange and separately renders the system/user prefix with `add_generation_prompt=True`. The token count of that prefix defines `prompt_len`, so the schema, question, and assistant header are intended to remain visible while the response is corrupted. The code does not explicitly assert that the separately tokenized prefix matches the start of the full token sequence. The SQL-only instruction matters because even a useful explanation or Markdown wrapper can prevent an exact string match.

To fit the **1,024-token** training budget, preprocessing estimates the space used by the chat template, question, and gold SQL, then trims the schema from the end when needed. This prioritizes keeping the answer, although the final tokenizer truncation is still enabled and there is no explicit check that all answer tokens survived. At test time the notebook instead caps schemas at **2,000 characters** and does not reuse the training token-budget logic.

## Model and training

The base model is [`GSAI-ML/LLaDA-8B-Instruct`](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct). NF4 stores the quantized base weights in roughly four bits per weight before accounting for quantization metadata and other tensors. Double quantization reduces the metadata cost, and the configured compute dtype is BF16. LoRA freezes the base weights and learns small low-rank updates to the attention and MLP projections. The saved run reports **20,971,520 trainable parameters (0.2610%)**.

The saved run logs `[MASK]` as **`126349`** and padding as **`126081`**. Generation reads EOS from `tokenizer.eos_token_id`; its numeric value is not printed in the saved outputs. Although the logged mask and pad IDs are distinct, the loader’s fallback would reuse `[MASK]` as padding if the tokenizer had no pad token. The model is loaded with `use_cache=False`. An autoregressive KV cache reuses attention keys and values for a fixed prefix; this sampler reprocesses the sequence as the current block changes and does not use a cache.

### Response-only masking and loss

`forward_masking` samples one probability `p` uniformly from `[0, 1)` per example. It independently masks positions at or after `prompt_len` where the attention mask is `1`. This keeps the conditioning prompt visible and excludes padding from loss eligibility. A real end-of-response token is eligible if it falls inside the unpadded response. Sampling different masking rates teaches the model both to fill a nearly blank response and to complete a response with much of its context already present; a fixed 15% rate would rarely prepare it for generation from a fully masked block.

`compute_loss` uses cross-entropy at the **same token position** as each masked target, not next-token-shifted labels. It multiplies each masked position’s loss by `1 / (p + 1e-4)`, then divides the sum by the number of masked positions (plus `1e-6`). Inverse-probability weighting gives more weight to the few targets sampled at low masking rates. Averaging by mask count keeps the loss from growing simply because more positions were masked, though small `p` can still make individual batches noisy. If no response token is masked, the function returns a differentiable zero; the loop still advances the optimizer and scheduler without a gradient from that batch.

| Setting | Value | Role |
| --- | --- | --- |
| Batch size / epochs | `1` / `1` | One example per update and one pass through the training slice |
| Optimizer / learning rate | AdamW / `2e-4` | Updates the trainable LoRA weights |
| Schedule | 5% warmup, then linear decay | Ramps up the learning rate before reducing it |
| Gradient clipping | Max norm `1.0` | Limits large gradient updates |
| LoRA | Rank `16`, alpha `32`, dropout `0.05` | Controls adapter capacity, scaling, and regularization |

The notebook’s collator stacks examples without dynamic padding, which works at batch size `1`. To use larger batches with variable-length sequences, add padding and pass the relevant attention mask to the model.

## Block diffusion generation

An autoregressive model emits one token at a time from left to right. An early wrong table name becomes part of its prefix, and standard decoding cannot go back to fix it. A masked model instead predicts multiple positions in a partly filled sequence. For Text-to-SQL, the hypothesis is that visible context on either side of a blank can help resolve tokens such as column names and aliases. That does not guarantee a syntactically valid or semantically correct query.

The custom sampler appends one fully masked **32-token** block at a time, for up to **128 generated tokens**. In each of **10 passes per block**, it predicts candidates at all positions in the current block. Confidence is the softmax probability of the greedy candidate. Pass `s` keeps the top `floor(s × 32 / 10)` positions, with `s` starting at 1, and sets the rest back to `[MASK]`. Proposing tokens across the block lets the sampler fill high-confidence positions first without requiring left-to-right order. This takes up to **40 forward passes**, but wall-clock speed was not benchmarked.

Unlike a sampler that locks each selected position immediately, this implementation rebuilds the entire active block each pass. A tentative token can be changed or remasked until the block is finalized; completed blocks are frozen. If the finalized block contains EOS, generation stops there. The decoder strips special tokens and returns only the generated suffix, not the prompt.

## Evaluation and error analysis

The primary metric is normalized exact match (EM). Predictions are post-processed by deleting the literal lowercase substring `sql`, trimming whitespace, and keeping only the text before the first semicolon. This is a heuristic rather than a SQL parser: it can remove parts of an identifier, and it does not search for the first SQL keyword or reliably strip code fences. Normalization then lowercases both strings, removes semicolons, single and double quotes, and backticks, and collapses whitespace. The alternate score additionally removes text matching `AS <identifier>` using a regular expression. That can hide meaningful differences, so it is reported separately.

| Metric | Saved result |
| --- | ---: |
| Mean training loss | `1.0572` |
| Mean validation loss | `1.2817` |
| Normalized EM | **12.98%** (`26/201`) |
| Normalized EM with alias stripping | **18.41%** (`37/201`) |

Exact match is a string comparison, not an execution check. For instance, example **26** computes the same count as the reference but adds an output alias, so it fails the primary EM even though it returns the same count value. Conversely, normalization can erase distinctions in quoted strings. Other observed failures include misspelled table names (**64**), missing joins or subqueries (**2**, **86**, **164**), malformed syntax (**2**, **164**, **191**), and incorrect date filters (**168**, **93**). Raw EM and execution accuracy were not reported.

<details>
<summary>Ten saved predictions with reference SQL</summary>

The generated SQL shown here is the notebook’s post-processed output.

```sql
-- Example 25 | Generated
UPDATE MentalHealthParityScores SET Score = 92 WHERE Gender = 'Non-binary'
-- Gold
UPDATE MentalHealthParityScores SET Score = 92 WHERE Gender = 'Non-binary';

-- Example 126 | Generated
SELECT name, framework FROM blockchain_tech WHERE region = 'Europe'
-- Gold
SELECT name, framework FROM blockchain_tech WHERE region = 'Europe';

-- Example 26 | Generated
SELECT COUNT(*) as total_permitsits FROM building_permits WHERE building_type = 'Residential' AND city = 'Seattle'
-- Gold
SELECT COUNT(*) FROM building_permits WHERE building_type = 'Residential' AND city = 'Seattle';

-- Example 64 | Generated
SELECT SUM(energy_efficiency_savings) as total FROM energy_sfficiency_stats WHERE year = 2020
-- Gold
SELECT SUM(energy_efficiency_savings) FROM energy_efficiency_stats WHERE year = 2020;

-- Example 2 | Generated
SELECT SUM(Quantity) * (Unit/100) as TotalMass FROM FROM Countries WHERE Country = 'EU'
-- Gold
SELECT SUM(SM.Quantity * SM.Unit::numeric) FROM Satellites S INNER JOIN SatelliteMaterials SM ON S.SatelliteID = SM.SatelliteID INNER JOIN Countries C ON S.Country = C.CountryCode WHERE C.Continent = 'Europe';

-- Example 86 | Generated
SELECT StudentName, COUNT(StudentID) as Count FROM Publications GROUP BY StudentName ORDER BY Count DESC LIMIT 3
-- Gold
SELECT StudentName, COUNT(*) as NumPublications FROM Publications p JOIN GraduateStudents gs ON p.StudentID = gs.StudentID GROUP BY StudentName ORDER BY NumPublications DESC LIMIT 3;

-- Example 164 | Generated
SELECT AVG(Streams) FROM DailyStreams WHERE PlatformID = 2 AND Date BETWEEN 2, 1
-- Gold
SELECT AVG(StreamsPerDay) as AvgStreamsPerDay FROM (SELECT EXTRACT(DAY FROM Date) as Day, EXTRACT(MONTH FROM Date) as Month, EXTRACT(YEAR FROM Date) as Year, SUM(Streams) as StreamsPerDay FROM DailyStreams JOIN Tracks ON DailyStreams.TrackID = Tracks.TrackID JOIN StreamingPlatforms ON DailyStreams.PlatformID = StreamingPlatforms.PlatformID WHERE Genre = 'Latin' AND PlatformName = 'Pandora' GROUP BY Day, Month, Year) as Subquery WHERE Year = EXTRACT(YEAR FROM CURRENT_DATE) - 1;

-- Example 168 | Generated
SELECT SUM(amount) FROM MilitaryEquipmentSales WHERE country = 'Canada' AND sale_date > 2021
-- Gold
SELECT SUM(amount) FROM MilitaryEquipmentSales WHERE country = 'Canada' AND sale_date BETWEEN '2021-04-01' AND '2021-06-30';

-- Example 191 | Generated
SELECT MAX(runs) FROM ipl_runs WHERE ( = IS IS NULL AND) = 2016
-- Gold
SELECT MAX(runs) FROM ipl_runs;

-- Example 93 | Generated
SELECT title FROM Art WHERE country='France' AND creation_date between 1850 AND 1900
-- Gold
SELECT title FROM Art WHERE country = 'France' AND creation_date BETWEEN '1850-01-01' AND '1900-12-31';
```

</details>

## Five ideas for follow-up experiments

1. **Schema-aware pruning.** Rank tables and columns against the question, then preserve foreign-key paths between likely relevant tables. Compare against prefix truncation on long schemas to see whether this reduces wrong identifiers and missing joins.
2. **Clause-level masking.** Mix tokenwise masking with masking of whole `JOIN`, `WHERE`, or `GROUP BY` clauses. This would test whether the model learns to reconstruct related SQL tokens jointly instead of relying on fragments of the gold clause.
3. **Adaptive refinement.** Give uncertain blocks extra passes while finalizing stable blocks early. Compare against the fixed ten-pass schedule at the same average forward-pass budget to see whether difficult queries benefit.
4. **Parser-guided repair.** Parse each decoded candidate and check referenced identifiers against the schema. If the query does not parse, remask the affected span and denoise it again; measure whether this reduces malformed syntax and hallucinated names.
5. **Execution-based evaluation.** Where test databases are available, compare query results on multiple fixture datasets in addition to reporting EM. Use isolated disposable databases for write queries. This would help distinguish harmless wording differences from actual changes in behavior.

## References

- [Large Language Diffusion Models (LLaDA paper)](https://arxiv.org/abs/2502.09992)
- [Official LLaDA repository](https://github.com/ML-GSAI/LLaDA)
- [Gretel Synthetic Text-to-SQL dataset](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql)

---

**Part of my Neural Networks & Deep Learning coursework.**
