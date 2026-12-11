# Log Analyzer

**Find concerning or important messages in the logs**

Real log files can have millions of lines, but most of them are the same few messages repeated with different numbers, IPs and timestamps. This log analyzer collapses your log into its distinct message patterns ("templates"), scores each pattern for how suspicious it looks, and gives you a ranked Markdown report. You read the top 20 patterns instead of 2 million lines.

It also lets you **search by meaning**. Searching for "disk failure" will find `EXT3-fs error on sda1` even though the two share no words.

---

## Table of contents

1. [How it works (the short version)](#how-it-works-the-short-version)
2. [Install](#install)
3. [Quick start](#quick-start)
4. [Command-line options](#command-line-options)
5. [Reading the report](#reading-the-report)
6. [How the suspicion score works](#how-the-suspicion-score-works)
7. [Searching your log](#searching-your-log)
8. [Evaluating the model](#evaluating-the-model)
9. [Project files](#project-files)
10. [Details worth knowing](#details-worth-knowing)
11. [Limitations](#limitations)
12. [Troubleshooting](#troubleshooting)

---

## How it works (the short version)

```
your.log
   |
   v
parse.py       strip timestamps/hostnames, read the stated level (INFO, ERROR...)
   |
   v
data.py        mask changing values:  "from 10.0.0.5 port 22"  ->  "from <IP> port <NUM>"
   |
   v
templates.py   Drain3 groups similar lines into templates
   |
   +--> model.py    classifier trained on Loghub says: P(abnormal)
   +--> match.py    how close is the nearest known Loghub template?
   +--> counts      how often does this template appear?
   |
   v
report.py      combine everything into one suspicion score, write the report
   |
   v
search.py      (optional) answer text queries, using Loghub to expand them
```

**Loghub** is a public collection of real logs from 13 systems (Android, Apache, BGL, HDFS, HPC, Hadoop, HealthApp, Mac, OpenSSH, OpenStack, Proxifier, Thunderbird, Zookeeper). The tool uses it for learning what normal and abnormal messages look like from those logs, then applies that to yours. User can provide their own dataset, to tailor the model for their pecific issues.

---

## Install

```bash
# 1. Python packages
pip install pandas numpy scikit-learn drain3 joblib

# 2. Optional: only needed for the "embed" options (meaning-based matching)
pip install sentence-transformers

# 3. Get the Loghub data (once, in the project folder)
git clone --depth 1 https://github.com/logpai/loghub.git
```

The tool reads the `*_2k.log_structured.csv` file (2,000 labelled lines) of each of the 13 systems from `loghub/<System>/`.

---

## Quick start

Analyse a log and print the report to the screen:

```bash
python main.py <your.log>
```

Write the report to a file:

```bash
python main.py <your.log> --loghub loghub --out report.md
```

Analyse and also search:

```bash
python main.py <your.log> --query "disk failure" --query "login refused"
```

Only run the evaluation (no log file needed):

```bash
python main.py --eval
```

**The first run is slower** because it trains the classifier. The trained model is saved to a `.model_*.joblib` file and reused next time. Use `--retrain` to force a fresh one.

---

## Command-line options

| Option | Default | What it does |
|---|---|---|
| `logfile` | – | The log file to analyse. Optional if you use `--eval`. |
| `--loghub PATH` | `loghub` | Where you cloned the Loghub repo. |
| `--out FILE` | print | Write the Markdown report to this file. |
| `--top N` | `20` | How many templates to show in the "look at these first" table. |
| `--features` | `char` | How text is turned into numbers for the classifier: `word`, `char`, `word+char`, or `embed`. |
| `--unit` | `template` | Train the classifier on every `line` or on one row per `template`. |
| `--debug-policy` | `normal` | DEBUG/VERBOSE lines: `normal` (count as not abnormal) or `drop` (ignore them). |
| `--sim-th X` | `0.4` | Drain similarity threshold. Higher = more, narrower templates. Lower = fewer, broader templates. |
| `--depth N` | `4` | Drain tree depth (must be 3 or more). |
| `--match-threshold X` | `0.5` | Below this similarity, a template counts as having "no close Loghub match". |
| `--match-backend` | `tfidf` | How to compare your templates to Loghub: `tfidf` (word overlap) or `embed` (meaning). |
| `--weights` | built-in | Change the score weights, e.g. `model=0.5,stated=0.2,novelty=0.2,rarity=0.1`. |
| `--query TEXT` | – | A search query. Repeat the flag for several queries. |
| `--search-backend` | `bm25` | Search method: `bm25`, `tfidf`, or `embed`. |
| `--eval` | off | Run the leave-one-system-out evaluation and ablation. |
| `--exclude-system NAME` | – | Leave a Loghub system out of training and matching. Repeatable. |
| `--retrain` | off | Ignore the cached model and train again. |

> **Important:** if the log you are analysing *is* one of the Loghub files (for example you are testing on Loghub's Apache log), use `--exclude-system Apache`. Otherwise the tool has already "seen the answers" and the results will look better than they really are.

---

## Reading the report

The report is Markdown with these sections:

**Summary (top of the report)**
How many lines were found, how many templates they collapsed into, which stated levels were seen, and how many templates have no close Loghub match.

**Look at these first**
The main table, ranked by suspicion score. Columns:

| Column | Meaning |
|---|---|
| `#` | Rank. |
| `score` | Overall suspicion, from 0 to 1. |
| `lines` | How many lines used this template. |
| `P(abn)` | The classifier's probability that this is abnormal. |
| `novelty` | How unlike anything in Loghub this template is (1 = nothing similar). |
| `stated` | The highest level the log itself declared for this template (WARN, ERROR...). |
| `1st line` | Line number of the first occurrence, so you can jump straight to it in the file. |
| `template` | The pattern. `<*>` marks the parts that vary. |

**No close Loghub match**
The most frequent templates that look unlike anything in Loghub. These could be app-specific messages, so they deserve a glance.

**Model and stated level disagree**
Two lists that are often the most interesting:
- *Model says abnormal, log says INFO/DEBUG.* The message sounds bad but the app called it harmless.
- *Log says WARN+, model sees nothing unusual.* The app flagged it, but the wording looks routine.

**Do the components help?**
A self-check. For logs that contain both normal and WARN+ levels, it shows how well each score component predicts the stated level (AUC: 0.5 = random guessing, 1.0 = perfect). Use it to decide whether to adjust the weights. If your log has no stated levels, this section tells you so.

**Settings**
The options used for this run, so a report can be reproduced.

---

## How the suspicion score works

Each template gets a score from 0 to 1. It is a weighted average of four parts:

| Part | Weight | Meaning | Why this weight |
|---|---|---|---|
| **model** | 0.40 | Classifier's P(abnormal), trained on Loghub. | The only part that understands *meaning* ("failed", "refused", "timeout"). |
| **stated** | 0.25 | Level the log declared: WARN = 0.6, ERROR/FATAL = 1.0, INFO/DEBUG = 0. | Reliable when present, but many logs have no levels and some apps misuse them. |
| **novelty** | 0.20 | 1 minus the similarity to the nearest Loghub template. | Unfamiliar messages deserve a look, but app-specific INFO is also "novel", so it is not weighted higher. |
| **rarity** | 0.15 | Higher for messages that appear rarely. | One-off messages stand out, but rare does not always mean bad (startup lines are rare too). |

Notes:
- If **no line** in your log has a stated level, the `stated` weight is dropped and the other three are rescaled automatically.
- These weights are a **starting point, not truth**. Check the "Do the components help?" section and adjust with `--weights`.
- Any weights you leave out of `--weights` keep their defaults, and the total is always renormalised.

---

## Searching your log

```bash
python <your.log> my.log --query "disk failure"
```

For each query you get a before/after comparison:

1. **Before expansion:** a plain keyword search over your templates. For "disk failure" this might return nothing, because your log says `EXT3-fs error on sda1`.
2. **Expansion:** the tool finds Loghub templates that do match your query (for example "hard drive failure ...") and borrows their most common extra words (up to 6) to enlarge your query.
3. **After expansion:** the search runs again with the richer query and usually finds the real messages.

If the keyword search finds nothing in Loghub either, the tool tries a meaning-based (embedding) search to build the expansion, as long as `sentence-transformers` is installed.

Search methods (`--search-backend`):
- `bm25` – classic keyword ranking (default, no extra install).
- `tfidf` – weighted word overlap.
- `embed` – matches by meaning (needs `sentence-transformers`).

---

## Evaluating the model

```bash
python main.py --eval
```

This runs two tests:

**Leave-one-system-out.** For each Loghub system, the classifier is trained on the *other* systems and tested on the held-out one. This answers the real question: *"Will it work on a log from a system it has never seen?"* It prints AUC, average precision and F1 for each system, and the mean.
If mean AUC is above 0.97 you get a warning, because that usually means data leaked between training and test.

**Ablation.** A grid of `unit` (line / template) x `features` (word / char / word+char) so you can see which choices matter.

Useful extra checks for individual parts:

```bash
python parse.py --selftest              # checks timestamp/level parsing on 11 sample lines
python parse.py my.log                  # shows how your log is parsed (first 15 lines)
python data.py loghub                   # loads Loghub and prints per-system stats
python model.py loghub                  # the same evaluation, standalone
python templates.py loghub Apache HDFS  # tests Drain settings against ground truth
```

`templates.py` tries `sim_th` 0.2/0.4/0.6 and `depth` 3/4/5, and reports *grouping accuracy* and *adjusted Rand index* against Loghub's known templates. Use it to pick good Drain settings.

---

## Project files

| File | Job |
|---|---|
| `main.py` | The command-line entry point that runs the whole pipeline. |
| `data.py` | Loads the Loghub CSVs, masks numbers/IPs/etc., maps levels to normal/abnormal, and offers optional sentence embeddings. |
| `parse.py` | Reads your raw log: removes timestamps and hostnames, finds the stated level, extracts the component. |
| `templates.py` | Groups lines into templates with Drain3 and measures grouping quality. |
| `model.py` | The abnormal-vs-normal classifier, plus the evaluation and ablation code. |
| `match.py` | Finds the nearest Loghub template for each of your templates. |
| `report.py` | Computes the suspicion score and builds the Markdown report. |
| `search.py` | BM25/TF-IDF/embedding search with Loghub-based query expansion. |

`loghub_2k_all.csv` is a combined snapshot of the processed Loghub data (32,000 rows). The code itself reads the per-system CSVs from the `loghub` folder, not this file.

---

## Details

**Masking.** Before grouping, values that change every line are replaced with placeholders, in this order: UUIDs `<UUID>`, IP addresses `<IP>`, MAC addresses `<MAC>`, times `<TIME>`, hex values `<HEX>`, and other numbers `<NUM>`. This is what lets "Failed password from 1.2.3.4" and "Failed password from 5.6.7.8" become one template. The classifier and matcher then ignore the placeholders so they don't dominate the similarity.

**What counts as "abnormal" in Loghub (training labels).**
- WARN, ERROR and FATAL (and their aliases such as CRITICAL, SEVERE, EMERG) = abnormal.
- INFO (and NOTICE) = normal.
- DEBUG/VERBOSE/TRACE = normal by default, or excluded with `--debug-policy drop`.
- BGL and Thunderbird have their own labels (`-` = normal, anything else = alert); these **override** the level.
- Levels the tool doesn't recognise (such as HPC states) stay unlabelled and are not used for training.

**Why train on templates, not lines (default).** Loghub files are dominated by a few messages repeated thousands of times. Training on one row per template stops those repeats from drowning out everything else.

**Level detection in your log.** `parse.py` understands many common formats (Apache, syslog, Hadoop/Java, Spark, HDFS, Android logcat, Windows CBS, Zookeeper, OpenStack, BGL...). It only looks near the start of the message, and a word like "Error" at the start of a sentence (`Error opening file`) is *not* treated as a level.

**Model cache.** The cached model's name includes the features, unit, debug policy and excluded systems, so different settings never overwrite each other.

**Two classes of backend.** The default options (`char` features, `tfidf` matching, `bm25` search) need no extra downloads. Only the `embed` options require `sentence-transformers`, which downloads a small model (`all-MiniLM-L6-v2`) on first use.

---

## Limitations

- **A prioritisation aid, not a verdict.** A high score means "look here first", not "this is definitely a bug".
- **Loghub is a small sample** (2,000 lines per system, 13 systems), so unusual domains will look "novel" even when they are harmless.
- **Training labels come from log levels**, and apps sometimes misuse levels. The model learns what *is usually called* a warning or error, not a guaranteed truth.
- **Rare is not always bad** (startup and shutdown messages are rare), and **frequent is not always fine** (a repeated error is still an error).
- **Weights are hand-chosen.** Use the "Do the components help?" section on a log with stated levels to tune them.
- **Search expansion depends on Loghub vocabulary.** If your topic doesn't appear in any Loghub system, expansion adds nothing.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No structured 2k CSV found for X` | The Loghub clone is missing or in a different folder. Check `--loghub` and that `loghub/X/` exists. |
| `embedding backend needs: pip install sentence-transformers` | You chose an `embed` option. Install the package, or switch back to `char` / `tfidf` / `bm25`. |
| Report says "stated levels: none found" | Your log has no recognisable levels. This is fine; the `stated` weight is dropped automatically. |
| Everything is in one template, or thousands of templates | Adjust `--sim-th` (lower = broader groups, higher = narrower) and compare with `python templates.py`. |
| Results look too good on a Loghub file | Add `--exclude-system <Name>` so the tool can't train on your test log. |
| Changed options but results look the same | Add `--retrain` to rebuild the cached model. |
