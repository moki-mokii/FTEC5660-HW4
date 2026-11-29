# FTEC5660 Homework 4

## Homework 4 solution

```mermaid
flowchart TD
    A["Company reports in HTML"] --> B["Read report metadata and label table values"]
    B --> C["Section and table chunks"]
    B --> D["One-row, one-year annual table chunks"]
    C --> E["BM25+ index and company pools"]
    D --> F["Lookup by company and year"]
    Q["Question"] --> P["Parse companies, fiscal year, and report type"]
    P --> M{"Direct table match for every requested company?"}
    F --> M
    M -->|Yes| H["Selected evidence"]
    M -->|No| R["Route and rank each company's candidates"]
    E --> R
    R --> S{"Evidence supports every requested company?"}
    S -->|Yes| J["Interleave companies and take up to five chunks"]
    J --> H
    S -->|No| N["NOT_FOUND"]
    H --> G["Fixed DeepSeek generator"]
    G --> O["results.csv"]
    N --> O
```

The pipeline reads the company, reporting year, and document type from each report and keeps table values next to their row label, column label, and units. Section chunks preserve surrounding prose and support general search with BM25+. For annual-report questions with a precise row and year match, the retriever sends the original row excerpts for the requested period. Other questions use company, document type, and year to narrow the candidate pool, with financial synonyms and query terms guiding ranking within that pool. Year routing can use the following annual report when it prints the requested year as a comparative column. The retriever interleaves company results for comparisons and returns an empty list when the requested company, period, or metric lacks supporting evidence.

### Ablation study

Each configuration was evaluated on the same 60 questions in `public_test` with the supplied `deepseek-v4-flash` generator. The B0 document body comes from BeautifulSoup `get_text()` and is split with `RecursiveCharacterTextSplitter` at 1,500 characters with 100 characters of overlap. B0 attaches the required document metadata, ranks the entire corpus with BM25Okapi over lowercased whitespace tokens, skips query parsing, and always returns five chunks. V1 uses the same text splitter. Each later row changes one component of the immediately preceding configuration.

Recall@5 counts the 46 answerable questions for which the retrieved chunks contain all annotated evidence. Accuracy counts all 60 questions. The rejection column counts how many of the 14 unanswerable questions receive an empty retrieval. The input token and wall-clock columns are per full run and timing includes the generator requests.

| Variant | Change | Recall@5 | Answer accuracy | Rejected | Generator calls | Input tokens | Wall time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [B0](ablation_results/B0/results.csv) | Naive RAG | 16/46 (34.8%) | 26/60 (43.3%) | 0/14 | 60 | 122,249 | 15.47 |
| [V1](ablation_results/V1/results.csv) | Labelled table text | 15/46 (32.6%) | 28/60 (46.7%) | 0/14 | 60 | 123,437 | 11.89 |
| [V2](ablation_results/V2/results.csv) | Section-aware chunking | 12/46 (26.1%) | 25/60 (41.7%) | 0/14 | 60 | 64,908 | 13.50 |
| [V3](ablation_results/V3/results.csv) | Word tokenization | 10/46 (21.7%) | 24/60 (40.0%) | 0/14 | 60 | 61,055 | 12.64 |
| [V4](ablation_results/V4/results.csv) | BM25+ scorer | 11/46 (23.9%) | 24/60 (40.0%) | 0/14 | 60 | 66,709 | 12.37 |
| [V5](ablation_results/V5/results.csv) | Parsed metadata routing | 33/46 (71.7%) | 46/60 (76.7%) | 0/14 | 60 | 71,406 | 11.21 |
| [V6](ablation_results/V6/results.csv) | Focused query terms | 46/46 (100%) | 60/60 (100%) | 0/14 | 60 | 76,265 | 12.06 |
| [V7](ablation_results/V7/results.csv) | Per-company result interleaving | 46/46 (100%) | 59/60 (98.3%) | 0/14 | 60 | 76,330 | 12.00 |
| [V8](ablation_results/V8/results.csv) | Evidence-based abstention | 46/46 (100%) | 59/60 (98.3%) | 14/14 | 46 | 56,532 | 11.01 |
| [V9](ablation_results/V9/results.csv) | Compact fiscal-year rows (final) | 46/46 (100%) | 60/60 (100%) | 14/14 | 46 | 20,436 | 10.78 |

All variants retained 46 of 46 answerable questions. V5 through V7 use parsed metadata for candidate selection and fall back to a broader pool when routing finds no candidates. V8 adds the decision to return an empty list. The aggregate measurements are in [summary.csv](ablation_results/summary.csv).

#### What changed at each step

- **V1.** Repeating row and column labels made the table values interpretable in isolation. Global ranking still missed relevant chunks. The new layout recovered operating income in `q036` and lost the prior-year borrowing evidence in `q026`. Both runs answered 14 answerable questions correctly. The two-answer increase in overall accuracy came from the generator correctly declining two unanswerable questions.
- **V2.** Keeping headings with shorter section chunks reduced generator input by about 47% from V1. With global top-five ranking still in place, separating the narrative and statements sometimes left the exact number outside the context. For `q002`, the generator used a rounded 1,600 million figure and missed the reported 1,574.7 million.
- **V3.** Splitting punctuation changed which documents received lexical matches, even though the chunks were the same. With the full corpus still competing, two evidence hits were lost on net. In `q020`, the relevant Midstream segment evidence moved outside the top five.
- **V4.** Switching the scorer recovered one evidence hit and the answer to `q047`. The generator also began answering `q044` with a figure for a different company, leaving overall accuracy level with V3.
- **V5.** Routing by company, document type, and fiscal coverage recovered 22 evidence hits. For example, the top two contexts for `q021` now came from the two requested companies' annual reports. Those contexts were still report covers, so routing alone did not retrieve the cash figures for that question.
- **V6.** Removing company names, date phrases, and generic words from the BM25+ query reduced matches on report covers. Normalizing metric aliases helped the remaining terms align with the reports. In `q021`, the cash and cash equivalents rows reached the context, and the generator answered correctly.
- **V7.** Interleaving company-specific rankings put both requested companies in the first two results for 12 of 12 comparisons, up from 9 of 12 in V6. Recall@5 was already at its ceiling. The answer to `q023` changed even though both required facts remained in the context.
- **V8.** Checking the company, period, and supporting evidence before generation removed 14 calls while preserving all answerable retrievals. V7's generator already answered `NOT_FOUND` on all 14 unanswerable questions, so the new gate saved work without changing their scored answers in this run.
- **V9.** Sending a row for the requested fiscal period where a direct match exists reduced generator input by 64% from V8. The shorter context also resolved the remaining comparison error in this run.

#### Error analysis

- **Wrong company.** In `q044`, B0 and V5 answered 231.3 million for Orchid Bay Resorts, which is absent from the corpus. The value came from Orchid Bay Hotels' annual report. V8 and V9 detect the absent company and pass an empty context to the generator.
- **Right evidence, wrong decision.** In `q023`, V7 and V8 retrieved year-end cash of 445.1 million for Lumen Harbor Foods and 507.2 million for Sablewood Retail, yet the generator selected Lumen Harbor Foods. Their contexts contained multiple fiscal years and cash-flow rows. V9 supplied each company's balance-sheet row for 31 December 2024, and the generator selected Sablewood Retail.
- **Earlier fiscal year in a later report.** For `q050`, V8 already answered correctly using the regional-revenue table and several other FY2024 report chunks. V9 retained the FY2024 report as a source and sent a single Europe, Middle East and Africa row carrying the FY2023 value of 493.5 million. This preserves the comparative-column evidence while removing neighbouring amounts.

These measurements are single runs on the public set. The per-question files show where rankings and answers changed. Wall-clock time also reflects API conditions during each run.

#### Reproduce the study

With `requirements.txt` installed and `DEEPSEEK_API_KEY` configured, run the experiment into a new directory.

```bash
python ablation.py --data-folder public_test --output-dir ablation_recheck
```

Repeat `--variant` to select individual rows. The script writes one course-runner `results.csv` per variant and an aggregate `summary.csv`. V9 uses the same entry points as `python hw4.py --data-folder public_test`. All configurations use the supplied generator and scoring functions. [Experiment script](ablation.py)

## Task 6 Reflection

### The person I would want to be

Ten years from now, I hope to be someone people can trust with an uncertain decision. I want to be comfortable asking for more evidence, explaining what I relied on, and taking responsibility for the outcome. If powerful agents give me back time, I want to spend some of it paying closer attention to the people around me.

### Ambitions that would still matter

I still want to understand AI systems deeply enough to build and evaluate them in settings where their outputs matter. In this homework, the generator received the correct cash figures for both companies and still picked the company with less cash. That result makes me want to get better at designing tests that reveal what a system can do reliably and where someone still needs to review its work.

### What I would want to be known for

I would like people to remember that I took their questions seriously, kept my commitments, and shared credit. If a classmate came to me embarrassed about being stuck, I would want them to leave with a clearer starting point and feel comfortable asking for help again. That kind of patience matters to me beyond any particular project or job title.

### What I would still struggle for

I would still spend time working through difficult ideas until I could explain them in my own words. I want to experience the point at which a confusing idea begins to make sense, including the work of finding out why my first explanation fell apart. I would also have difficult conversations with people I care about myself. The effort of listening and responding is part of what makes those conversations matter.

### What I would still bring to others

I would value the ability to ask a precise question, check whether a source supports a claim, and explain uncertainty in terms another person can act on. Working with people who have different priorities would also teach me what a technically sound proposal asks of the people who have to use it. Curiosity and the willingness to revise a view would help me keep learning from both the evidence and those conversations.

### How I would define myself

I would define myself by the commitments I keep, the people I make time for, and the principles I follow when they cost me something. One ordinary test is whether I follow through on a promise when a more interesting opportunity comes along. My skills would help me honour those commitments. The commitments themselves would tell me who I am becoming.

### What I would start doing tomorrow

Tomorrow, I will spend the first 25 minutes of my next AI-assisted task writing my own approach and one concrete way it could fail. After using the agent, I will verify one consequential claim against the original source or an independent calculation, then write down what changed my mind. I want to make this a habit while I am still learning how much of my work to delegate.
