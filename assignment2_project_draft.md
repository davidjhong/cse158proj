# Assignment 2 project draft

## Working title

**Predicting the Next Book: Long-Term Preferences and Recent Reading History**

Status: project proposal and notebook outline. The models, experiments, and results below are planned work; no new CSV analysis or model training was performed to prepare this draft.

## 1. Project overview

### Draft introduction

Book recommendation involves both persistent preferences and changing interests. A reader may generally favor a particular kind of book while their recent interactions reflect a more immediate interest. This project investigates whether recent interaction history improves next-book prediction beyond a model of long-term preferences.

We will use the course-provided user–book interaction data from Assignment 1, focusing on `task_5_train.csv`. Given a user's observed history and two candidate books, the task is to identify the book associated with the user's next recorded interaction. We will compare a popularity baseline, a matrix factorization model trained for personalized ranking, a recent-history similarity model, and a simple combination of the latter two.

The contribution will be a controlled empirical comparison: determining whether recent history adds predictive value, which users benefit, and whether the gain justifies the added computation. We will use established methods and a reproducible evaluation protocol.

### Research question and hypotheses

**Main question:** Does recent interaction history improve next-book prediction beyond long-term collaborative preferences?

- **H1:** Personalized ranking outperforms a popularity-only baseline.
- **H2:** Combining long-term preferences and recent history improves on the long-term model alone.
- **H3:** Any gain depends on history length and item popularity.

These are hypotheses to test, not promised outcomes. A well-supported negative result is still useful: it may show that recency adds little under this dataset and evaluation protocol.

### Scope

Use one task and one training dataset. Reuse relevant data-loading and scoring code from Assignment 1, with attribution to the earlier work, but retrain every model on the new split. Existing fitted models or aggregate statistics may contain the new held-out interactions and must not be reused.

The initial project needs no external metadata, text model, LLM, or large ensemble. The previous six-task program should be reduced to the functions needed for this experiment.

## 2. Dataset, provenance, and exploratory analysis

### Draft dataset description

Our immediate data source is the course's Assignment 1 interaction extract. We will document its exact columns, number of interactions, number of users and books, and preprocessing from the supplied files and course description. The original Goodreads collection provides relevant background: its authors describe collecting public shelves in late 2017 and anonymizing user and review identifiers [1]. The collection's published totals describe the original dataset, not necessarily the course extract.

Before the final submission, confirm the course extract's relationship to that source. Do not infer unprovided filtering rules or claim that we collected the data ourselves. No additional Goodreads download is needed for this project.

An interaction is evidence of recorded engagement, not necessarily enjoyment or a completed read. Accordingly, the task is **next recorded interaction prediction**. Historical ratings can remain available for descriptive analysis, but the initial models will treat observed user–book interactions as implicit feedback.

### Preprocessing and checks

1. Inspect the schema and document the meaning of the timestamp or ordering field.
2. Validate identifiers and inspect missing values and duplicate user–book pairs. Do not silently collapse repeated interactions if they have meaningful order.
3. Sort each user's history using the documented order. For tied timestamps, use a documented deterministic tie-breaker and report that within-tie order may be uncertain.
4. Check timestamp validity; do not silently convert malformed dates into ordinary dates. If reliable provided sequence order exists, use it and state that choice.
5. Create the split before learning ID mappings, popularity counts, embeddings, or score-normalization statistics used by the model.
6. Retain users with at least three usable interactions for the last-two holdout. Report how many users and interactions this excludes and the resulting scope of the evaluation.

Fit modeling choices using training data and validation data as specified below. Keep final test performance and test-outcome analysis sealed until model selection is complete.

### EDA outputs

| Output | Purpose |
|---|---|
| Dataset and split summary table | Establish the sample sizes and evaluation population. |
| Distribution of interactions per user | Show sparse histories and motivate history-length analysis. |
| Distribution of interactions per book, with a suitable log scale | Show popularity concentration and motivate the baseline. |
| Missing, duplicate, and tied-order summary | Explain preprocessing decisions and sequence uncertainty. |
| Validation unseen-item rate; final test rate after selection | Quantify cases where collaborative models lack item evidence. |

Add a time-distribution plot only if timestamps are reliable. Report results for this extract rather than copying statistics from the original dataset website.

## 3. Predictive task and evaluation protocol

### Task definition

For user \(u\), observed history \(H_u\), and candidates \(i_a,i_b\), compute a score \(s(u,i\mid H_u)\) for each candidate. Select the higher-scoring candidate. One is the next recorded interaction; the other is a sampled comparison item. Candidate positions will be randomized using a fixed seed.

This is a sampled pairwise ranking task. It does not measure retrieval from the entire book catalog or establish that the other candidate is a book the user dislikes.

### Chronological split

For each eligible user's ordered history \((i_1,\ldots,i_n)\):

- **Training:** \(i_1,\ldots,i_{n-2}\).
- **Validation target:** \(i_{n-1}\), predicted using the training history.
- **Test target:** \(i_n\), evaluated only after model choices are frozen.

Choose models and hyperparameters on validation performance. Then refit the selected configuration and comparison models on training plus validation interactions. Recompute all fitted statistics from that combined data and predict each user's final interaction using their updated history.

This is a per-user chronological protocol. It is not a single global time cutoff: another user's included interactions may occur later in calendar time than a particular prediction. Explain this limitation instead of describing the experiment as a fully time-causal production simulation.

### Candidate sampling

The instructor's Assignment 1 clarification says that negatives were sampled from interactions, making the sampling frequency proportional to item popularity. We will use that idea with one deliberate adjustment: exclude books already observed in the query user's available history.

- For validation, draw from item frequencies in training interactions only.
- For final testing, draw from frequencies in the refitted training-plus-validation data.
- Reject the positive target and books in the user's history available at that query.
- Do not consult later user interactions to filter validation negatives.
- Save one fixed candidate pair per evaluated user and reuse it across every model in that evaluation phase.

Excluding known books prevents the comparison from being dominated by the already-read shortcut. This changes the Assignment 1 evaluation distribution. Therefore our local scores must not be presented as directly comparable to its leaderboard scores. Sampled unobserved items are comparison items, not verified negative preferences.

### Metrics and validity

**Primary metric: pairwise accuracy**, with ties receiving half credit:

\[
\mathrm{Accuracy}=\frac{1}{N}\sum_u\left[\mathbb{1}(s(u,i_u^+)>s(u,i_u^-))+\tfrac12\mathbb{1}(s(u,i_u^+)=s(u,i_u^-))\right].
\]

Also report scoring time, training time, and the rate of fallback predictions. Report the accuracy difference between the hybrid and long-term model with a paired bootstrap interval over users, using their saved predictions. This estimates evaluation-sample uncertainty conditional on the fitted models and sampled candidates; it does not measure training-seed uncertainty.

Break down final accuracy by history-length and item-popularity groups defined using training statistics. Include group sizes. These analyses should explain performance rather than become a second tuning loop.

Handle unseen items explicitly, such as by giving them a zero latent score and using a documented popularity fallback. Apply the same fallback policy across comparable models and show its effect through the unseen-item breakdown.

Optional extension: rank one positive against 99 fixed, distinct negatives and report Recall@10 and NDCG@10. Label these as sampled-candidate metrics. Do not report top-10 metrics on the two-candidate experiment, where they would be uninformative.

## 4. Models and controlled comparisons

| Model | Score or approach | What the comparison establishes |
|---|---|---|
| Random reference | Expected pairwise accuracy of 0.5 | Chance-level reference; no training required. |
| Popularity | Training interaction count for each item | Whether personalization adds value beyond global frequency. |
| Long-term BPR | User–item latent-factor score | A standard personalized ranking baseline. |
| Recent-history similarity | Mean cosine similarity to the last five observed books | Whether recent context alone is predictive. |
| BPR + recent history | Weighted combination of long-term and recent scores | Whether the two signals complement each other. |

### Long-term personalized ranking

Use Bayesian Personalized Ranking (BPR), an established pairwise learning approach for implicit feedback [2]. The factorization score is

\[
s_{\mathrm{long}}(u,i)=p_u^\top q_i.
\]

Training encourages observed items to outrank sampled unobserved items:

\[
\mathcal{L}=-\sum_{(u,i,j)}\log\sigma\left(p_u^\top q_i-p_u^\top q_j\right)
+\lambda\left(\lVert P\rVert_F^2+\lVert Q\rVert_F^2\right).
\]

Document the training-negative sampler separately from the evaluation sampler. Filter training negatives using training histories only. Do not use validation or test labels to improve training-negative selection.

BPR is appropriate because the evaluation asks for relative ordering. Its limitations include sparse-user estimates, unseen-item handling, and the absence of sequence order in its basic score.

### Recent-history score

Reuse the trained item embeddings rather than training a second large model:

\[
s_{\mathrm{recent}}(u,i)=\frac{1}{|R_u|}\sum_{j\in R_u}\cos(q_i,q_j),
\]

where \(R_u\) contains the last \(\min(5,|H_u|)\) observed books. Define zero-vector and missing-embedding behavior explicitly.

This score emphasizes recent context but does not model the order within those five interactions. Describe it as recency-aware similarity, not a full sequence-transition model.

### Hybrid and essential ablation

Combine the scores:

\[
s_{\mathrm{hybrid}}=\widetilde{s}_{\mathrm{long}}+\alpha\widetilde{s}_{\mathrm{recent}}.
\]

Normalize the score scales using statistics estimated from training-only scoring examples, document the sampling procedure, and choose \(\alpha\) on validation. Recompute the same normalization procedure after refitting. Do not derive normalization from test labels.

The important ablation replaces the recent five books with **all available history** in the similarity term. Give both hybrids the same small validation search budget. If both improve similarly, the evidence supports an extra similarity signal but does not establish a special benefit from recency.

For implementation efficiency, cache normalized item vectors and each user's mean history vector. This avoids forming a dense item-by-item similarity matrix. The recent and full-history variants can share one fitted BPR model.

## 5. Experiment budget and results template

Keep the initial experiment bounded:

1. Run one local data audit and save the split, candidate pairs, and configuration.
2. Train one BPR configuration, optionally one additional regularization setting. Use the existing Assignment 1 configuration as a starting point, with freshly initialized parameters.
3. Cache validation scores and try a small hybrid-weight grid, such as \(\alpha\in\{0,0.25,0.5,1,2\}\). This requires no additional embedding training.
4. Compare the recent-history and full-history hybrids using those cached scores.
5. Freeze all choices, refit the selected embedding configuration once, and evaluate the comparison methods on the same final test pairs.
6. Generate plots, subgroup tables, and bootstrap intervals from saved predictions.

### Main results table — to fill after local execution

| Method | Validation accuracy | Test accuracy | Training time | Scoring time |
|---|---:|---:|---:|---:|
| Random reference | 0.500 expected | 0.500 expected | N/A | N/A |
| Popularity | TBD | TBD | TBD | TBD |
| BPR | TBD | TBD | TBD | TBD |
| Recent-history similarity | TBD | TBD | Shared BPR fit | TBD |
| BPR + full-history similarity | TBD | TBD | Shared BPR fit | TBD |
| BPR + recent-history similarity | TBD | TBD | Shared BPR fit | TBD |

Report accuracy changes in **percentage points** and include the uncertainty interval for the main comparison. Keep the previous Assignment 1 public Task 5 score, approximately 0.9187, out of this table: it used another model and evaluation setup.

### Draft results discussion to complete

> The strongest method under our fixed evaluation protocol was [METHOD], achieving [ACCURACY]. Relative to BPR, the recent-history hybrid changed accuracy by [DELTA] percentage points, with a paired bootstrap interval of [LOWER, UPPER]. The full-history ablation [RESULT], suggesting [INTERPRETATION ABOUT RECENCY]. The largest differences occurred for [USER OR ITEM GROUP], although [LIMITATION]. These findings support [WHICH HYPOTHESES] under sampled pairwise evaluation.

If results do not support the hypotheses, report that directly. Do not introduce a large ensemble merely to ensure a winning result.

## 6. Related work and limitations

Discuss these sources in relation to the experiment:

- **Goodreads data and behavior chains:** Wan and McAuley study recommendation using relationships between implicit and explicit feedback [3]. This motivates the data context, but our core study uses a single interaction signal rather than reproducing their multi-behavior model.
- **BPR:** Rendle and colleagues introduce a pairwise optimization criterion for personalized ranking [2]. We use its matrix factorization form as the long-term baseline.
- **Sequential recommendation:** Rendle, Freudenthaler, and Schmidt-Thieme combine persistent preferences and transitions in Factorizing Personalized Markov Chains [4]. This motivates examining recent context. Our embedding-similarity hybrid is a simpler model and should not be labeled an implementation of FPMC.

Compare the questions and qualitative findings with prior work. Published scores are not directly comparable unless dataset, split, candidate sampling, and metrics match.

State the practical limitations: sampled comparisons are easier than full-catalog retrieval; observed behavior reflects exposure as well as preference; tied or unreliable timestamps weaken sequence conclusions; collaborative models struggle with unseen items; the eligible-user filter omits the shortest histories; and per-user holdouts do not enforce global chronological availability.

## 7. Notebook and presentation structure

The assignment grades the notebook and presentation together. Organize the notebook so a peer grader can understand all results without executing it.

| Notebook section | What it should contain |
|---|---|
| Predictive task | Research question, task definition, hypotheses, scope. |
| Data and EDA | Provenance, schema, cleaning decisions, split statistics, plots. |
| Modeling | Scores/objective, short implementation walkthrough, tradeoffs. |
| Evaluation | Split and sampling code, metrics, results, ablation, errors. |
| Related work and conclusions | Citations, comparisons, limitations, evidence-based answer. |

## References

Assignment requirements: *158 / 258 2026 Assignment 2*, supplied course PDF.

1. UCSD Goodreads Book Graph dataset documentation. <https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html>
2. Steffen Rendle, Christoph Freudenthaler, Zeno Gantner, and Lars Schmidt-Thieme. **BPR: Bayesian Personalized Ranking from Implicit Feedback.** UAI, 2009. <https://arxiv.org/abs/1205.2618> (later arXiv posting of the 2009 paper).
3. Mengting Wan and Julian McAuley. **Item Recommendation on Monotonic Behavior Chains.** RecSys, 2018. <https://cseweb.ucsd.edu/~jmcauley/pdfs/recsys18b.pdf>
4. Steffen Rendle, Christoph Freudenthaler, and Lars Schmidt-Thieme. **Factorizing Personalized Markov Chains for Next-Basket Recommendation.** WWW, 2010. <https://www.ismll.uni-hildesheim.de/pub/pdfs/RendleFreudenthaler2010-FPMC.pdf>
