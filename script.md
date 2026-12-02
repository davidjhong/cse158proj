# Predicting the Next Book: slides and script (v3, pooled Goodreads genres)

Target: 20 minutes. [Brackets] are actions or things to show; don't read them aloud.
"On screen" = what goes on the slide. "Say" = talking points, written out in full.

## Before you record

- Do NOT read this word-for-word. The rubric gives a 1/5 if the presentation "seems to be automatically generated." Rehearse it once or twice, then say it in your own words. Point at real things on screen: "this line", "this cell", "this curve".
- Do one timed run-through. The spoken text is about 3,200 words with everything included, and about 2,850 with the [OPTIONAL] blocks cut. At a normal pace (about 150 words a minute) that's 19 minutes plus 1-2 minutes of scrolling, so about 20.5 minutes. Cut the optional blocks unless your run-through comes in under 20 minutes. The assignment allows about 10% over, so stay under 22.
- Say the section out loud at each change ("Section 3, modeling"); the script already does. The rubric asks for an organization that is "very obvious to graders".
- If several of you present, split by section (1-2, 3, 4, 5 + conclusion) and say who is talking at each handover.
- Everything graders see is in workbook.html, the only notebook they get. The EDA is section 2 of it. Zoom the browser (Ctrl +) so code is readable at 1080p.
- Slide numbers match the deck (258RP): some slides are split into a/b. Slide images: EDA charts are in results_genre_eda/figures/ (eda_figure_1.png to eda_figure_8.png); the charts for slides 15a and 17 are in slide_figures/ (made by make_slide_figures.py from the same saved results as the notebook).
- Export: MP4 (H.264), more than 1 MB. Google Drive sharing set to "Anyone with the link". Put the link in video_url.txt.
- Add names, or leave them off to blind the submission.

## Timing plan

| Section | Slides | Time |
|---|---|---|
| 1. Predictive task, baselines, validity | 1-4 | 0:00-2:15 |
| 2. Data and EDA | 5-10 + notebook section 2 | 2:15-7:00 |
| 3. Modeling | 11-13 + code | 7:00-11:00 |
| 4. Evaluation: metric, protocol, results | 14-17 + notebook section 4 | 11:00-17:15 |
| 5. Related work | 18-20 | 17:15-20:00 |
| Conclusion | 21 | 20:00-21:00 |

---|---|---|
| 1. Predictive task and evaluation plan | 1-5 | 0:00-3:00 |
| 2. Data and EDA | 6-11 + notebook section 2 | 3:00-7:30 |
| 3. Modeling | 12-14 + code | 7:30-11:00 |
| 4. Evaluation and results | 15-17 + notebook section 4 | 11:00-16:45 |
| 5. Related work | 18-20 | 16:45-19:45 |
| Conclusion | 21 | 19:45-20:45 |

---

## Section 1: Predictive task (0:00-2:15)

### Slide 1: Title
On screen:
- Predicting the Next Book
- Do recent reads help beyond long-term taste?
- [Names, or blank to blind]
- Task, data, models, evaluation, related work, conclusion

**Say:**
Hi everyone. Our project is about predicting the next book someone puts on their Goodreads shelf.
Here's the intuition. Say you've mostly read mysteries for years, and last week you finished the first two books of a fantasy series. BPR learns one vector from your whole history, so a mystery from 2012 counts as much as last week's fantasy book. But your next book is probably the third one in that series.
So our question is: does what you read recently help predict what you read next, beyond your long-term taste?

### Slide 2: Hypotheses
On screen:
- H1: personalized ranking (BPR) beats popularity
- H2: adding recent history improves on BPR
- H3: the gain depends on history length, book popularity and genre
- Fixed before the final test; "no" would also be an answer

**Say:**
We fixed three hypotheses before the final test. H1 is a sanity check: personalization should beat popularity. H2 is the main question: does recent history improve on BPR? H3 asks where the gain shows up: which users, books and genres. A "no" would have been a fine answer too, and we'll answer each at the end.

### Slide 3: The task, concretely
On screen:
- One user's books in time order: b1 ... b(n-2) = training | b(n-1) = validation | b(n) = test
- Test query: the user's history + {true next book, sampled comparison book}, in random order
- Output: which candidate is the real next book
- 94,148 users, so 94,148 test pairs
- Metric: share of pairs ranked correctly (random = 50%); justified in Section 4

**Say:**
Concretely, take one user's books in time order. We hide the last book for testing and the one before it for validation. Everything earlier is training.
At test time, we pair the hidden book with one comparison book this user never shelved, shuffle the two, and ask each model to score both. The model is right if the true book gets the higher score. We do this once per user, so the test set is about 94 thousand pairs. Guessing gets 50%; we'll justify this metric properly in the evaluation section.

### Slide 4: Baselines and validity
On screen:
- Baselines: random (0.5, calculated), popularity, Jaccard similarity to recent books (from class), BPR
- Controls: recent-only, and BPR + full history (the ablation)
- Validity: hold out by time; tune alpha on validation only; refit once; score test once; same pairs for every model; paired bootstrap intervals

**Say:**
Our baselines are random, popularity, and two models from class: Jaccard similarity, the classic similarity-based recommender, and BPR. The key control is BPR plus similarity to the user's full history. If any extra similarity term helps, that version should do just as well. If only the recent version helps, the gain is really about recency.
For validity, we tune our one parameter on validation only, score the test set once, give every model the same pairs, and put bootstrap intervals on the differences.

---

## Section 2: Data and exploratory analysis (2:15-7:00) [workbook.html, section 2]

### Slides 5a-5b: Where the data comes from (5b = the size bar chart)
On screen:
- UCSD Goodreads dataset (Wan and McAuley, RecSys 2018): public Goodreads shelves, crawled in late 2017
- Built for recommendation research: how shelving, reading, rating and reviewing relate ("behavior chains")
- The eight genre files: children, comics & graphic, fantasy & paranormal, history & biography, mystery/thriller/crime, poetry, romance, young adult
- 210 million interactions in total, from 2.7 million (poetry) to 55 million (fantasy)
- One record = one book on one user's shelf: is_read, rating (0 = none), review, date_added, read_at
- Downloaded with download.ipynb; all 210M lines parsed, zero errors

**Say:**
Section 2, the data. Our data is the UCSD Goodreads dataset, which Mengting Wan and Julian McAuley collected from public Goodreads shelves in 2017. They built it for recommendation research, to study how shelving, reading, rating and reviewing a book relate to each other. It comes split by genre, and we downloaded all eight genre files: about 210 million interactions, from under 3 million in poetry to 55 million in fantasy. [Point at the bar chart, section 2.1.]
Each record is one book on one user's shelf: whether they marked it read, a star rating or zero for none, whether they reviewed it, and the date it was added. The date matters most for us, because it puts each user's books in order. We parsed every line and none failed.

### Slide 6: What does one interaction mean? [sections 2.2 and 2.3]
On screen:
- Only 43-66% of shelf entries are marked read; 39-63% are rated; 6-8% have a review
- The rest is mostly "to-read": intentions, not reading
- Among rated entries, 4 and 5 stars are the majority everywhere (mean 3.85-4.06)
- Our choice: every shelf entry counts as a positive

**Say:**
The first thing the EDA changed is what an "interaction" means. [Point at the chart.] Only about half of shelf entries are marked read: 43% in history, 66% in children's books. Most of the rest are "to-read" lists. We decided to count every shelf entry, so we're predicting the next book someone shelves, which is partly what they *intend* to read. We come back to that as a limitation.
[OPTIONAL] [Show the stars chart.] When people do rate, it's mostly four or five stars. People rate books they chose and liked, which is one reason we treat this as implicit feedback and don't predict stars.

### Slide 7: Long tails and bulk shelving [sections 2.4 and 2.6]
On screen:
- Top 1% of books take 36-53% of all interactions
- Median user: 3 entries (poetry, comics) to 20 (fantasy)
- 27-50% of a user's consecutive entries are less than 1 minute apart
- So "the last 5 books" is often one batch added in one sitting

**Say:**
[Point at the curves.] Users and books are heavy-tailed in every genre. The top 1% of books get a third to a half of all interactions, which is why popularity is a strong baseline and why, as you'll see, we draw comparison books by popularity.
[Show the gap chart.] This one surprised us. Between a quarter and a half of a user's consecutive entries are less than a minute apart. That's bulk shelving: importing a list, or catching up on a month of reading at once. So a user's "last five books" may be one batch, and the order inside it is basically arbitrary.

### Slide 8: Is there a recency signal before any model? [section 2.7: lag curves and table]
On screen:
- Pairs of books L positions apart on a user's shelf: how often is it the same author?
- Previous book: 11-37% same author. Random book from the same user: 1.6-8%. That's 3-10 times higher.
- Only pairs at least a day apart: still 2-2.6x in fantasy, romance, young adult; gone in children and poetry
- Prediction: if H2 holds anywhere, it's in fantasy, romance and young adult

**Say:**
This uses no model at all. Take two books a user shelved L positions apart: do they share an author? We compare with two random books from the same user, which is long-term taste, and two random books from anyone. [Point at one panel.]
If order didn't matter, the curve would be flat at the dashed line. Instead it starts high and decays. In fantasy, the previous book has the same author 31% of the time, against 3.5% for a random book from the same shelf. Across genres, that's three to ten times higher.
Bulk shelving inflates this, so the lighter line only counts pairs shelved at least a day apart. The effect shrinks a lot, but in fantasy, romance and young adult it's still two to two and a half times the baseline. In children's books and poetry it's gone. So the data made a prediction before we built anything, and we'll check it in the results. [OPTIONAL] We used author, not series, because the metadata gives different Harry Potter books different series IDs, so series matching undercounts.

### Slides 9a-9b: From eight files to one dataset (9b = overlap heatmaps) [sections 2.8 and 2.11, then the pooled audit table]
On screen:
- 21% of users appear in all eight genre files; 83% of books appear in exactly one
- So we pool genres by user: a random 100,000 of 856,055 users, with every shelf entry in any genre
- 24.5M rows, minus 4.6M duplicates (same entry in several genre files, identical dates) = 19.9M interactions, 913K books
- Sampling users, not rows, keeps each reader's timeline complete
- Code: build_pool, notebook section 2.11

**Say:**
[Show the overlap heatmap.] The genre files aren't separate populations. About one in five users is in all eight, while most books are in just one. So a reader's real history crosses genres, and if we modeled one genre we'd cut it apart.
So we pool. Training BPR on all 856 thousand users would take hours, so we sample 100 thousand users at random and keep every shelf entry each of them has, in any genre. [Show the audit table.] A book in two genre files shows up twice, so we remove those duplicates, which all had identical dates. That leaves about 20 million interactions on 913 thousand books, and a book-genre table we use later to report results by genre.
[Show build_pool.] This is the function that does it: it samples the users with a fixed seed, pulls their rows out of every genre file, drops the repeated user-book pairs, and writes the CSV our pipeline reads.

### Slide 10: Cleaning and split [show prepare_data, then the audit table and distributions]
On screen:
- Missing IDs, duplicate (user, book) pairs, bad timestamps: stop with an error, never drop silently
- 5,852 users with fewer than 3 entries excluded; 94,148 remain
- 530,735 rows (2.7%) tie on the exact second: bulk shelving; order inside a tie is arbitrary
- Per-user split: last = test, second-to-last = validation (same as Fossil and SASRec); not one global cutoff
- Training: median user 73 books; 25% of books appear once; density 0.023%

**Say:**
[Show prepare_data.]
Our cleaning rule is to fail loudly instead of quietly fixing things. Missing IDs, repeated user-book pairs or broken timestamps stop the code with an error, and there weren't any. Users with fewer than three books can't be split, so we drop them: about 6% of the sample. About 2.7% of rows tie on the exact second, which is bulk shelving again, so their order is arbitrary.
[Point at the cumcount line.] This line ranks each user's books in time order: everything before the last two is training, then one validation row and one test row. It's the same leave-last-out split used by Fossil and SASRec. One caveat: it's per user, not one global date.
[Show the distribution table.] Because we pooled genres, histories are long: the median user has 73 books. And a quarter of the books appear only once, which comes up again when we choose comparison books.

---

## Section 3: Modeling (7:00-11:00)

### Slide 11: The models
On screen:
- Input: user, history, candidate book. Output: a score. Predict the higher-scoring candidate
- Popularity: log(1 + training count)
- BPR: s(u,i) = p_u . q_i + b_i; maximize sum of ln sigmoid(s(u,i) - s(u,j)), with L2 regularization
- Recent: mean cosine(candidate, last 5 books), using BPR's item vectors
- Hybrid: BPR / sd_BPR + alpha x recent / sd_recent, alpha chosen on validation
- Ablation: same hybrid with the full history
- Jaccard (class baseline): mean over the last 5 books of |U_c ∩ U_j| / |U_c ∪ U_j|, where U = users who shelved the book; no learning

**Say:**
Section 3, modeling. As an ML problem, the input is a user, their history and a candidate book, and the output is a score. Only one model is actually trained, BPR. Everything else reuses it.
Popularity scores a book by how often it appears in training. It's cheap, but it gives everyone the same answer. Jaccard, the similarity model from class, scores a candidate by how many readers it shares with your last five books, with no training.
BPR learns a 64-number vector for each user and each book, plus a bias per book. It's trained on triples: a user, a book they shelved, and one they didn't, and it pushes the shelved book above the other one. That's our metric, which is why BPR fits this task. It shares information across users, but it can't score books it never saw, and it ignores order completely.
For recency, we take the user's last five books and average the cosine similarity between the candidate's BPR vector and theirs. If your last five were fantasy, a candidate near fantasy books in the embedding space scores high. We drop the bias and use cosine, so we compare direction, roughly "what kind of book is this", not popularity. No extra training. But it's only an average: it doesn't learn which book tends to follow which.

### Slide 12: Two details that make the hybrid work
On screen:
- Mean cosine to 5 books = one dot product with the average of the 5 unit vectors, so precompute one "recent profile" per user
- No 910K x 910K similarity matrix (over 800 billion entries)
- Scales differ (std about 2.0 for BPR vs 0.22 for recent), so divide each by its std, measured on 20,000 random training examples with no labels
- alpha = 1 means equal weight in standard-deviation units

**Say:**
Two details make this work. First, efficiency. Because the vectors have unit length, the average similarity to five books equals one dot product with the average of those five vectors. So we precompute one "recent profile" per user, and scoring a candidate is a single 64-dimensional dot product. Doing it naively with a book-by-book similarity matrix would mean over 800 billion entries.
Second, scale. BPR score differences have a standard deviation of about 2.0 in our run, and the recency differences about 0.22. If we just added them, alpha would mostly be fixing units. So we divide each by its standard deviation, measured on random training examples with no labels. Then alpha has a clear meaning: at one, both signals count equally.

### Slides 13a-13b: Trade-offs (13a) and implementation challenges (13b)
On screen:
| | Training | Scoring | Strength | Weakness |
|---|---|---|---|---|
| Popularity | counts | trivial | robust | same for everyone |
| Jaccard (recent books) | none | set overlaps, about 30 s for all pairs | simple, explainable | needs shared readers; sparse books score 0 |
| BPR | about 23 min (20M rows, 1 thread) | 1 dot product | shares info across users | ignores order; unseen books |
| Recent similarity | none (reuses BPR) | 1 dot product | current interest | no learned transitions |
| Sequence models (FPMC, Fossil, SASRec) | much more | more | learn what follows what | more parameters, tuning, compute |

Implementation challenges:
- 210M raw rows on a 16 GB laptop: stream each file once into compact Parquet (about 19 bytes per row)
- BPR on all 856K users would take hours: sample 100K users, keep full timelines
- No GPU build of implicit on Windows; one CPU thread for reproducibility (about 23 min per fit)
- Item-item similarity: 910K x 910K is too big, so use one "recent profile" vector per user instead

**Say:**
Here's the trade-off. Popularity is free but impersonal. BPR took about 23 minutes per fit on our 20 million interactions, on one laptop CPU thread, and is cheap to score. Recency costs nothing to train because it reuses BPR. Sequence models like FPMC or SASRec actually learn which book follows which, but they need much more tuning and compute. We wanted to know whether the cheapest version of the idea helps before paying for a full sequence model.
The hard part was scale more than modeling. The raw files are 210 million rows and the laptop has 16 GB, so we stream each file once into a compact format. Training BPR on everyone would take hours on one thread, and implicit has no GPU build on Windows, so we sample users but keep their full timelines. And a book-by-book similarity matrix is out of the question, which is why the recent profile trick from the last slide matters.

### Notebook: code walkthrough
**Say:**
[Show Ranker.__init__.]
This builds ID mappings from training data only, a sparse user-by-book matrix, and a second sparse matrix with just each user's last five books.
[Show fit.]
BPR comes from the implicit library: 64 factors, 100 iterations, learning rate 0.05, regularization 0.01, fixed seed, one thread for reproducibility. The library stores the book bias as an extra last column, so we cut it off before computing cosine. Then two matrix products give every user's recent and full-history profiles.
[Show components.]
For each pair, this computes candidate A's score minus candidate B's for every model. If a user or book is unseen, every collaborative model falls back to popularity.
[Show calibrate.]
This measures the two standard deviations. We didn't tune BPR's settings or the window of five. Alpha is the only thing we tuned.

---

## Section 4: Evaluation (11:00-17:15)

### Slide 14: How to evaluate: the metric [show correctness in the notebook]
On screen:
- 1 if correct, 0 if wrong, 0.5 if tied, so random = 0.5
- = AUC, estimated with one comparison book per user
- Why: BPR optimizes a smooth AUC; AUC stays reliable under sampling (Krichene and Rendle, KDD 2020); easy to read
- Not used: RMSE (no ratings modeled); Recall@10 / NDCG@10 (only 2 candidates)
- Gives up: top-of-list quality, full-catalog retrieval

**Say:**
Section 4, evaluation. First, how should this task be evaluated? [Show correctness.] This function is our metric, pairwise accuracy: one point if the true book scores higher, zero if not, half a point for a tie. Random guessing gets 50%.
This is really AUC, the probability that a true book outranks a comparison book, estimated with one comparison per user. We picked it for three reasons. First, it's what BPR is trained for: the BPR paper shows its objective is a smooth version of AUC. Second, it holds up under sampling. Krichene and Rendle showed at KDD 2020 that metrics like Recall@10, computed on a small sample of candidates, can flip conclusions compared with the full catalog, and AUC is the exception. Third, it's easy to interpret.
We don't use RMSE because we're not predicting star ratings. What we give up is top-of-list quality: this doesn't tell you whether a book would make someone's top ten.

### Slide 15a: Protocol [show make_pairs and select_weights in the notebook, then the chart on the slide]
On screen:
- Comparison book: drawn in proportion to training popularity; never already shelved, never the target
- Why: uniform draws are mostly obscure books, so "prefer popular" would win without knowing the user
- alpha from {0, 0.25, 0.5, 1, 2} on validation, then refit on train + validation, then score test once
- [Image: slide_figures/slide15a_validation_search.png]

**Say:**
[Show make_pairs.]
How we pick the comparison book matters a lot. We draw it in proportion to how often it appears in training, excluding anything the user already shelved. If we drew uniformly, most comparison books would be obscure, since a quarter of books appear once, and a model that just prefers popular books would look great without knowing the user. Drawing by popularity makes the comparison book look like a typical book, so the model has to use the user's history.
[Point at the validation chart, or the validation search table in the notebook.]
For the recent hybrid, validation accuracy rises from 89.1% at alpha zero to 91.0% at alpha one, then dips slightly at two. The full-history version barely moves at any alpha. Then we freeze alpha, refit on training plus validation, and score the test set once.

### Slide 15b: Main results [show the main results table]
On screen:
| Method | Validation | Test |
|---|---|---|
| Random (calculated) | 0.5000 | 0.5000 |
| Popularity | 0.5170 | 0.5008 |
| Jaccard, mean over last 5 (class baseline) | 0.7829 | 0.7571 |
| BPR | 0.8910 | 0.8799 |
| Recent only | 0.8959 | 0.8839 |
| BPR + full history | 0.8912 | 0.8801 |
| BPR + recent history | 0.9100 | 0.8981 |
- Hybrid - BPR: +1.82 pp [+1.67, +1.95]. Hybrid - full history: +1.80 pp [+1.66, +1.93]

**Say:**
Popularity gets 50.1%, a coin flip, and that's by design, not a bug. The comparison book was drawn by popularity, so both candidates are about equally popular, and popularity has nothing to go on.
[Show the Jaccard cell.] The Jaccard baseline from class uses the same last five books and gets 75.7%. That's personalized, but 12 points below BPR. And if we keep the same five books and only swap Jaccard for BPR's embedding similarity, which is our recent-only model, we gain almost 13 points. Jaccard needs two books to share actual readers, and a quarter of our books have only one, so learned embeddings measure "similar" much better.
BPR gets 88%, so personalization matters a lot. That's H1.
The recent hybrid is best at 89.8%: 1.8 points above BPR, with a 95% interval from 1.67 to 1.95. [Show paired_bootstrap.] The bootstrap is paired: we resample users and use each user's difference between the two models on the same pair, which cancels out how hard each pair is. It doesn't cover different training seeds, though.
The full-history hybrid is basically BPR, 88.0%, and the recent hybrid beats it by 1.8 points. So the gain isn't from adding a similarity term; it's about recency. That's H2.

### Slide 16: Where it helps: history length and book popularity [subgroup table, then follow-up cells (a), (b), (d)]
On screen:
| History | Users | BPR | Hybrid | Change, pp [95% CI] |
|---|---|---|---|---|
| 1-5 | 5,812 | 0.8813 | 0.8820 | +0.07 [-0.33, +0.45] |
| 6-20 | 13,584 | 0.8994 | 0.8994 | 0.00 [-0.28, +0.29] |
| 21+ | 74,752 | 0.8763 | 0.8991 | +2.28 [+2.11, +2.45] |
- If history <= 5, "last 5" = the whole history (checked: identical scores for 5,708 users)
- Rare target books: recent-only 0.876 vs BPR 0.820
- A history-aware alpha did not help (0.8980 vs 0.8981)

**Say:**
The whole gain comes from users with long histories: plus 2.3 points for 21 or more books, and essentially zero below that. That's also most of our users, 79%, because pooling genres makes histories long.
Why nothing for short histories? If you have five books or fewer, your "last five" is your entire history, so there's nothing recent about it. [Show the "identical: True" line.] We checked: for all 5,708 of those users, the recent and full-history scores are exactly the same. [OPTIONAL] For 6 to 20 books, the last five are already a big part of the history, so BPR's one vector describes it fine. Recency helps when there's a long history for the recent books to stand out from.
[OPTIONAL] It also helps a lot for rare books. For the least popular targets, recent similarity alone gets 87.6%, against 82% for BPR. BPR's user vector serves niche books poorly.
We also tried choosing alpha separately for short and long histories, on validation. It made no difference on test, so one alpha is enough here. [OPTIONAL] Last, 1.9% of test books never appear in training; every method gets those wrong, which caps accuracy at about 98%.

### Slide 17: Where it helps: genre, and staying versus switching [section 4, "Results by genre" cells (e), (f), (g)]
On screen:
- Gain in every genre: +1.5 (poetry) to +2.4 (young adult); all intervals above zero
- EDA prediction only partly right: young adult and romance high, but children and comics high too; r = 0.26
- Next book has the previous book's author: +3.75 pp. Same genre, new author: +2.18. Switches genre: +0.98
- Genre labels alone (share of last 5 books in the candidate's genre): 0.692, far below BPR's 0.880
- [Image: slide_figures/slide17_gain_by_genre.png; optional second image: slide17_stay_vs_switch.png]

**Say:**
Because we pooled genres, we can break the result down by the genre of the true next book. [Point at the left plot.] Recency helps in every genre, from 1.5 points in poetry to 2.4 in young adult, and every interval is above zero.
[Point at the right plot.] We can also check the EDA's prediction. It only partly held. Young adult and romance gain a lot, as predicted, but so do children's books and comics, where the EDA found no signal, and the correlation is weak, 0.26. [OPTIONAL] Our best guess is bulk shelving: the EDA removed same-day pairs on purpose, but the model still benefits from them. With eight genres and overlapping intervals, we don't read much into the ranking.
[Show table (f).] This one is clearer. When the next book has the same author as the previous one, recency adds almost four points. Same genre, different author: about two. When the reader switches genre: one point, still positive. So recency helps most when you keep going with what you were just reading, which is exactly the series example from the start.
[Show table (g).] And a model that only uses genre labels from your last five books gets 69%. That's way above popularity but far below BPR, so the embeddings capture much more than "it's a fantasy book".

---

## Section 5: Related work (17:15-20:00) [workbook section 6]

### Slide 18: Prior work on this dataset
On screen:
- Wan and McAuley, RecSys 2018: Goodreads "behavior chains": shelve, read, rate, recommend
- Model chainRec uses all four signals to predict the strongest one (recommend)
- Random hold-out (100K validation, 100K test); AUC and NDCG; baselines: popularity, BPR-MF, WRMF, logistic MF
- No modeling of interaction order

| | Popularity | BPR | Best |
|---|---|---|---|
| Wan and McAuley (AUC, "recommend") | 0.938 | 0.971 | 0.984 |
| Ours (pairwise accuracy, next shelf entry) | 0.501 | 0.880 | 0.898 |

**Say:**
Section 5, related work. We started with the paper that introduced this data: Wan and McAuley, RecSys 2018. They noticed Goodreads actions form a chain: you shelve a book, read it, rate it, then recommend it, and each step implies the earlier ones. That's exactly the funnel we saw in the EDA. Their model, chainRec, uses all four signals to predict the strongest one. They hold out random interactions, report AUC, and use popularity and BPR as baselines, like us. They don't model the order of interactions, which is the gap our project looks at.
They report AUC of 0.938 for popularity and 0.971 for BPR on Goodreads. Ours are 0.501 and 0.880. The ordering agrees, but the numbers don't, for four reasons. One, their AUC treats every unread book equally, so most comparisons are against obscure books that popularity beats easily; ours are drawn by popularity. Two, they hold out a random interaction, and we predict the most recent one. Three, they predict "recommend", and we predict any shelf entry. Four, they use the whole collection, about 11 times more data than our sample.
We think the first matters most, since popularity sampling pushes popularity to 50% by construction. That's Krichene and Rendle's point again: the evaluation protocol can move numbers more than the model does. So we compare directions, not raw numbers.

### Slide 19: How others model recency
On screen:
- Koren, KDD 2009: preferences drift over time (Netflix)
- FPMC, Rendle et al., WWW 2010: matrix factorization + learned transition from the previous item
- Fossil, He and McAuley, ICDM 2016: whole-history similarity + Markov chain on the last L items, with a learned per-user weight; same leave-last-two split; AUC; best on sparse data; L = 1-3 about equal
- SASRec, Kang and McAuley, ICDM 2018: self-attention; focuses on recent items on sparse data
- Course textbook: Personalized Machine Learning, Chapter 7

**Say:**
On the modeling side, [OPTIONAL] the idea that preferences drift over time goes back at least to Koren's 2009 Netflix work. FPMC, from the same group as BPR, adds a learned transition from the previous item to matrix factorization.
The closest to our design is Fossil, by He and McAuley. It combines a similarity term over your whole history with a short-term term over your last few items, and learns a weight per user to balance the two. It uses the same leave-last-two split and AUC we use. It helps most on sparse data, and using the last one, two or three items gives almost the same accuracy, so a short window captures most of the signal. That fits our five-book window working. Our same-author result also fits: that's exactly the "what follows what" pattern a Markov chain is built to learn.
[OPTIONAL] SASRec, by Kang and McAuley, uses self-attention, and found that on sparse datasets the attention focuses on the most recent items. Our data is very sparse, so that fits too. These models are all in chapter 7 of the course textbook.

### Slide 20: How our results compare [OPTIONAL: cut this slide if over time; the conclusion covers it]
On screen:
- Agrees: BPR far above popularity (Wan and McAuley); recent items add signal (FPMC, Fossil, SASRec); a short window is enough (Fossil)
- Differs: absolute numbers (protocol); our gain is moderate because we learn no transitions
- New here: where the gain comes from: long histories, continuing the same author, every genre; plus a model-free check that shows how much bulk shelving inflates the raw signal

**Say:**
To sum up the comparison. What agrees: personalization beats popularity, recent items carry extra signal, and a short window is enough. What differs: our absolute numbers, because of the protocol, and the size of the gain. Ours is moderate, 1.8 points, because our recency term doesn't learn transitions and those models do. What we add: a breakdown of where the gain comes from, and a check without any model that shows how much bulk shelving inflates the raw signal.

---

## Conclusion (20:00-21:00)

### Slide 21: Conclusion
On screen:
- H1 yes: BPR 88.0% vs Jaccard 75.7% vs popularity 50.1%
- H2 yes: +1.82 pp [1.67, 1.95], specific to recency (+1.80 over full history)
- H3 yes: +2.28 for 21+ books, about 0 below; +3.75 when continuing an author, +0.98 when switching genre; positive in every genre
- Limits: one seed, two candidates, a 100K-user sample, "to-read" counted as positive, bulk-shelving ties, per-user split
- Next: treat bulk-shelving bursts as sets or use time decay; predict only read books; add author/genre agreement as a feature; more seeds; full-catalog Recall@10; SASRec

**Say:**
To wrap up. H1: yes, personalization matters a lot, and learned embeddings beat the classic Jaccard similarity by 12 points. H2: yes, recent history helps, by 1.8 points, and it's specifically recency, not just an extra feature. H3: yes, the gain comes from readers with long histories, it's biggest when you keep reading the same author, and it shows up in every genre.
The main limitations are one training seed, two-candidate evaluation instead of full-catalog ranking, a sample of users, counting "to-read" as a positive, and bulk shelving, which makes the order inside a batch arbitrary.
If we kept going, first we'd treat a bulk-shelving batch as a set instead of a sequence, or weight books by time instead of using a hard window. We'd also try predicting only books marked read, add author and genre agreement as features, run more seeds, add a full-catalog evaluation, and compare against a real sequence model like SASRec. Thanks for watching.

---

## Backup: likely questions (not part of the talk)

- Why 5 recent books? Not tuned; it was a fixed design choice. Fossil found 1-3 items gave similar accuracy. Tuning k on validation is a next step.
- Why mean Jaccard rather than max? We report both; they're within 0.2 points (0.757 vs 0.756). Mean matches how our recent model averages over the five books.
- Why sample 100,000 users? BPR took about 23 minutes per fit on 20 million interactions with one thread. All 856,055 users would be about 10 times that. Sampling users keeps every sampled timeline complete. More threads would be faster, but results would be less reproducible.
- Why not report Recall@10? With two candidates every model's "top 10" contains both books. A full-catalog Recall@10 needs about 94K x 910K scores, which is feasible in batches and is our next evaluation step.
- Why count "to-read" shelving? It's the base of Wan and McAuley's behavior chain and doubles the data. Predicting only read books is a next step.
- Why does popularity score below 50% for 21+ users (0.492)? A guess, not tested: heavy readers have already shelved many popular books, so their next book tends to be less popular than a popularity-weighted comparison book.
- Why didn't the EDA predict the genre ranking? The EDA's "at least one day apart" measure removes bulk-shelving pairs on purpose; the model is evaluated on real, burst-ordered histories. Also, the genre intervals overlap a lot.
- Do the numbers reproduce? The pipeline uses a fixed seed and one thread. An earlier run on the course's Task 5 file reproduced exactly across two machines; only the timings differed.

