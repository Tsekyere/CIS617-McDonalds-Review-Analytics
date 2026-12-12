# What Customers Say About the Kansas City Main Street McDonald's: A Text Analytics Project

**Course:** CIS617 Text Analytics, Park University
**Author:** Thomas Sekyere
**Notebook:** [`CIS617_KC_McDonalds_Review_Analytics.ipynb`](CIS617_KC_McDonalds_Review_Analytics.ipynb) (Units 2–7 in one notebook; credentials, folder paths and the Place ID have been removed)

---

## 1. The Business

The business is the **McDonald's restaurant at 3255 Main St, Kansas City, MO 64111**, in Midtown near Home Depot. It is a quick-service restaurant from the McDonald's brand. It sells burgers (Big Mac), chicken nuggets, fries, breakfast (served until 10:30 a.m.), McCafé coffee and frappés, and desserts such as the McFlurry.

Customers can order in five ways:

- At the **front counter**
- At **self-service kiosks**
- At the **drive-thru**
- Through the **McDonald's mobile app**, with **curbside pickup**
- Through **delivery apps** such as DoorDash

The store was recently **remodeled**, and the new layout depends heavily on kiosks and the app. Many reviews react to this change.

**Business questions:**

1. Why are ratings so split between 5-star and 1-star reviews?
2. Which parts of the operation (kiosk, app, drive-thru, breakfast, staff) cause the most complaints?
3. What do happy customers praise, so the store can keep doing it?
4. Can a manager get trustworthy answers from the reviews without reading every one?

## 2. The Review Dataset

| Item | Value |
|---|---|
| Source | Google Maps reviews of the Main St location |
| Collected | October 30, 2026 (SerpAPI returned 5 reviews; the rest came from a saved Google Maps browser collection) |
| Total reviews | **210** |
| Written reviews (have text) | **104** (49.5%) |
| Rating-only reviews | 106 (50.5%) |
| Fields | pseudonymized review key, star rating (1–5), review text, relative date ("2 months ago"), exact date (5 reviews only), owner-response flag, Local Guide flag, word and character counts |
| Privacy | Reviewer names and profile links removed. Review IDs are pseudonymized. A reviewer's age and weight were removed during NER cleanup. |

**Limitations:** This is a convenience snapshot from a single store, not a random sample. Only 5 reviews have exact dates, so the project does not claim any month-by-month trends.

## 3. Executive Summary

Each step below covers what I did, what I found, and how the store can use it.

### Step 1: Descriptive statistics and bag of words (Unit 2)

![Rating distribution](images/01_rating_distribution.png)

- **Ratings are polarized.** The mean is **3.40** and the median is 4 (SD 1.65). Five-star reviews are the largest group (**86, 41.0%**), but one-star reviews are also common (**53, 25.2%**). Overall, 56.7% of reviews are high (4–5 stars), 32.9% are low (1–2 stars), and only 10.5% are middle.
- **Unhappy customers write more.** Low-rated written reviews have a median of **31 words**, compared with **8 words** for high-rated reviews (Spearman ρ = −0.405).
- **Owner responses** were captured for **34 of 210 reviews (16.2%)**. That includes 31 of the 69 low-rated reviews (44.9%) and **none of the 119 high-rated reviews**.

![Top words and phrases](images/02_top_words_phrases.png)

- Low-rated reviews often use *order, service, food, manager, customer service, main street, new building*. High-rated reviews use *good, great, friendly, fast, hot, brand new, friendly staff*.

**Meaning for the business:** The 3.4 average hides two different groups of customers. One group gets fast, friendly service. The other has a bad experience and writes about it in detail. Those long negative reviews are the best place to find specific problems. **Action:** keep answering complaints, and also start thanking 5-star reviewers. Right now no positive review gets a reply.

### Step 2: Named Entity Recognition (Unit 3)

![Entity groups by rating](images/03_entity_groups_by_rating.png)

- spaCy's standard model alone found only 133 mentions, and about **76%** were labelled correctly. For example, it tagged *McFlurry* as a PERSON, and it has no label for menu items. I added a **custom entity ruler** (132 spellings of 66 names, such as Big Mac, kiosk, drive-thru and mobile app). I also made manual corrections: 17 exclusions and 8 relabels. The final dataset has **236 mentions of 100 entities in 71 of 104 written reviews (68.3%)**.
- **Customers name operations more often than food:**

| Entity | Reviews | Avg. stars |
|---|---|---|
| Drive-thru | 9 | 3.2 |
| Self-service kiosk | 8 | 2.0 |
| Customer service | 7 | 1.6 |
| Restroom | 7 | 2.1 |
| Mobile app | 6 | 1.5 |
| Breakfast | 6 | 1.7 |

- **Dates and times** appear in 29% of low-rated reviews but only 2% of high-rated ones. Customers give wait times of **12–40 minutes**, and they mention the **10:30** breakfast cutoff.
- **Praise is personal.** Staff members **Erin, Luis, Mya, Marty and Riah** are named only in 5-star reviews.
- **Competitors:** Burger King, Texas Roadhouse, and the nearby **Broadway McDonald's**, which reviewers recommend for friendlier staff and faster curbside pickup.

**Meaning for the business:** NER turns "slow service" into specific things a manager can track: the kiosk, the app, the curbside pickup, and the 10:30 cutoff. **Action:** track the time from "order ready" to pickup, make the breakfast cutoff clear in the app, and recognize the employees customers praise by name.

### Step 3: Sentiment analysis with NLTK VADER (Unit 4)

![VADER distribution](images/04_vader_distribution.png)

- All 104 written reviews were scored: **49 positive (47.1%), 40 negative (38.5%), 15 neutral (14.4%)**. The mean compound score is +0.061, which looks neutral, but the histogram shows the scores pile up at both ends (SD 0.60).
- 18 reviews (17.3%) contain both positive and negative sentences. Long reviews are much more mixed than short ones (33% vs 2%).

**Meaning for the business:** Sentiment gives the store a fast way to flag the reviews that need attention. However, a single score per review can hide a complaint inside a polite review. **Action:** use sentence-level scores, and have a person read any 1-star review that the tool scores as positive.

### Step 4: Topic modeling with TF-IDF and LDA (Unit 5)

![Topics by cohort](images/07_topics_by_cohort.png)

| Review set | Themes (reviews) |
|---|---|
| All written (96 modeled) | Order handoff and service (29), Staff and kiosk ordering (37), Breakfast and wait times (30) |
| Most negative 30% (31 modeled, avg 1.53 stars) | Customer service and store changes (9), App and breakfast pickup (8), Missing or wrong bag items (5), Slow service and waits (9) |
| Most positive 30% (29 modeled) | Food consistency and staff (17), Drive-thru speed and meals (12) |

I tested two to five topics. I chose 3 topics for all reviews because that model had the highest coherence (NPMI 0.097). I chose 4 topics for the negative reviews because 4 separated missing items from delays.

**Meaning for the business:** Most of the problems happen at the **handoff between ordering and pickup**: missing items, waits, and app and breakfast orders. **Action:** add a bag check for pickup and drive-thru orders, and log missing items and remakes by ordering channel.

### Step 5: Summarization with TextRank and Pegasus (Unit 6)

- I summarized the 10 longest 5-star reviews and the 10 longest 1-star reviews with **TextRank** (extractive) and **Pegasus** (abstractive transformer).
- Pegasus sometimes kept useful details, such as a **35–40 minute curbside wait** and "hot food, pleasant cashier." It also **added details that were not in the reviews**. It placed the store in Memphis and West Palm Beach, and it missed an allergy compliment.
- For one-star reviews, the median summary was 14 words for TextRank and 34.5 words for Pegasus.

**Meaning for the business:** Summaries save a manager time, but generated text can be wrong. **Action:** use TextRank to skim reviews, and always read the original review for food-safety, allergy or refund issues.

### Step 6: Retrieval-Augmented Generation (RAG) (Unit 7)

The RAG tool converts every review into an embedding and retrieves the 5 reviews closest to a question. A small language model (1.5B parameters) then answers using only those reviews, with citations such as [28].

- **Without the reviews, the AI knew nothing about this store. With RAG, it quoted real customers.** Examples include "no human service whatsoever" [28], a kiosk payment terminal that fails so the customer has to start over [56], and a mobile breakfast order refused after 10:30 [61].
- **Search test (my extension):** Hybrid search scored best (precision@5 **0.60**) compared with dense search (0.50) and keyword search (0.52). No method won every topic.

![Search methods](images/08_rag_search_methods.png)

- **Where RAG breaks:** For "How many customers complain about waits?", RAG answered "The reviews don't say." The real count from pandas is **20 of 104**. At k = 5, the AI sees only about **28%** of the matching reviews.

![Recall curve](images/09_rag_recall_curve.png)

- No answer cited a review the model had not read. However, some answers put the right citation on the wrong claim. In one case the model missed a clear compliment of Luis in review [18].

**Meaning for the business:** RAG is good at answering "What do customers say about X?" with evidence the manager can check. It is bad at counting and at spotting trends. **Action:** use it as an internal tool only, with hybrid search, citations shown next to every claim, and a person checking anything about named employees or safety.

## 4. Text Analytics Combined with Numerical Analysis

I combined text analytics with the **star ratings**, which are numerical, non-text data, in three places.

**A. VADER sentiment compared with star ratings (Unit 4)**

![Sentiment vs stars](images/05_sentiment_vs_stars.png)

| Statistic | Result |
|---|---|
| Spearman ρ (stars vs compound) | **0.63** (95% CI 0.49–0.73, p < 0.001) |
| Kruskal-Wallis across star groups | H = 46.3, p < 0.001 |
| ROC AUC (separating 4–5 from 1–2 stars) | **0.91** |
| Label agreement / Cohen's kappa | 71.2% / 0.52 |
| Mean compound by stars | 1★ −0.32, 2★ −0.41, 3★ +0.21, 4★ +0.47, 5★ +0.50 |
| Opposite-direction reviews | 12 (9 one-star reviews scored positive) |

**B. Sentiment toward each named entity, combined with average stars (Units 3 and 4)**

![Entity sentiment](images/06_entity_sentiment.png)

Customer service is the most negative entity (−0.23, 1.6 stars). Mobile-app sentences sound neutral (+0.19), yet those reviews average only **1.5 stars**. The words are polite, but the stars show the customers were angry.

**C. The RAG manager brief (Unit 7): counts, stars, VADER and RAG in one table**

![Manager brief](images/10_rag_manager_brief.png)

| Theme | Reviews (of 104) | % low-star | Mean stars | Mean VADER |
|---|---|---|---|---|
| Staff and managers | 25 | 60% | 2.48 | +0.03 |
| Slow service and waits | 20 | 85% | 1.65 | −0.25 |
| Cleanliness and restrooms | 12 | 58% | 2.42 | −0.01 |
| Kiosk ordering | 7 | 71% | 2.14 | −0.20 |
| Mobile app and curbside | 6 | 83% | 1.50 | −0.49 |
| Breakfast | 6 | 83% | 1.67 | −0.06 |
| Missing or wrong items | 4 | 100% | 1.25 | −0.84 |

**Benefits for this McDonald's:**

1. **The stars show how much, and the text shows why.** Stars say 51 of 104 written reviews are 1–2 stars. Text analytics shows the reasons: broken kiosk terminals, no staff at the counter, the 10:30 cutoff, and app refunds.
2. **Each method catches the other's mistakes.** The stars caught VADER errors, such as a 1-star rant scored +0.91. VADER and topics cover the 104 written reviews, while the stars also cover the 106 reviews with no text.
3. **Better priorities.** Combining frequency (count), severity (stars) and tone (VADER) ranks the problems. Waits are the most frequent problem. Missing items and the app are the most severe.
4. **Trustworthy AI.** RAG answers came with counts from pandas next to them, so the manager is not misled when RAG cannot count.

## 5. Conclusion and Operational Steps

This McDonald's does not have a food problem. It has an **ordering-to-pickup problem** that came with the self-service remodel. Customers who get fast, friendly, personal service give 5 stars and name the staff. Customers who struggle with kiosks, the app, curbside pickup or the breakfast cutoff, and cannot find a person to help, give 1 star and write long reviews.

**Operational steps:**

1. **Put a staff host near the kiosks and front counter** at peak hours to help customers who "can't use an app or kiosk."
2. **Fix and monitor kiosk payment terminals.** Log every failed payment.
3. **Time the handoff.** Measure the minutes from "order ready" to pickup for curbside, drive-thru and app orders, by shift. Customers report waits of 12–40 minutes.
4. **Add a bag check** for fries, burgers, nuggets and sauces before orders are handed out.
5. **Make the 10:30 breakfast cutoff clear** in the app and at the drive-thru speaker, and set a clear refund rule for app orders.
6. **Improve restroom access and refills** in the new layout.
7. **Recognize staff named in praise** (Erin, Luis, Mya, Marty, Riah) and use their habits in training.
8. **Reply to positive reviews too**, not only complaints.
9. **Use the RAG tool internally** with hybrid search and quote checks. Keep counts and trends in pandas, and have a person review anything about employees, safety or allergies.
10. **Measure the results.** Collect new reviews with exact dates, and compare them with the store's wait and missing-item logs in 2–3 months.

**Limitations:** The data covers 104 written reviews from one store, and the sample is not random. The topic labels and the RAG answer key are my own judgments, and the RAG answers came from a small model on a single run. Reviews are customer reports, so they should be checked against the store's operating records.

## Repository Contents

| File | Description |
|---|---|
| `README.md` | This report |
| `CIS617_KC_McDonalds_Review_Analytics.ipynb` | Full Colab notebook, Units 2–7 (no API keys, Drive paths or Place ID) |
| `images/` | Charts exported from the notebook |

**Tools:** Python, pandas, matplotlib, spaCy, NLTK VADER, scikit-learn (CountVectorizer, TF-IDF, LDA), PyTextRank, Hugging Face Pegasus, sentence-transformers, and a small open LLM for RAG.
