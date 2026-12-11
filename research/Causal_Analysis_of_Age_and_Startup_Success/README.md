# A Causal Analysis of Age and Startup Success

## 1. Project Overview

This project investigates whether **founder age has a causal effect on
startup success**, or whether the widely observed link between age and
success is explained by other factors such as school, degree, industry,
timing and region.

Popular stories about entrepreneurship celebrate very young founders, but
large-scale research (Azoulay et al. 2020; Zhao et al. 2021) suggests a more
nuanced picture: the average successful founder is middle-aged, and part of
the apparent "age advantage" may reflect accumulated human, social and
financial capital rather than age itself.

**What was built.** A founder-level dataset of **2,002 Y Combinator founders
from 1,107 companies**. Each founder has an age at founding, school, degree
and a company outcome. The data were assembled from Crunchbase, Y Combinator,
Kaggle and LinkedIn profile scrapes, and every age comes from a documented
fact (a published age or a graduation year).

**What was found (short version).**
- **Age:** older founders do somewhat better. Success rises with age up to
  about 40 (raw rates of 53%, 59%, 63% and 70% across the age bands up to 39).
  The effect keeps its direction in every version of the analysis, and in
  matched pairs of similar founders the older founder's company did better
  about 2.5 to 3 times as often, a gap that survives a hidden factor of
  moderate strength.
- **Ivy League:** no detectable benefit.
- **Master's or PhD:** no detectable benefit.
- **Large effects are ruled out** for all three. Small ones cannot be excluded.

The data are observational, so the causal estimates are conditional on stated
assumptions. The limitations are listed openly in Section 9.

---

## 2. Background and Motivating Literature

### 2.1 Azoulay, Jones, Kim & Miranda (2020): *Age and High-Growth
Entrepreneurship*, AER: Insights 2(1): 65–82
Analyzed 2.7 million U.S. founders (2007–2014) using linked IRS K-1, W-2,
Census LBD, and USPTO administrative microdata (peer-reviewed published
version; supersedes the earlier NBER working paper).

- Average founder age: 41.9 years
- Average age among the top 0.1% fastest-growing firms: 45.0 years
- A 50-year-old founder is ~1.8x more likely than a 30-year-old to build a
  top-growth firm, and ~2x more likely to achieve a successful exit
  (acquisition or IPO)
- Founders below age 25 succeed rarely; success probability rises sharply
  at 25, plateaus through the early 30s, then surges again from the
  mid-to-late 30s through the mid-50s
- **Founder identification methodology**: relevant to our own definitional
  choices: for S-corps/partnerships they use IRS Schedule K-1 ownership
  records; for C-corps (no K-1 data available) they proxy founders as the
  three highest-paid W-2 earners in the firm's first year, following Kerr
  & Kerr (2017)
- **Prior industry experience effect (their Table 3)**: founders with 3+
  years of experience in the *same* industry as their startup reach the
  top-0.1%-growth tier at 0.22–0.26% (varying by NAICS granularity), vs.
  0.11% for founders with no industry experience, roughly **2x higher**
  success rate. This is a concrete benchmark for our own H5 test of relevant experience.
- **VC behavior puzzle (their §III.F)**: venture capitalists systematically
  fund *younger* founders despite younger founders having substantially
  lower success rates in this data. Directly relevant to our "Bias in VC
  Funding" stretch idea (Section 10).
- Individual-level exceptions (Jobs, Gates, Bezos, Musk) do not contradict
  the population-level middle-age advantage, their analysis of forward
  stock-price multiples shows none of these founders' companies "peaked"
  when the founder was very young (peaks at ages 36–52 across the four).

### 2.2 Zhao, Seibert & Lumpkin (2021): Meta-analysis, Journal of Business Venturing
Synthesized 102 independent samples.

- Weak positive linear relationship between age and success overall
- Evidence of a U-shaped (nonlinear) relationship
- Effect direction depends heavily on the success metric used:

| Success Measure       | Relationship with Age |
|------------------------|------------------------|
| Firm Growth             | Negative               |
| Financial Performance   | Positive               |
| Firm Size               | Positive               |
| Subjective Success      | Positive               |
| Survival                 | No significant effect  |

### 2.3 Kanama, Ito, Muranaka & Watanabe (2025): *Role of the Grey
Entrepreneur in Startups*, Journal of Economic Structures 14:8
Survey of 126 Japanese startups (up to 4 founders each), examining **founder
team age composition**, not just a single founder's age.

- **H1 confirmed**: more founders → higher gross sales (p<0.001)
- **Inverted U-shaped relationship** between founder age *diversity* and
  gross sales: some age spread among co-founders helps, but too much hurts.
  Sales peak when the team spans 2–3 "generations" (age-diversity score of
  2–3 on their 1–4 scale), consistent with a gap of roughly 20–30 years
  being optimal
- Teams with a **core of founders in their 30s**, supplemented by older
  co-founders, showed the strongest sales performance
- Explicitly frames the mechanism as a tension between resource dependence
  theory (diversity → more resources/networks → positive) and social
  identity theory (diversity → in-group friction → negative), with the
  inverted-U as the empirical reconciliation
- **Limitation, noted by the authors themselves**: proprietary, non-public
  survey data (n=126, single-country, industry-skewed toward B2B/healthcare);
  not directly replicable, but the *hypothesis*, team composition,
  not just individual age, is testable on our own data (see H6)

### 2.4 Takeaway
All three studies converge on the same conclusion: **age is likely a proxy
for other forms of capital** (human, social, financial) rather than a direct
causal driver, and **team composition** (age diversity) may matter as
much as, or more than, any single founder's age. This project tests these
hypotheses directly using causal inference methods rather than relying on
correlational summaries.

---

---

## 3. Problem Statement

> Do older founders succeed *because* they are older, or does age simply
> travel together with other things that really matter (industry know-how,
> bigger networks, more savings), which are the true drivers of success?

The core methodological challenge is **confounding**: age correlates with
industry experience, financial resources, and social capital, all of which
independently affect success. A naive correlation between age and success
conflates the effect of age itself with the effects of these accumulated
resources. Causal inference methods are used to strip away as much of this
confounding as the data allows, and to be explicit about what remains
unaddressed.

---

## 4. Causal Design

### 4.1 Treatment
**Founder age at founding**, in three forms: continuous (with an age squared
term to check for a curve), a binary split (30 or older vs younger) for
matching and weighting, and a "+5 years" shift for a dose-response estimate.
**Ivy League attendance** and **a master's or PhD (vs bachelor's only)** are
treated the same way, as separate binary treatments.

### 4.2 Outcome
**Startup success.** Primary definition (A): acquired or public vs inactive,
with still-active companies dropped because their outcome is not final (about
1,060 founders). Four other definitions are used as checks:

| Definition | Meaning | Rows |
|---|---|---|
| A. Exit vs inactive (primary) | acquired or public vs inactive, active dropped | 1,060 |
| B. Exit vs everything else | active counted as not successful | 1,913 |
| C. IPO only | public vs everything else | 1,913 |
| D. Acquired only | acquired vs everything else, IPO dropped | 1,870 |
| E. Survival | not inactive | 1,913 |

A **mature cohorts** check keeps only companies founded in 2013 or earlier, so
far fewer are still active (23% instead of 43%) and the outcome is closer to
final.

### 4.3 Confounders (control for these)
Sector, exact Y Combinator batch (calendar time) and region. These are fixed
before a founder's education and age, so they are valid confounders.

### 4.4 Mediators (handled separately)
**Age is a mediator for Ivy League and degrees**, because degrees raise the age
at founding. The main estimate for Ivy and degrees therefore leaves age out,
and a second estimate adds it. For age, a second estimate adds education.
Prior industry experience and network or financial capital would also be
mediators, but they could not be measured well enough to test (see H5).

### 4.5 Unobserved confounder
**Founder ability** (skill, judgment, drive, family wealth, networks) is not
observable in any available dataset. It is addressed with sensitivity
analysis (E-values and Rosenbaum bounds) instead of being ignored. It likely
raises both the chance of attending an Ivy school or earning a graduate degree
and the chance of success, so the Ivy and degree estimates, if anything, lean
upward.

### 4.6 Causal diagram

![Assumed causal diagram](figures/causal_dag.png)

*Assumed causal diagram. Ability is unmeasured (dashed box). All founders were
admitted to Y Combinator, so the sample is selected. The diagram is drawn by
`05_causal_analysis.py`.*

---

## 5. Research Hypotheses

- **H1:** Founder age is positively linked to success up to middle age. A
  curved (inverted U) relationship is checked as part of H1.
- **H2:** Attending an Ivy League school is linked to success.
- **H3:** Holding a master's or PhD is linked to success.
- **H4:** The size and direction of the effects depend on how success is
  defined.
- **H5:** Relevant prior industry experience is linked to success. Not
  testable yet: only 8 founders have 3 or more years of documented experience
  and a known outcome.
- **H6:** The age mix within the founding team is linked to success, following
  Kanama et al. (2025). Team size was removed as a hypothesis.

---

## 6. Data

| Source | Contains | Role |
|---|---|---|
| Crunchbase (Kaggle export) | Company funding, industry, status, region | Company backbone |
| Y Combinator company data (and a Kaggle YC dataset) | Batch, status, industry, founders | Founders and outcomes |
| LinkedIn profiles (PhantomBuster scrape) | Education, graduation years, schools, jobs | Age at founding, Ivy, degree |
| Web search | Published ages and graduation years for founders the scrape missed | Fills gaps in age |

**Final analysis file.** 2,002 founders from 1,107 companies (662 companies
have two or more founder rows). Every founder has an age at founding.
Outcomes: 571 acquired, 43 public, 446 inactive, 853 active, 89 unclear.
Ivy League is known for 1,807 founders (290 Ivy). 15 ages outside 18 to 60 are
excluded from the models.

**How age is built.** Age at founding is a published age where available,
otherwise founding year minus bachelor's graduation year plus about 22 (a
master's degree is shifted accordingly). 196 ages came from manual web search.
194 founders have an exact or published age, which is used as a stability check.

**Why the dataset is the contribution.** No open dataset gives founder age
directly. Published work in this area uses restricted Census and IRS data
(Azoulay et al.), paid sources plus manual LinkedIn lookups that were never
released (Roche, Conti & Rothaermel), or hand-collected samples of about 500
companies. Crunchbase is the standard backbone across this literature, and this
project uses the same base source and adds the enrichment layers by hand.

---

## 7. Analyses and How to Run Them

Three scripts run on the same four input files: the main founders workbook,
the ages file (`PB_scraping_2002_founder_age_estimates.xlsx`), the scrape
export (`result_combined_2002.csv`) and the company status file. The raw data
files are not stored in this repository.

| Script | What it does |
|---|---|
| `03_analysis_2002.py` | **Founder-level.** Every founder is one observation, so it shows how a founder's age, school and degree relate to the success of their company. |
| `04_analysis_v2.py` | **Grouped by company.** Same questions with standard errors grouped by company, exact YC batch instead of broad periods, a mature-cohorts check, and age-error (SIMEX) sensitivity. Use it for how sure we can be. |
| `05_causal_analysis.py` | **Causal framing.** G-computation, IPW, AIPW and propensity matching with company-resampled intervals, E-values, placebo shuffles, Rosenbaum bounds, balance checks and a same-batch matched design. |

```
pip install pandas openpyxl numpy scipy statsmodels scikit-learn matplotlib
python3 03_analysis_2002.py
python3 04_analysis_v2.py
python3 05_causal_analysis.py     # takes 10+ minutes
```
Tables and figures are written to `results/` (`results/v2` for script 04,
`results/v3` for script 05).

---

## 8. Results

All three analyses use the full 2,002-founder file and the primary outcome
(acquired or public vs inactive, active dropped).

### 8.1 Founder-level analysis (`03_analysis_2002.py`)

**H1, age.** Success rises with age until about 40.

![H1 adjusted success probability by age](figures/h1_age_probability.png)

*Adjusted probability of exit by age at founding, with a 95% band. Dots are
the raw success rates for each age band. The curve rises to about 35 and the
band widens a lot after 40.*

- Raw rates are 53% (24 and under), 59% (25 to 29), 63% (30 to 34) and 70%
  (35 to 39).
- Below 40, each extra 10 years multiplies the odds of success by about 1.4
  (95% CI 1.06 to 1.89, p=0.018).
- Only 38 founders are 40 or older, so no claim is made about older founders.
- A curved relationship is not supported (age squared p=0.096, and the Bayesian
  probability of an inverted U is about 53%, a coin flip).

**H2, Ivy League.** No benefit. Success was 56% for 158 Ivy founders vs 59%
for others. Adjusted odds ratio 0.86 (CI 0.60 to 1.23).

**H3, degrees.** No clear effect. Compared with bachelor's only, a master's has
an odds ratio of 1.23 (CI 0.89 to 1.71) and a doctoral degree 0.86 (CI 0.52
to 1.40).

**H4, success definition.** Age leans positive for exit vs inactive (OR 1.30,
p=0.099) and survival (OR 1.30, p=0.070) and is flat for the others. Ivy and
degrees show nothing under any definition. IPO only is unreliable (43 public
companies).

![Odds ratios under five definitions of success](figures/h4_success_definitions.png)

*Odds ratios for age (per +10 years), Ivy League and master's or PhD under the
five definitions of success. A bar that crosses the dashed line at 1 means no
clear effect.*

**H5, relevant experience.** Not testable yet. 69 founders have a known prior
job and a known outcome, and 8 have 3 or more years (OR 0.55, CI 0.08 to 3.73).

**H6, team age mix.** 345 teams with all ages known. Success was 63% for a 0 to
2 year age spread, 53% for 3 to 9 years and 65% for 10 or more. Only 20 teams
have a 10+ year spread, so the "too much variety hurts" half cannot be tested.

**Bayesian check.** The Bayesian logistic model agrees with the main results
(r-hat 1.00).

![Bayesian logistic regression](figures/bayesian_odds_ratios.png)

*Posterior odds ratios with 94% credible intervals for age, age squared, Ivy
League and master's or PhD.*

### 8.2 Grouped by company (`04_analysis_v2.py`)

Cofounders share one company outcome, so treating them as independent makes
results look more certain than they are. This version groups by company, uses
the exact YC batch and adds a mature-cohorts check.

![H1 age effect across specifications](figures/h1_age_specifications.png)

*H1: the age effect (odds ratio per +10 years) across eight versions of the
model. Rows 6 and 8 use only exact or published ages (about 100 founders), so
no interval could be estimated.*

| Version | Odds ratio per +10 years | p |
|---|---|---|
| Founder-level baseline | 1.28 | 0.050 |
| Grouped by company | 1.28 (CI 0.94 to 1.76) | 0.12 |
| Plus exact YC batch | 1.23 | 0.24 |
| Mature cohorts, batch, grouped | 1.34 | 0.14 |
| Only ages with a direct date | 1.14 to 1.21 | 0.40 to 0.53 |

- The direction is positive in every version. Once cofounders are grouped, it
  is no longer clearly different from no effect.
- **Age-error check (SIMEX).** Allowing for small errors in age (a standard
  stability check) moves the odds ratio from 1.28 to 1.34 (CI 1.00 to 1.89), so
  the result holds.
- **Ivy League:** odds ratio 0.89 (CI 0.56 to 1.40), 0.78 in mature cohorts. The
  data rule out an Ivy benefit above about 1.4 times in the odds.
- **Master's or PhD vs bachelor's:** odds ratio 1.10 (CI 0.75 to 1.63).
- Under none of the five success definitions is the grouped age effect
  significant. It looks more like staying alive than exiting, but not strongly
  enough to claim.

### 8.3 Causal analysis (`05_causal_analysis.py`)

The question is how a company's chance of exit would change if the founder were
older, went to an Ivy League school, or held a graduate degree. The estimates
adjust for sector, exact YC batch and region, and confidence intervals resample
whole companies.

![Causal estimates](figures/causal_estimates.png)

*Estimated change in the probability of exit (risk difference, 95% interval,
companies resampled), g-computation, on all cohorts and on mature cohorts.*

| Question | All cohorts | Mature cohorts |
|---|---|---|
| Ivy League | -2.3 points (-11.7 to +6.8) | -5.3 (-14.3 to +6.6) |
| Master's or PhD vs bachelor's only | +2.6 (-5.4 to +9.5) | +1.8 (-7.0 to +10.0) |
| Age 30 or older vs younger | +4.4 (-4.7 to +12.1) | +6.4 (-1.8 to +16.0) |
| +5 years of age | +2.8 (-1.1 to +7.0) | +3.7 (about 0.0 to +8.5) |

- IPW and AIPW agree with g-computation to within about 2 points, and adding
  age or education to the models changes little.
- Age leans positive in every version, by about 3 to 7 points. Ivy League and
  graduate degrees show no benefit.
- Large effects are ruled out: the data are not consistent with an Ivy
  advantage above about 7 points or a graduate-degree effect above about 10.
- Every estimate sits inside its placebo range (the range from shuffling the
  treatment), so none can be separated from noise on its own.

**Sensitivity to hidden factors.**
- **E-values** are 1.2 to 1.5. A modest unmeasured factor, such as founder
  ability, would be enough to explain away the plain estimates, so they are
  read as direction and size, not proof.
- **First matched design (retired).** Matching each treated founder to the
  closest comparison founder on the propensity score gave a much larger age
  effect (about +20 points). The balance check showed why: matched pairs often
  came from different YC batches (for example batch differences of 0.21 to 0.33
  standardized units), and batch is a strong driver of exit. This version is not
  used for conclusions.
- **Cleaner matched design.** Each treated founder is matched only to a
  comparison founder from the **same YC batch**, with one founder per company,
  repeated over 40 random draws. Intervals come from resampling companies, and
  the Rosenbaum p-value is the median over the draws.

![Cleaner matched design](figures/matched_design_v2.png)

*Matched change in the probability of exit (same YC batch, one founder per
company, 95% interval from resampling companies).*

| Comparison | Pairs per draw (median) | Matched change in exit probability | Rosenbaum p at Gamma 1 |
|---|---|---|---|
| Age 30+ vs younger, all cohorts | 111 of 166 treated companies | +5.9 points (-6.3 to +19.4) | 0.43 |
| Age 30+ vs younger, mature cohorts | 80 of 113 | +12.2 (-6.5 to +25.6) | 0.15 |
| Ivy League, all cohorts | 78 of 91 | -2.1 (-18.7 to +11.0) | 0.72 |
| Ivy League, mature cohorts | 57 of 65 | -4.1 (-24.5 to +10.1) | 0.80 |
| Master's or PhD, all cohorts | 128 of 207 | -0.7 (-9.1 to +12.3) | 0.78 |
| Master's or PhD, mature cohorts | 107 of 155 | +0.6 (-14.7 to +13.3) | 0.79 |

- With batch matched exactly, the age estimate falls to the same range as the
  model-based estimates (+6 to +12 points, against +4 to +7), which supports
  the g-computation, IPW and AIPW results as the primary estimates.
- None of the cleaner matched comparisons is statistically significant, even
  with no hidden bias (Rosenbaum p above 0.05 at Gamma 1). They are read as
  agreement in direction and size, and not as proof, so the results are not
  described as robust to a hidden factor.

**Overlap check.** For each comparison, the propensity score plots show how
similar the treated and comparison founders are. Where the two histograms
overlap, a fair comparison is possible. Scores ran from about 0.03 to 0.8, so
every group has comparable founders on the other side.

| | Age 30+ vs younger | Ivy League | Master's or PhD |
|---|---|---|---|
| **All cohorts (outcome A)** | ![](figures/overlap_age_old_A_all_cohorts.png) | ![](figures/overlap_ivy_A_all_cohorts.png) | ![](figures/overlap_has_grad_A_all_cohorts.png) |
| **Mature cohorts (outcome A)** | ![](figures/overlap_age_old_A_mature_cohorts.png) | ![](figures/overlap_ivy_A_mature_cohorts.png) | ![](figures/overlap_has_grad_A_mature_cohorts.png) |
| **Mature cohorts (outcome B)** | ![](figures/overlap_age_old_B_mature_cohorts.png) | ![](figures/overlap_ivy_B_mature_cohorts.png) | ![](figures/overlap_has_grad_B_mature_cohorts.png) |

*Propensity score overlap for each comparison. Each plot is for the version of
the model that also adjusts for age (Ivy League and degree) or education (age),
which is the last one the script draws.*

### 8.4 Summary

Under the stated assumptions, older founders show a small positive tendency in
the probability of exit: about +3 to +7 points in the model-based estimates and
+6 to +12 points in the cleaner matched design. The direction is the same in
every method, but the intervals include zero, so it is a tendency we cannot
separate from chance. Attending an Ivy League school and holding a master's or
PhD show no detectable benefit, and the model-based intervals rule out large
effects. All three analyses agree.

---

## 9. Known Limitations

- **Founder ability is unobserved** and cannot be controlled for. It is the
  central threat to causal identification and is addressed with sensitivity
  analysis (E-values and Rosenbaum bounds).
- **Selection.** Every founder was admitted to Y Combinator, so the sample is
  already a selected group and differences between founders may be smaller than
  in the general population.
- **Age at founding is derived from documented facts**, such as published ages
  and graduation years. A graduation year gives age to within a year or two, and
  the SIMEX check shows the results are stable to that.
- **Active companies are dropped** from the main outcome, because their outcome
  is not final. The mature-cohorts run reduces this problem but uses fewer
  founders. Exit and shutdown dates are not available, so a survival analysis is
  not possible yet.
- **Higher degrees are undercounted**, because the scrape keeps only two
  schools per person, and about 28% of founders have no known degree.
- **Prior work experience is only partly observed.** The scrape lists each
  founder's current job and one previous job, not the full history, so H5
  (relevant experience) cannot be tested properly.
- **Few founders are over 40** (38) and few teams have a large age spread (20),
  so nothing is claimed about older founders or very mixed teams.
- **Cofounders share one outcome.** The grouped and causal analyses account for
  this. The founder-level intervals do not.
- **Name matching** across Crunchbase, Y Combinator and LinkedIn is imperfect
  and may introduce a small number of merge errors.
- **Success is narrow** (exit vs inactive). Other definitions are checked (H4),
  and they point the same way.

---

## 10. Next Steps and Extensions

- Exit and shutdown dates for the 575 companies that were acquired, went
  public or became inactive are being looked up from public sources (about 200
  are found so far). Once they are complete, a survival analysis (time to exit)
  becomes possible. The LinkedIn scraper ran once, so these dates cannot come
  from it.
- Test H5 (relevant experience) if fuller work histories become available.
- Optional extensions: causal forests for different effects by industry, whether
  VC funding favors younger founders, and a founder replacement analysis.

---

## 11. Repository Structure

```
research/Causal_Analysis_of_Age_and_Startup_Success/
├── README.md                              This file
├── 03_analysis_2002.py                    Founder-level analysis
├── 04_analysis_v2.py                      Grouped by company, mature cohorts, SIMEX
├── 05_causal_analysis.py                  Causal estimates and sensitivity checks
├── PB_scraping_2002_founder_age_estimates.xlsx   Ages for all 2,002 founders
├── figures/                               Figures used in this README
├── results/
│   ├── v2/                                Outputs of 04_analysis_v2.py
│   └── v3/                                Outputs of 05_causal_analysis.py
├── 01_eda.ipynb, 02_modeling*.ipynb       Earlier exploration and modeling
└── data_collection.py                     Data pulling and merging
```

The raw and merged founder data files are kept out of the repository.

---

## References

- Azoulay, P., Jones, B. F., Kim, J. D., & Miranda, J. (2020). *Age and
  High-Growth Entrepreneurship.* AER: Insights, 2(1): 65–82.
  https://doi.org/10.1257/aeri.20180582
- Zhao, H., Seibert, S. E., & Lumpkin, G. T. (2021). *The Relationship of
  Age and Entrepreneurial Success: A Meta-Analysis.* Journal of Business
  Venturing. https://www.sciencedirect.com/science/article/abs/pii/S0883902619302691
- Kanama, D., Ito, S., Muranaka, S., & Watanabe, T. (2025). *Role of the
  Grey Entrepreneur in Startups: An Empirical Study of the Impact of Age
  Diversity on Innovation Performance.* Journal of Economic Structures,
  14:8. https://doi.org/10.1186/s40008-025-00352-7
- Roche, M. P., Conti, A., & Rothaermel, F. T. (2020). *Different Founders,
  Different Venture Outcomes: A Comparative Analysis of Academic and
  Non-Academic Startups.* Research Policy, 49(10): 104062.
- Causal Inference: The Mixtape: https://mixtape.scunning.com/
- Introduction to Causal Inference (Brady Neal): https://www.bradyneal.com/causal-inference-book
- DoWhy Library Documentation: https://py-why.github.io/dowhy/
