---
title: "A Causal Analysis of Founder Age and Startup Success"
author:
  - name: Giacinto Paolo (GP) Saggese
    department: "Department of Computer Science"
    organization: "University of Maryland, College Park"
    location: "College Park, MD, USA"
    email: "`gsaggese@umd.edu`{=typst}"
abstract: |
  Popular narratives celebrate the young startup founder, yet large-scale
  administrative and meta-analytic studies find that successful founders are
  typically middle-aged and that prior industry experience, which accumulates
  with age, is itself a strong predictor of success. This creates a specific
  identification problem that existing empirical work does not fully resolve:
  age is entangled with a set of pre-founding confounders (industry, market
  timing, region) that must be adjusted for, and with at least one
  post-founding mediator, prior industry experience, that must not be, if the
  goal is to estimate the total causal effect of age rather than a
  mediation-adjusted residual.
  <!-- -->
  This paper proposes a causal-inference framework for the founder-age
  question that makes this distinction explicit. We construct a causal
  directed acyclic graph (DAG) separating confounders from the mediator,
  formalize the total effect and the controlled direct effect as distinct
  estimands under the backdoor criterion, and develop an estimation procedure
  based on g-computation, inverse-probability weighting, augmented
  inverse-probability weighting and propensity-score matching, together with
  E-values and Rosenbaum bounds for the framework's central identification
  threat: unmeasured founder ability.
  <!-- -->
  We apply the framework to a new founder-level dataset of 2,002 Y Combinator
  founders from 1,107 companies, assembled from Crunchbase, Y Combinator,
  Kaggle and LinkedIn profile data, in which every age at founding is derived
  from a documented fact (a published age or a graduation year). Older
  founders show a small positive tendency in the probability of an exit
  (acquisition or IPO rather than shutdown), about 3 to 7 percentage points in
  the main estimates and 6 to 12 percentage points in a same-batch matched
  design. Every method points the same way, but the intervals include zero.
  Attending an Ivy League school and holding a master's or PhD show no
  detectable benefit, and the data rule out large effects for both. Prior
  industry experience was only partly observed, so the mediation comparison is
  left for future work. The results are consistent in direction with the
  large-scale literature, smaller in size, and statistically uncertain in this
  selected sample of mostly young founders.
keywords:
  - causal inference
  - founder age
  - startup success
  - propensity score matching
  - confounding
  - mediation analysis
  - entrepreneurship
bibliography: references.bib
---

# Introduction

Media coverage of entrepreneurship disproportionately features founders in
their twenties, and venture-funding culture has at times treated youth as a
proxy for disruptive potential. Large-scale evidence points the other way.
An analysis of 2.7 million U.S. firm founders finds an average founder age of
41.9 years, an average age of 45 among the top 0.1% of fastest-growing firms,
and a 50-year-old founder roughly 1.8 times more likely than a 30-year-old
founder to build a top-growth firm [@azoulay2018age]. A meta-analysis of 102
independent samples finds a weak positive, and possibly U-shaped, relationship
between founder age and success, with the sign and magnitude depending on
which success metric is used [@zhao2021age].

Both findings raise the same unresolved question: is age itself a cause of
startup success, or does it merely index other resources, chiefly prior
industry experience, that accumulate over a founder's career? The distinction
matters for policy (should age-based signals in hiring or funding decisions
be discounted) and for measurement (whether to condition on experience when
estimating an age effect), and the two studies above answer it differently in
practice. Azoulay et al. treat prior industry experience as a control
variable and report that age remains predictive after adding it
[@azoulay2018age]. Zhao et al. treat the overall age-success correlation as
likely proxying for age-correlated resources without further decomposition
[@zhao2021age]. Neither paper poses the question in the language of a causal
graph, so it is not stated explicitly that adding "prior industry
experience" as a control changes which causal quantity is being estimated
rather than simply refining the same estimate.

This paper argues that founder age plays two distinct causal roles relative to
startup success, and that conflating them is a specific, nameable
identification error. A set of pre-founding characteristics, industry,
market timing, geography, are common causes of both age at founding and
success; these are confounders and must be adjusted for to identify the causal
effect of age. Prior industry experience, by contrast, is plausibly caused by
age (older founders have had more career time in which to accumulate it) and
itself causes success; it is a mediator, not a confounder, and adjusting for
it answers a different question, the effect of age net of its experience
channel, rather than the total effect of age.

The framework rests on the following simplifying assumptions, developed
formally in Section III.

- **Binarized treatment.** Founder age is discretized into an "older" versus
  "younger" cohort at a threshold (30 years) for propensity-score methods,
  trading continuous dose-response information for tractability; a continuous
  "+5 years" extension is developed in Section V.
- **Conditional ignorability.** Treatment assignment (the age cohort) is taken
  to be as-good-as-random once the observed confounders are held fixed; this
  assumption is not directly testable and is the target of the
  sensitivity analysis in Section IV.
- **A correctly specified causal graph.** The classification of each variable
  as a confounder, a mediator, or unobserved is assumed rather than
  data-derived, consistent with standard practice in applied causal
  inference but itself a source of possible error, discussed in Section VIII.

The main contributions of this paper are:

- A causal DAG that separates pre-founding confounders from the mediator
  "prior industry experience" and an unmeasured confounder "founder ability,"
  and a formalization of the resulting total-effect and controlled-direct-
  effect estimands under Pearl's backdoor criterion [@pearl2009causality]
  (Section III).
- An estimation procedure for the total effect of founder age on startup
  success that cross-checks g-computation, inverse-probability weighting,
  augmented inverse-probability weighting and propensity-score matching, with
  intervals that resample whole companies, together with E-values, placebo
  tests and Rosenbaum bounds for unmeasured founder ability (Section IV).
- A new founder-level dataset of 2,002 Y Combinator founders with a documented
  age at founding for every founder (Section VI).
- An empirical application of the framework, which also asks the same causal
  question for two other founder characteristics, attending an Ivy League
  school and holding a graduate degree (Section VII).

The paper is organized as follows. Section II reviews related empirical and
methodological work. Section III formalizes the causal model. Section IV
develops the estimation and sensitivity-analysis framework. Section V covers
nonlinear and heterogeneous effects. Section VI describes the data, and
Section VII reports the results. Section VIII discusses limitations, and
Section IX concludes. Appendix A works a small illustrative example by hand.

# Related Work

**Large-scale administrative evidence.** The most comprehensive study of
founder age and growth outcomes uses U.S. Census administrative data covering
2.7 million firm founders between 2007 and 2014, and finds that founder age
is positively associated with the probability of building a high-growth firm
and with the probability of a successful exit, an association that survives
the inclusion of prior industry experience as a regression control
[@azoulay2018age]. This is associational evidence conditioned on observables
through linear regression; it does not formalize a causal graph, so it does
not distinguish, at the level of the identification strategy, between
"controlling for a confounder" and "controlling for a mediator" when
industry experience is added to the model. Section III formalizes exactly
this distinction for the same substantive question.

**Meta-analytic synthesis.** A meta-analysis of 102 independent samples finds
an overall weak positive, and possibly U-shaped, relationship between founder
age and entrepreneurial success, with the direction and magnitude of the
effect varying by which success metric, firm growth, financial performance,
firm size, subjective success, or survival, is used [@zhao2021age]. Because
meta-analysis aggregates published correlational estimates obtained under
heterogeneous designs and covariate sets, it characterizes the empirical
landscape without itself supplying a single causal identification strategy.
This paper is complementary: it applies one specific identification strategy
and checks how the result changes across several definitions of success.

**Founder team composition.** A survey of 126 Japanese startups finds an
inverted U-shaped relationship between the age diversity of the founding team
and gross sales, with the strongest performance for teams that combine a core
of founders in their thirties with older co-founders [@kanama2025grey]. The
data are proprietary and small, and the study is associational, but it
motivates looking at the age mix of a team and not only at one founder's age.

**Causal-graph and propensity-score methodology.** The propensity score, the
probability of treatment given observed covariates, was shown to be a
sufficient statistic for confounder adjustment under conditional
ignorability, enabling matching or stratification on a single scalar instead
of the full covariate vector [@rosenbaum1983propensity]. The backdoor
criterion formalizes which covariate sets validly identify a causal effect
from observational data, and explicitly excludes descendants of the
treatment, including mediators, from a valid adjustment set
[@pearl2009causality]; the companion methodology for isolating the portion of
an effect that operates through a specific mediator is developed in the
causal-mediation literature [@vanderweele2015explanation]. This methodology
is general and predates the founder-age question; this paper's contribution
is connecting it specifically to founder age and prior industry experience,
where the confounder/mediator distinction has direct empirical consequences
for how the existing literature's control variables should be interpreted.

# Problem Formulation

## Notation and Setup

We adopt the Neyman-Rubin potential-outcomes framework. For founder $i =
1, \dots, n$, let $\mathrm{Age}_i \in \mathbb{R}_{+}$ denote age at founding,
and let $T_i = \mathbb{1}[\mathrm{Age}_i \ge a^\star]$ denote a binarized
treatment indicator for an "older founder" cohort at threshold $a^\star$
($a^\star = 30$ in the application). Let $Y_i(1)$ and $Y_i(0)$ denote the
potential success outcomes under the older and younger cohort respectively,
with the observed outcome $Y_i = T_i Y_i(1) + (1 - T_i) Y_i(0)$. Table I
summarizes the notation.

: Notation used throughout Sections III-VII.

| Symbol | Meaning |
| :--- | :--- |
| $T_i \in \{0,1\}$ | Treatment: older ($\mathrm{Age}_i \ge a^\star$) vs. younger founder |
| $X_i \in \mathbb{R}^k$ | Confounders: sector, YC batch (founding time), region |
| $M_i$ | Mediator: prior industry experience at founding |
| $U_i$ | Unmeasured confounder: founder ability/motivation |
| $Y_i(t)$ | Potential success outcome under treatment $t \in \{0,1\}$ |
| $e(x) = P(T_i{=}1 \mid X_i{=}x)$ | Propensity score |
| $\tau_{\mathrm{ATT}}$ | Average treatment effect on the treated |

## Simplifying Assumptions

- **SUTVA.** A founder's potential outcomes do not depend on other founders'
  treatment status, and there is a single well-defined version of "older
  founder" for a given threshold $a^\star$. Co-founders of the same company
  share one outcome, so interaction effects between co-founders of different
  ages within the same team are not modeled, and uncertainty is computed by
  resampling whole companies (Section IV-E).
- **Binarized treatment.** Discretizing $\mathrm{Age}_i$ at $a^\star$
  simplifies estimation to standard binary-treatment machinery at the cost of
  the continuous dose-response information used in Section V.
- **Conditional ignorability.** $(Y_i(0), Y_i(1)) \perp T_i \mid X_i$, i.e.,
  conditional on the observed confounders $X_i$, treatment assignment is as
  good as random. This assumption fails if $U_i$ (unmeasured founder ability)
  affects both the age at which a founder starts a company and the
  probability of success; Section IV-D develops a sensitivity analysis for
  exactly this failure mode.
- **Positivity.** $0 < e(x) < 1$ for every $x$ in the support of $X$, so that
  comparable treated and control founders exist at every covariate value used
  for the comparison.
- **Correct confounder/mediator classification.** $X_i$ is assumed to consist
  only of causes that precede treatment, and $M_i$ is assumed to be caused by
  $T_i$ rather than a further confounder of $T_i$ and $Y_i$; Section VIII
  discusses the consequences of misclassifying this graph.

## Problem 1: Confounder-Mediator Identification

Figure 1 shows the causal DAG assumed throughout the paper. It also includes
two founder characteristics that are studied as separate treatments in
Section VII, attending an Ivy League school and holding a graduate degree.
Degrees raise the age at which a founder starts a company, so age is a
mediator for those two treatments, and the main estimate for them leaves age
out of the adjustment set.

![Assumed causal DAG relating the confounders (sector, YC batch, region), the
founder characteristics (Ivy League, degree, age, prior experience), the
outcome (startup success) and the unmeasured confounder, founder ability
(dashed box). All founders were admitted to Y Combinator, so the sample is
selected.](figures/causal_dag_data.png)

By the backdoor criterion, a covariate set $Z$ identifies the total causal
effect of $T$ on $Y$ if $Z$ blocks every path from $T$ to $Y$ that begins with
an arrow into $T$, and $Z$ contains no descendant of $T$
[@pearl2009causality]. Here $X$ satisfies both conditions: it blocks the
backdoor path $T \leftarrow X \to Y$, and it precedes $T$. The mediator $M$
does not: it is a descendant of $T$, so including it in the adjustment set
blocks part of the very causal pathway $T \to M \to Y$ that the total effect
is meant to capture. This gives two distinct, both well-defined, estimands:

$$
\tau_{\mathrm{total}} = \mathbb{E}[Y(1) - Y(0)] ,
$$

$$
\tau_{\mathrm{direct}}(m) = \mathbb{E}[Y(1, m) - Y(0, m)] ,
$$

where $\tau_{\mathrm{total}}$ is identified by adjusting for $X$ alone (the
target of Section IV), and $\tau_{\mathrm{direct}}(m)$, the controlled direct
effect holding prior industry experience fixed at level $m$, requires
adjusting for $X$ and $M$ jointly and additionally assumes no unmeasured
confounding of the $M$-$Y$ relationship [@vanderweele2015explanation]. When a
regression specification "controls for prior industry experience" without
this distinction, as is common in the applied literature (Section II), it
silently estimates $\tau_{\mathrm{direct}}$ rather than $\tau_{\mathrm{total}}$,
which is a different, and generally smaller in magnitude, quantity whenever
$M$ carries part of age's causal effect. This paper's estimation framework
(Section IV) targets $\tau_{\mathrm{total}}$. Estimating $\tau_{\mathrm{direct}}$
requires a reliable measure of prior experience, which our data provide for
only part of the sample (Section VI), so that comparison is left for future
work (Section IX).

## Problem 2: Average Treatment Effect Estimation

Given observational data $\{(T_i, X_i, Y_i)\}_{i=1}^n$ and under the
assumptions of Section III-B, the estimation problem is to compute a sample
estimate $\hat\tau_{\mathrm{ATT}}$ of the average treatment effect on the
treated,

$$
\tau_{\mathrm{ATT}} = \mathbb{E}[\, Y(1) - Y(0) \mid T = 1 \,],
$$

together with a diagnostic of how sensitive the estimate is to a violation of
conditional ignorability through the unmeasured confounder $U$. Because
outcomes are binary, effects are reported as risk differences, the change in
the probability of an exit, in percentage points. Section IV develops both.

# Causal Estimation Framework

## Propensity Score Estimation

We estimate $e(x) = P(T=1 \mid X=x)$ by logistic regression of $T_i$ on $X_i$
using only the confounder set identified in Section III-C (sector, exact YC
batch and region), excluding both the mediator $M_i$ and the outcome $Y_i$.
Rosenbaum and Rubin's central result justifies reducing the matching problem
to this scalar: if $(Y(0), Y(1)) \perp T \mid X$, then also $(Y(0), Y(1))
\perp T \mid e(X)$, so balancing the scalar propensity score is sufficient to
balance the full covariate vector in expectation [@rosenbaum1983propensity].

## Estimators

We report four estimators that use the same confounder set in different ways,
so that agreement among them (and with the same-batch matched design of Section IV-C) is evidence that a result is not an artifact of
one adjustment mechanism [@imbens2004nonparametric].

*G-computation* fits an outcome model (logistic regression of $Y$ on $T$ and
$X$) and averages the difference in predicted probabilities when every founder
is set to treated and then to untreated. *Inverse-probability weighting* (IPW)
reweights every observation by its estimated probability of the treatment it
received,

$$
\hat\tau_{\mathrm{IPW}} = \frac{1}{n} \sum_{i=1}^n
\left[ \frac{T_i Y_i}{\hat e(X_i)} - \frac{(1-T_i) Y_i}{1 - \hat e(X_i)}
\right] .
$$

*Augmented inverse-probability weighting* (AIPW) combines the two and remains
consistent if either the outcome model or the propensity model is correct
[@robins1994estimation]. *Propensity-score matching* pairs each treated founder
with the nearest untreated founder on the propensity score, within a caliper,
and averages the outcome differences,

$$
\hat\tau_{\mathrm{ATT}} = \frac{1}{n_1} \sum_{i : T_i = 1}
\big[\, Y_i - Y_{j(i)} \,\big] ,
$$

where $n_1$ is the number of matched treated founders. Founders without a
comparable match are excluded rather than compared, which prevents the
estimator from extrapolating to covariate combinations that do not occur in
both groups. Stratification on the propensity score, proposed as a further
cross-check in an earlier version of this framework, was not used, because
the four estimators above already span the main design choices.

## Matched Design Within the Same Batch

Matching on the propensity score alone can pair founders from different Y
Combinator batches, and batch (calendar time) is a strong driver of exit. A
balance check on our first matched analysis showed exactly this, with
standardized differences of 0.21 to 0.33 on some batch indicators, and that
version gave an age effect (about +20 percentage points) far larger than the
other estimators. We therefore use a second matched design that is the one
reported as the matching result. It matches each treated founder only to a
comparison founder from the same batch, uses one founder per company, and
repeats the matching over 40 random draws. The first matched design is not
used for conclusions.

## Sensitivity Analysis for Unmeasured Confounding

Conditional ignorability (Section III-B) cannot be tested directly because
$U_i$, founder ability, is unobserved. We use three tools.

*E-values* [@vanderweele2017evalue] give the minimum strength of association, on the risk-ratio scale,
that an unmeasured confounder would need with both the treatment and the
outcome to explain away an estimate. *Placebo tests* shuffle the treatment
across founders and refit, which gives the range of estimates that arise by
chance. *Rosenbaum bounds* ask how large a violation would have to be to
overturn a matched result [@rosenbaum2002observational]. For each matched
pair, suppose the unmeasured confounder can change the odds of treatment by at
most a factor $\Gamma \ge 1$ between the two matched founders. The framework
gives bounds on the matched-pair test statistic as a function of $\Gamma$, and
the largest $\Gamma$ at which the worst-case p-value stays below 0.05 is
reported as a summary statistic: the larger it is, the more implausibly large
an unmeasured confounder would have to be to explain away the estimate.

## Uncertainty

Co-founders of the same company share one outcome, so treating founders as
independent makes estimates look more certain than they are. All confidence
intervals for the g-computation, IPW and AIPW estimates resample whole
companies. The matched estimates are reported as point estimates in the first
design, because resampling does not give valid intervals for nearest-neighbor
matching, and with company-level resampling in the same-batch design.

# Nonlinear and Heterogeneous Age Effects

## Quadratic Age Effect, Dose-Response and the Controlled Direct Effect

The binarized treatment of Sections III-IV discards information about the
shape of the age-success relationship, in particular the possible U-shaped
pattern reported by Zhao et al. [@zhao2021age]. As a continuous-treatment
complement, we consider the regression-adjustment specification

$$
\mathrm{logit}\, P(Y_i = 1) = \beta_0 + \beta_1 \mathrm{Age}_i + \beta_2
\mathrm{Age}_i^2 + \gamma^\top X_i ,
$$

whose peak (or trough) occurs at $\mathrm{Age}^\star = -\beta_1 / (2
\beta_2)$. We also report a dose-response estimate, the change in the
probability of exit for a 5-year increase in age, from g-computation.

The central diagnostic proposed for the mediation question compares the age
coefficient with and without $M_i$ in the model. A coefficient that shrinks
substantially once $M_i$ is added indicates that the total effect of age
operates largely through the experience channel, while a coefficient that is
stable indicates an independent, "life stage" component. This comparison needs
a reliable measure of prior experience for most founders, which our data do not
have (Section VI), so it is not reported here.

## Heterogeneity via Causal Forests

It is a plausible, untested hypothesis that the age effect differs by
industry, with faster-moving sectors such as SaaS placing less weight on
accumulated domain expertise than slower, capital- or regulation-intensive
sectors such as biotech or hardware. A causal forest estimates a conditional
average treatment effect function directly,

$$
\hat\tau(x) = \widehat{\mathbb{E}}[\, Y(1) - Y(0) \mid X = x \,] ,
$$

as an ensemble of trees trained to split on covariates that maximize
heterogeneity in the estimated treatment effect rather than in the outcome
directly [@wager2018causalforests]. This extension is proposed but not carried
out here. With about 1,000 founders and an average effect that is already
uncertain, heterogeneity by sector would be estimated too noisily to interpret,
so we leave it for a larger sample.

# Data

## Sources and Construction

No open dataset gives founder age. The large administrative study uses
restricted Census and IRS records [@azoulay2018age], the Japanese team-age
survey of 126 startups is not shared [@kanama2025grey], and the closest
Crunchbase-based study of 1,723 biomedical startups has no public release
[@roche2020founders]. We therefore built the dataset in four steps.

1. **Company merge.** Crunchbase (about 54,300 companies) and Y Combinator
   (about 5,000 companies) were matched by normalized company name: 765 exact
   matches plus 240 fuzzy matches at a similarity score of 90 or higher, which
   gives 1,005 matched companies. Y Combinator adds founder names and the batch,
   and Crunchbase adds funding and region. Each source reports status in its own
   words, so statuses were mapped to one success field.
2. **Founder names.** Of 964 matched companies with a founder field, 251 were
   blank in the raw file. We looked for the founders company by company on the
   web and spot checked a sample against independent sources. The lists were
   then reshaped to one row per founder (1,738 rows).
3. **LinkedIn profiles.** A profile finder, run through the research group's
   PhantomBuster account, returned a candidate URL for each of the 1,738 rows.
   We removed 238 rows where no source confirmed the match, where the person was
   not a founder, or where no profile existed, which left 1,500 verified
   matches. Most were checked a second time against the live profile name. A
   profile scraper then collected education, graduation years and jobs. Because
   the matches were checked by source note and not by auditing every row, a
   small number of mismatches could remain.
4. **Added companies.** A Kaggle snapshot of 1,000 Y Combinator companies added
   376 companies from the 2012 to 2021 batches (the 2022 batch is too recent
   for outcomes), and about 550 more founders went through the same scrape. The
   Kaggle file lists only surviving companies and carries no age or education,
   so we used it only for founder names and links, and we checked every
   company's status ourselves (Section VI-C).

The final file has **2,002 founders from 1,107 companies**, of which 662
companies have two or more founder rows. Team size and founder count exist only
for companies matched to Y Combinator, so they are not used as confounders. The
raw files are not redistributed.

## Age at Founding

Age at founding is a published age where one is available, and otherwise the
founding year minus the bachelor's graduation year plus about 22 (a master's
degree shifts the calculation accordingly). Of the 2,002 ages, 196 come from
manual web search, 194 are exact or published ages, and 503 are marked low
confidence because they rest on an inferred graduation year. Fifteen ages outside 18
to 60 are excluded from the models. Because a graduation year fixes age only to
within a year or two, we check stability with a simulation-extrapolation
(SIMEX) analysis that adds measurement error to age [@cook1994simex].

## Outcomes

Outcomes come from each company's current status, which we checked company by
company with web searches and news and not from the Y Combinator directory
badge, because the badge was wrong for several companies (it showed active for
firms that had shut down or been acquired). Counts: 571 companies acquired, 43 public, 446
inactive, 853 active and 89 unclear. The primary outcome (A) is exit
(acquired or public) versus inactive, with still-active companies dropped
because their outcome is not final, which leaves 1,060 founders with an exit
rate of 57.9%. Four other definitions are used as checks (Table II).

: Definitions of startup success.

| Definition | Meaning | Founders | Success rate |
| :--- | :--- | ---: | ---: |
| A. Exit vs inactive (primary) | acquired or public vs inactive, active dropped | 1,060 | 57.9% |
| B. Exit vs everything else | active counted as not successful | 1,913 | 32.1% |
| C. IPO only | public vs everything else | 1,913 | 2.2% |
| D. Acquired only | acquired vs everything else, IPO dropped | 1,870 | 30.5% |
| E. Survival | not inactive | 1,913 | 76.7% |

A **mature cohorts** check keeps only companies founded in 2013 or earlier, so
that far fewer are still active (23% instead of 43%) and the outcome is closer
to final.

## Treatments and Covariates

Treatments are age 30 or older versus younger, a 5-year increase in age,
attending an Ivy League school (known for 1,807 founders, 290 of them Ivy), and
holding a master's or PhD versus a bachelor's degree only. Confounders are the
sector (seven groups), the exact Y Combinator batch (38 batches) and the
region (US, non-US, unknown). Prior industry experience is visible for only
538 founders, those with a documented job that began before the company, and the
scrape lists only a founder's current job and one previous job, so it is a lower
bound. Only 69 founders have both a known prior job and a known outcome, and 8 of
them have three or more documented years of relevant experience, so experience
cannot be used as a mediator in this sample. Higher
degrees are also undercounted, because the scrape keeps only two schools per
person.

# Results

All results use the primary outcome (A) unless stated, and effects are changes
in the probability of exit in percentage points.

## Founder-Level Analysis

Success rises with age until about 40, with raw exit rates of 53% (24 and
under), 59% (25 to 29), 63% (30 to 34) and 70% (35 to 39). Below 40, each
extra 10 years multiplies the odds of success by about 1.4 (95% CI 1.06 to
1.89, p = 0.018). Only 38 founders are 40 or older, so no claim is made about
older founders, and a curved relationship is not supported (age squared p =
0.096; the Bayesian probability of an inverted U is about 53%).

![Adjusted probability of exit by age at founding, with a 95% band. Dots are
the raw success rates for each age band.](figures/h1_age_probability.png)

Ivy League attendance shows no benefit: success was 56% for 158 Ivy founders
and 59% for the rest, with an adjusted odds ratio of 0.86 (CI 0.60 to 1.23).
Compared with a bachelor's degree only, a master's has an odds ratio of 1.23
(CI 0.89 to 1.71) and a doctoral degree 0.86 (CI 0.52 to 1.40). The answer
depends somewhat on how success is defined: the age effect leans positive for
exit versus inactive (odds ratio 1.30, p = 0.099) and for survival (1.30, p =
0.070) and is flat for the other definitions, in line with the meta-analytic
finding that the direction depends on the success measure [@zhao2021age].
Ivy League and degrees show nothing under any definition, and the IPO-only
definition is unreliable with only 43 public companies.

## Grouped by Company

Grouping by company and using the exact batch changes how sure we can be,
though not the direction (Table III).

: Age effect (odds ratio per +10 years) across specifications.

| Version | Odds ratio | p |
| :--- | ---: | ---: |
| Founder-level baseline | 1.28 | 0.050 |
| Grouped by company | 1.28 (CI 0.94 to 1.76) | 0.12 |
| Plus exact YC batch | 1.23 | 0.24 |
| Mature cohorts, batch, grouped | 1.34 | 0.14 |
| Only ages with a direct date | 1.14 to 1.21 | 0.40 to 0.53 |

Allowing for small errors in age (SIMEX) moves the odds ratio from 1.28 to 1.34
(CI 1.00 to 1.89), so the result is stable to that check. For Ivy League the
odds ratio is 0.89 (CI 0.56 to 1.40), and 0.78 in the mature cohorts. For a
master's or PhD it is 1.10 (CI 0.75 to 1.63).

## Causal Estimates

Table IV reports the causal estimates of Section IV, with company-resampled
95% intervals for g-computation.

: Estimated change in the probability of exit (percentage points).

| Question | Cohorts | G-computation (95% CI) | IPW | AIPW |
| :--- | :--- | :--- | ---: | ---: |
| Age 30+ vs younger | All | +4.4 (-4.7 to +12.1) | +6.4 | +6.2 |
| | Mature | +6.4 (-1.8 to +16.0) | +6.8 | +6.5 |
| +5 years of age | All | +2.8 (-2.0 to +6.7) | | |
| | Mature | +3.7 (-0.2 to +8.1) | | |
| Ivy League | All | -2.3 (-11.7 to +6.8) | -3.8 | -3.7 |
| | Mature | -5.3 (-14.3 to +6.6) | -5.7 | -5.3 |
| Master's or PhD | All | +2.6 (-5.4 to +9.5) | +3.0 | +2.8 |
| | Mature | +1.8 (-7.0 to +10.0) | +2.2 | +1.9 |

![Estimated change in the probability of exit (risk difference, 95%
interval, companies resampled) for every specification, in all cohorts and in
mature cohorts.](figures/causal_estimates.png)

The three model-based estimators agree to within about 2 points, and adding
age to the Ivy League and degree models, or education to the age model,
changes little (for age, +3.4 in all cohorts and +4.0 in mature cohorts when
education is added). Age leans positive in every version, by about 3 to 7
points. Ivy League and graduate degrees show no benefit, and the data are not
consistent with an Ivy advantage above about 7 points or a graduate-degree
effect above about 10. Every estimate sits inside its placebo range, so none
can be separated from noise on its own. Propensity scores ran from about 0.03
to 0.9, and every treated group has comparable founders on the other side.

## Matched Design and Sensitivity

The same-batch matched design (Section IV-C) gives the estimates in Table V. It
brings the age effect back into the range of the model-based estimates, so the
earlier +20 point result is attributed to pairing across batches and is not
used.

: Same-batch matched design (one founder per company, 40 draws).

| Comparison | Pairs per draw (median) | Matched change (95% CI) | Rosenbaum p at $\Gamma = 1$ |
| :--- | :--- | :--- | ---: |
| Age 30+, all cohorts | 111 of 166 treated companies | +5.9 (-6.3 to +19.4) | 0.43 |
| Age 30+, mature cohorts | 80 of 113 | +12.2 (-6.5 to +25.6) | 0.15 |
| Ivy League, all cohorts | 78 of 91 | -2.1 (-18.7 to +11.0) | 0.72 |
| Ivy League, mature cohorts | 57 of 65 | -4.1 (-24.5 to +10.1) | 0.80 |
| Master's or PhD, all cohorts | 128 of 207 | -0.7 (-9.1 to +12.3) | 0.78 |
| Master's or PhD, mature cohorts | 107 of 155 | +0.6 (-14.7 to +13.3) | 0.79 |

![Same-batch matched estimates of the change in the probability of exit, with
95% intervals from resampling companies.](figures/matched_design_v2.png)

None of the matched comparisons is statistically significant, even with no
hidden bias, so we do not claim that the results are robust to an unmeasured
confounder. The E-values are 1.2 to 1.5, which means that a modest unmeasured
factor, such as founder ability, would be enough to explain away the plain
estimates. We therefore read the results as agreement in direction and size
across several estimators, and not as proof of a causal effect.

## Summary

Under the stated assumptions, older founders show a small positive tendency in
the probability of exit, about 3 to 7 percentage points in the model-based
estimates and 6 to 12 in the matched design. The direction is the same in every
method, but the intervals include zero, so it is a tendency that we cannot
separate from chance. Attending an Ivy League school and holding a master's or
PhD show no detectable benefit, and large effects are ruled out for both.
Credentials matter less than age in this sample, which fits the view that age
indexes accumulated capital more than it acts alone, although our data cannot
test the experience channel directly.

# Discussion and Limitations

**Comparison with the literature.** The direction of the age result matches
the large administrative study [@azoulay2018age] and the meta-analysis
[@zhao2021age], but the size is smaller and uncertain. Part of the reason is
scale and selection: that study covers 2.7 million founders with an average age
of about 42, while our sample has about 1,000 founders with a known outcome,
all admitted to Y Combinator, and only 38 over 40. The part of the age curve
where the large study sees its biggest gains is barely present in our data.

**Unmeasured founder ability.** The framework's central identification threat
is the unmeasured confounder $U$ in Figure 1: founders with greater
underlying ability, risk tolerance, or access to informal capital may both
choose to found companies at systematically different ages, attend certain
schools, and be more likely to succeed regardless of age. Conditional
ignorability given $X$ rules this out by assumption; the E-values and
Rosenbaum bounds quantify, but do not eliminate, this risk. Ability likely
raises both the chance of an Ivy school or graduate degree and the chance of
success, so those two estimates, if anything, lean upward.

**Selection.** Every founder was admitted to Y Combinator, so the sample is a
selected group and differences between founders may be smaller than in the
general population. Crunchbase- and Y-Combinator-style datasets also
under-represent startups that failed quietly, which no propensity-score
adjustment corrects.

**Outcome definition.** The primary outcome drops companies that are still
active, because their outcome is not final. The mature-cohorts run reduces this
problem but uses fewer founders, and exit dates are not available, so a
survival analysis is not yet possible. The estimand also depends on how success
is measured, and an estimate for one outcome should not be applied to another
without re-estimation.

**Measurement.** Age is derived from documented facts, and a graduation year
gives age to within a year or two, which the SIMEX check shows the results
tolerate. Higher degrees are undercounted because the scrape keeps two schools
per person, and roughly 30% of founders have no known degree. Companies added from the Kaggle file are mostly
checked only by news or the company's site, with a second check still pending for
the least certain ones, and a shutdown that we missed would be counted as a
surviving company in the broader outcome definitions. Name matching across
Crunchbase, Y Combinator and LinkedIn is imperfect and may create a small number
of merge errors.

**Prior experience and the mediation question.** Prior industry experience is
observed only partly, because the scrape lists only a founder's current job and
one previous job. The comparison of the age effect with and without experience,
which the framework treats as its central diagnostic, therefore cannot be
carried out reliably, and the framework's claim that experience is a mediator
rather than a confounder is assumed and not tested.

**Confounder-mediator misspecification.** The identification result in
Section III-C depends on the DAG in Figure 1 being correctly specified. If
prior industry experience in fact also has a direct confounding path into age
at founding, then $M$ is not a pure mediator and the total-effect estimand
would need to be revised; distinguishing these cases from observational data
alone is difficult and is not attempted here.

**Discretizing a continuous treatment.** Binarizing age at 30 discards
dose-response information. The "+5 years" estimate and the quadratic
specification address this in part, and the choice of threshold is not derived
from the data.

**Team composition.** We do not analyze the age mix of the founding team. Among
345 teams with all ages known, only 20 have an age spread of ten years or more,
so the hypothesis that too much variety hurts cannot be tested. In a descriptive
check, success was 63% for teams with a spread of 0 to 2 years, 53% for 3 to 9
years and 65% for 10 or more years, with only the middle group borderline lower
(odds ratio 0.62, p = 0.052).

# Conclusion and Future Work

This paper proposed a causal-inference framework for the founder-age question
that makes explicit a distinction the existing literature applies
inconsistently: prior industry experience is a mediator of age's effect on
startup success, not a confounder, and adjusting for it estimates a controlled
direct effect rather than the total causal effect of age. We formalized both
estimands under the backdoor criterion, estimated the total effect on a new
dataset of 2,002 Y Combinator founders with several estimators and with
company-level uncertainty, and assessed sensitivity to unmeasured founder
ability. Older founders show a small positive tendency in the probability of an
exit that is consistent across methods but statistically uncertain, and
neither an Ivy League education nor a graduate degree shows a detectable
benefit.

The most immediate next steps are:

1. Collect full work histories for the founders, so that prior industry
   experience can be measured for most of the sample, and carry out the
   mediation comparison of Section V-A and test whether relevant experience
   predicts success.
2. Collect exit and shutdown dates from public sources, and extend the outcome
   model from a binary success indicator to a time-to-exit survival
   specification, to test whether age affects not only whether a startup
   succeeds but how quickly.
3. Enlarge the sample of older founders, for example with non-YC startups, so
   that the part of the age curve above 40 can be studied.
4. Estimate the causal-forest heterogeneity model of Section V-B once the
   sample is large enough to support it.
5. Investigate instrumental-variable designs [@angrist1996identification],
   using macroeconomic shocks (e.g., recessions or technology booms) at the
   time of founding as a candidate instrument for age cohort, to partially
   address the unmeasured-ability threat, while explicitly testing the
   exclusion restriction this requires.
6. Analyze the age mix within founding teams, following [@kanama2025grey], once
   enough teams with a large age spread are available.

# Appendix A: Illustrative Worked Example {-}

To make the matching estimator of Section IV concrete, this appendix works a
small, hand-computed example on a synthetic dataset of eleven founders. It is
intended purely to illustrate the matching mechanism, not as an empirical
finding about real founders.

## Setup

Table VI lists five treated founders (age at or above the threshold
$a^\star$) and six control founders (below the threshold), each with an
illustrative propensity score $\hat e(X_i)$, computed from a single binary
confounder, prior industry experience, standing in for the fuller confounder
set $X$ of Table I, and an illustrative binary success outcome $Y_i$.

: Toy example: eleven treated and control founders with illustrative propensity
scores and outcomes. Matches are nearest-neighbor pairs within a caliper of
0.10; $C_6$ falls outside common support and is discarded.

| Founder | Group | $\hat e(X)$ | Match | $Y$ |
| :--- | :--- | ---: | :--- | ---: |
| $T_1$ | Treated | 0.82 | $C_1$ | 1 |
| $T_2$ | Treated | 0.71 | $C_2$ | 1 |
| $T_3$ | Treated | 0.55 | $C_3$ | 0 |
| $T_4$ | Treated | 0.65 | $C_4$ | 1 |
| $T_5$ | Treated | 0.40 | $C_5$ | 0 |
| $C_1$ | Control | 0.79 | $T_1$ | 1 |
| $C_2$ | Control | 0.68 | $T_2$ | 0 |
| $C_3$ | Control | 0.52 | $T_3$ | 0 |
| $C_4$ | Control | 0.62 | $T_4$ | 1 |
| $C_5$ | Control | 0.35 | $T_5$ | 0 |
| $C_6$ | Control | 0.15 | none | 0 |

## Matching and the ATT

Nearest-neighbor matching pairs each treated founder with the control founder
of closest propensity score: $T_1$-$C_1$, $T_2$-$C_2$, $T_4$-$C_4$,
$T_3$-$C_3$, and $T_5$-$C_5$, each within the 0.10 caliper. $C_6$, at $\hat
e = 0.15$, is not the nearest match for any treated founder and is discarded
as outside common support, i.e., there is no comparably "old-looking" treated
founder to compare it against. The treated group's mean outcome is
$3/5 = 0.60$; the matched-control group's mean outcome is $2/5 = 0.40$,
giving

$$
\hat\tau_{\mathrm{ATT}} = 0.60 - 0.40 = 0.20 .
$$

By contrast, the naive, unadjusted comparison of all five treated founders
against all six control founders (including $C_6$) gives a control mean of
$2/6 = 0.333$ and a naive difference of $0.60 - 0.333 = 0.267$. Figure 5
plots both estimates. The gap between them, 26.7 versus 20 percentage points,
illustrates the mechanism by which failing to restrict the comparison to
propensity-matched founders inflates the apparent age effect: $C_6$ pulls the
naive control mean down not because it is a valid counterfactual for any
treated founder, but because it is systematically less experienced than every
treated founder in the sample.

![Toy-example naive versus propensity-score-matched (ATT) estimate of the
age effect on the eleven-founder illustrative dataset of Table
VI.](figures/toy_example_att.png)

The specific shrinkage from 26.7 to 20 percentage points is a property of the
illustrative numbers chosen for Table VI, not an empirical estimate of the true
founder-age effect. With five matched pairs, a Rosenbaum-bounds analysis would
not have meaningful power, so none is computed here.
