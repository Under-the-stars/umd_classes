# %% [markdown]
# # 05 - Causal analysis (potential outcomes), with the assumptions stated
# Question: what would happen to a founder's company if the founder had a different age, school or degree?
# Treatments: H1 age (older vs younger, and +5 years), H2 Ivy League, H3 master's/PhD vs bachelor's only, H5 3+ years of relevant experience.
# Outcome: exit (acquired/public) vs inactive; checked on mature cohorts and on "exit vs everything else".
#
# DISCLAIMER: the data are observational. A causal reading needs "no unmeasured confounding" (founder ability, wealth, networks and
# similar are NOT measured) and the sample is selected (every founder was admitted to Y Combinator). The estimates are therefore
# conditional causal estimates under stated assumptions, and the E-values and placebo checks below show how fragile they are.
#
# Estimators: g-computation (outcome model), IPW and AIPW (propensity weighting), 1:1 propensity matching (ATT, point estimate).
# Hidden-bias checks: E-values (all estimators) and Rosenbaum bounds (matched pairs, including a same-batch one-founder-per-company design).
# Confidence intervals come from resampling whole COMPANIES (cofounders share an outcome).
#
# Same four input files as 03/04. pip install pandas openpyxl numpy scipy statsmodels scikit-learn matplotlib

# %% 0. Setup
import os, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
if os.environ.get("SMOKE"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")
DATA = Path(os.environ.get("DATA_DIR", "."))
OUT = Path("results"); OUT.mkdir(exist_ok=True)
COMBINED = True   # False = the original 600 founders; True = the combined 1,589 rows (600 + 989 new)
if COMBINED:
    AGES_FILE = "PB_scraping_2002_founder_age_estimates.xlsx"
    PB_FILE = "result_combined_2002.csv"
else:
    AGES_FILE = "PB_scraping_600_founder_age_estimates_with_web_search.xlsx"
    PB_FILE = "PB_scraping_20261121.xlsx"
MAIN_FILE = "founders_linkedin_filled_final_with_kaggle_PB_ages.xlsx"
if not (DATA / MAIN_FILE).exists():   # your copy may have a different name, e.g. "... (1).xlsx" or without _PB_ages
    cands = sorted(p.name for p in DATA.glob("founders_linkedin_filled_final_with_kaggle*.xlsx") if not p.name.startswith("~$"))
    assert cands, "Could not find the main dataset: put a file named founders_linkedin_filled_final_with_kaggle*.xlsx in this folder"
    MAIN_FILE = cands[-1]
    print("using main dataset file:", MAIN_FILE)

SEED = 42
N_BOOT = int(os.environ.get("N_BOOT", 300))   # lower it (e.g. 100) for a quick first run
AGE_MIN, AGE_MAX = 18, 60                      # ages outside this are treated as implausible
KNOT = 40                                      # "middle age" turning point used for H1 piecewise slopes
EXP_YEARS = 3                                  # H5 threshold (Azoulay et al.)
rng = np.random.default_rng(SEED)


# %% 1. Load and merge
ages = pd.read_excel(DATA / AGES_FILE)
pb = pd.read_csv(DATA / PB_FILE, low_memory=False) if PB_FILE.endswith(".csv") else pd.read_excel(DATA / PB_FILE)
main_raw = pd.read_excel(DATA / MAIN_FILE, sheet_name=0)

# the ages file was built from the scrape in the same row order: check it
clean_url = lambda s: s.fillna("").str.lower().str.rstrip("/")
assert len(ages) == len(pb), "ages file and scrape have different row counts"
assert (clean_url(ages.LIN_url).values == clean_url(pb.LIN_url).values).all(), \
    "row order differs between the ages file and the scrape (do not sort either file)"

# main dataset, by column position (header cells in this sheet are messy)
main = main_raw.iloc[:, [0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 19]].copy()
main.columns = ["fullName", "company_name", "industry", "founding_year", "batch", "LIN_url",
                "J_verified_year", "K_bach_grad", "L_pub_age", "M_year_pub", "status"]
main["main_row"] = np.arange(len(main)) + 2      # Excel row number

df = ages.reset_index(drop=True).join(pb.add_prefix("pb_").reset_index(drop=True))
df = df.merge(main[["main_row", "industry", "batch", "status"]],
              left_on="dataset_row", right_on="main_row", how="left")

df["age"] = df["Estimated Age at Founding"].astype(float)
df["fy"] = df["Founding Year"].astype(float)
method = df["Age Method"].fillna("")
df["low_conf"] = method.str.contains("low confidence", case=False)
df["age_manual"] = method.eq("Google Search")
df["age_implausible"] = ~df.age.between(AGE_MIN, AGE_MAX)
df["age_c"] = (df.age - 30) / 10        # centred, in decades
df["age_c2"] = df.age_c ** 2

if os.environ.get("SMOKE"):               # testing hook only: scrambles the outcome
    df["status"] = df["status"].sample(frac=1, random_state=0).values

print(f"rows: {len(df)} | with age: {df.age.notna().sum()} | implausible age: {df.age_implausible.sum()} "
      f"| low-confidence age: {df.low_conf.sum()} | manual (Google) age: {df.age_manual.sum()}")


# %% 2. Outcomes (H4 uses all of them; the primary one is A)
s = df.status.str.lower().str.strip()
is_exit = s.isin(["acquired", "public"])
def outcome(pos, neg):
    y = pd.Series(np.nan, index=df.index)
    y[s.isin(pos)] = 1
    y[s.isin(neg)] = 0
    return y

OUTCOMES = {
    "A. Exit vs inactive (active dropped)": outcome(["acquired", "public"], ["inactive"]),
    "B. Exit vs everything else (active = 0)": outcome(["acquired", "public"], ["inactive", "active"]),
    "C. IPO only": outcome(["public"], ["inactive", "active", "acquired"]),
    "D. Acquired only (IPO dropped)": outcome(["acquired"], ["inactive", "active"]),
    "E. Survival (not inactive)": outcome(["acquired", "public", "active"], ["inactive"]),
}
PRIMARY = "A. Exit vs inactive (active dropped)"
df["success"] = OUTCOMES[PRIMARY]
print("\nstatus counts:\n", s.value_counts(dropna=False).to_string())
print("\nrows available per outcome definition:")
for k, v in OUTCOMES.items():
    print(f"  {k:42s} n={v.notna().sum():4d}  success rate={v.mean():.3f}")


# %% 3. Controls: sector, founding period, region
SECTORS = [  # (sector, regex on the main-sheet industry label)
    ("fintech_finance", r"fintech|financ|bank|insur|payment|crypto|blockchain|invest|lending"),
    ("health_bio", r"health|bio|medic|pharma|wellness|clinical|genom|care"),
    ("education", r"educat|learning|school|student"),
    ("commerce_marketplace", r"commerce|marketplace|retail|shopping|fashion|food|travel|hospitality|real estate|consumer"),
    ("media_social_games", r"media|social|messag|advertis|music|game|video|entertain|content|curated web|design"),
    ("software_infra", r"software|saas|developer|analytics|artif|machine|ai\b|cloud|security|hardware|mobile|enterprise|data|b2b"),
]
def sector_of(x):
    x = str(x).lower()
    for name, rx in SECTORS:
        if re.search(rx, x):
            return name
    return "other"
df["sector"] = df.industry.map(sector_of)
df["period"] = pd.cut(df.fy, [0, 2010, 2015, 2019, 2100],
                      labels=["<=2010", "2011-2015", "2016-2019", "2020+"]).astype(object).fillna("unknown")

US_RX = re.compile(r"united states|usa|bay area|new york|california|massachusetts|texas|boston|seattle|austin|chicago|los angeles|washington", re.I)
def region(loc):
    if pd.isna(loc): return "unknown"
    return "US" if US_RX.search(str(loc)) else "non-US"
df["region"] = df.pb_location.map(region)
CONTROLS = "C(sector) + C(period) + C(region)"
print("\nsector:", df.sector.value_counts().to_dict())
print("period:", df.period.value_counts().to_dict())
print("region:", df.region.value_counts().to_dict())


# %% 4. Education features (H2, H3) from the scrape
NONDEG = re.compile(r"y combinator|techstars|singularity|udacity|coursera|edx|general assembly|hack reactor|bootcamp|"
                    r"nanodegree|executive education|accelerator|incubator|udemy|codecademy|fellows|thiel", re.I)
IVY_YES = re.compile(r"harvard|yale|princeton|columbia (university|college|business|engineering|law)|^columbia$|"
                     r"university of pennsylvania|upenn|wharton|^penn$|brown university|cornell|dartmouth college|^dartmouth$", re.I)
IVY_NO = re.compile(r"british columbia|penn state|pennsylvania state|massachusetts dartmouth|columbia (college chicago|basin)", re.I)
DOC = re.compile(r"phd|ph\.d|doctor|dphil|\bmd\b|\bjd\b|juris|medicine", re.I)
MAST = re.compile(r"master|\bmba\b|\bms\b|m\.s\b|\bmsc\b|\bma\b|m\.a\b|meng|\bmfa\b|mphil|\bmph\b|\bllm\b|mtech|masc|mfin", re.I)
BACH = re.compile(r"bachelor|baccalaur|bacharel|licenciad|undergrad|\bbs\b|b\.s|\bba\b|b\.a\b|\bbsc\b|\bbe\b|b\.e\b|btech|\bbeng\b|\bbba\b|\bbcom\b|s\.b\b|\bab\b|b\.sc", re.I)

def edu_entries(r):
    out = []
    for pre in ["", "Previous"]:
        name = r.get(f"pb_linkedin{pre}SchoolName")
        if pd.isna(name) or NONDEG.search(str(name)):
            continue
        deg, fld = r.get(f"pb_linkedin{pre}SchoolDegree"), r.get(f"pb_linkedin{pre}SchoolFieldOfStudy")
        out.append((str(name), "" if pd.isna(deg) else str(deg), "" if pd.isna(fld) else str(fld)))
    return out

def level(name, deg, fld):
    t = f"{deg} {fld}"
    if DOC.search(t): return 3
    if MAST.search(t) or re.search(r"graduate school of business|business school", name, re.I): return 2
    if BACH.search(t): return 1
    return 0   # school listed, degree unknown

def edu_features(r):
    es = edu_entries(r)
    lv = [level(*e) for e in es]
    ivy = any(IVY_YES.search(e[0]) and not IVY_NO.search(e[0]) for e in es)
    return pd.Series({"ivy": float(ivy) if es else np.nan,
                      "deg_level": max(lv) if lv and max(lv) > 0 else np.nan,
                      "n_degrees": sum(l > 0 for l in lv) if lv else np.nan})
edu = df.apply(edu_features, axis=1)
df = pd.concat([df, edu], axis=1)
df["has_grad"] = np.where(df.deg_level.isna(), np.nan, (df.deg_level >= 2).astype(float))
df["deg_label"] = df.deg_level.map({1: "bachelor", 2: "master", 3: "doctoral"})
print("\nIvy:", df.ivy.value_counts(dropna=False).to_dict())
print("highest degree:", df.deg_label.value_counts(dropna=False).to_dict())
print("NOTE: the scrape keeps only 2 schools per person, so higher degrees are undercounted.")


# %% 5. Experience features (H5) from the scrape's current + previous job
def parse_range(x):
    if pd.isna(x): return (None, None)
    ys = [int(y) for y in re.findall(r"(?:19|20)\d\d", str(x))]
    if not ys: return (None, None)
    start = ys[0]
    end = None if re.search("present", str(x), re.I) else ys[-1]
    return (start, end)

norm = lambda t: re.sub(r"[^a-z0-9]", "", str(t).lower())
REL = {  # does a past job look like it is in the startup's sector?
    "software_infra": r"software|engineer|developer|\bdata\b|machine learning|\bml\b|cloud|saas|platform|infrastructure|devops|\bcto\b|technolog|\bit\b",
    "fintech_finance": r"financ|bank|invest|capital|payment|credit|insur|trading|fintech|goldman|morgan|stripe|paypal|quant",
    "health_bio": r"health|medic|clinical|pharma|\bbio|hospital|patient|life science|physician|biotech",
    "education": r"educat|school|teach|universit|learning|tutor|student|academic|course",
    "commerce_marketplace": r"commerce|retail|marketplace|merchandis|consumer|shopping|amazon|logistic|supply chain|travel|hospitality|real estate",
    "media_social_games": r"advertis|marketing|media|brand|content|music|game|gaming|entertain|social|design|video",
}
def exp_features(r):
    fy = r.fy
    if pd.isna(fy): return pd.Series({"exp_known": 0, "exp_any_years": np.nan, "exp_rel_years": np.nan})
    jobs = []
    for pre, cname in [("Previous", r.get("pb_previousCompanyName")), ("", r.get("pb_companyName"))]:
        start, end = parse_range(r.get(f"pb_linkedin{pre}JobDateRange"))
        if start is None or start >= fy:
            continue
        if pre == "" and pd.notna(cname) and (norm(cname) in norm(r.company_in_dataset) or norm(r.company_in_dataset) in norm(cname)):
            continue   # current job is the startup itself
        text = " ".join(str(x) for x in [r.get(f"pb_linkedin{pre}JobTitle"), cname, r.get(f"pb_linkedin{pre}JobDescription")] if pd.notna(x))
        dur = max(0, min(end if end else fy, fy) - start)
        rel = bool(re.search(REL.get(r.sector, r"$^"), text, re.I)) if r.sector in REL else np.nan
        jobs.append((start, dur, rel))
    if not jobs:
        return pd.Series({"exp_known": 0, "exp_any_years": np.nan, "exp_rel_years": np.nan})
    any_years = fy - min(j[0] for j in jobs)
    rel_years = np.nan if r.sector not in REL else sum(j[1] for j in jobs if j[2])
    return pd.Series({"exp_known": 1, "exp_any_years": any_years, "exp_rel_years": rel_years})
ex = df.apply(exp_features, axis=1)
df = pd.concat([df, ex], axis=1)
df["exp3"] = np.where(df.exp_rel_years.isna(), np.nan, (df.exp_rel_years >= EXP_YEARS).astype(float))
print(f"\nfounders with a usable prior job before founding: {int(df.exp_known.sum())}; "
      f"with the relevant-experience flag: {df.exp3.notna().sum()}; exp3=1: {int((df.exp3 == 1).sum())}")
# export a random sample so you can hand-check the "relevant" label before trusting H5
chk_cols = ["fullName", "company_in_dataset", "industry", "sector", "fy", "pb_previousCompanyName",
            "pb_linkedinPreviousJobTitle", "pb_linkedinPreviousJobDateRange", "exp_rel_years", "exp3"]
df[df.exp_known == 1][chk_cols].sample(min(50, int(df.exp_known.sum())), random_state=SEED).to_csv(OUT / "h5_label_check_sample.csv", index=False)


# %% 6. Helpers
def fit(formula, data):
    return smf.glm(formula, data=data, family=sm.families.Binomial()).fit(cov_type="HC1")

def or_table(m, keep=None):
    t = pd.DataFrame({"OR": np.exp(m.params), "lo": np.exp(m.conf_int()[0]), "hi": np.exp(m.conf_int()[1]), "p": m.pvalues})
    t = t[~t.index.str.startswith("Intercept")]
    if keep: t = t[t.index.str.contains("|".join(keep))]
    return t.round(3)

def boot(data, stat, B=N_BOOT):
    vals = []
    for _ in range(B):
        try:
            v = stat(data.sample(len(data), replace=True, random_state=int(rng.integers(1e9))))
            vals.append(v)
        except Exception:
            pass
    return np.array(vals, dtype=float)

def gcomp(data, formula, treat):
    """Standardised risk under treat=1 and treat=0 -> RD and RR."""
    m = fit(formula, data)
    p1 = m.predict(data.assign(**{treat: 1})).mean()
    p0 = m.predict(data.assign(**{treat: 0})).mean()
    return p1, p0, p1 - p0, p1 / p0

def gcomp_report(data, formula, treat, label):
    p1, p0, rd, rr = gcomp(data, formula, treat)
    bs = boot(data, lambda d: gcomp(d, formula, treat)[2:])
    lo_rd, hi_rd = np.nanpercentile(bs[:, 0], [2.5, 97.5]); lo_rr, hi_rr = np.nanpercentile(bs[:, 1], [2.5, 97.5])
    print(f"{label}: risk treated={p1:.3f}, untreated={p0:.3f} | RD={rd:+.3f} [{lo_rd:+.3f},{hi_rd:+.3f}] | RR={rr:.2f} [{lo_rr:.2f},{hi_rr:.2f}] | E-value={evalue(rr):.2f} (CI limit {evalue(lo_rr if rr >= 1 else hi_rr):.2f})")
    return dict(label=label, p_treated=p1, p_untreated=p0, RD=rd, RD_lo=lo_rd, RD_hi=hi_rd, RR=rr, RR_lo=lo_rr, RR_hi=hi_rr, n=len(data))

def evalue(rr):
    """VanderWeele-Ding E-value: how strong an unmeasured confounder must be (on the RR scale) to explain the result away."""
    if not np.isfinite(rr) or rr <= 0: return np.nan
    rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))

def design(data, num, cat):
    X = pd.concat([data[num].astype(float), pd.get_dummies(data[cat], drop_first=True).astype(float)], axis=1)
    return X.fillna(X.mean())

def ps_methods(data, treat, y, num, cat, caliper_sd=0.2):
    """IPW (Hajek), AIPW (doubly robust) ATE and 1:1 nearest-neighbour matching ATT on the propensity score."""
    d = data.dropna(subset=[treat, y]).reset_index(drop=True)
    X = design(d, num, cat).values; t = d[treat].values; yy = d[y].values
    ps = LogisticRegression(C=1.0, max_iter=2000).fit(X, t).predict_proba(X)[:, 1].clip(0.03, 0.97)
    ipw = (t * yy / ps).sum() / (t / ps).sum() - ((1 - t) * yy / (1 - ps)).sum() / ((1 - t) / (1 - ps)).sum()
    m1 = LogisticRegression(C=0.5, max_iter=2000).fit(X[t == 1], yy[t == 1]).predict_proba(X)[:, 1]
    m0 = LogisticRegression(C=0.5, max_iter=2000).fit(X[t == 0], yy[t == 0]).predict_proba(X)[:, 1]
    aipw = np.mean(m1 - m0 + t * (yy - m1) / ps - (1 - t) * (yy - m0) / (1 - ps))
    lps = np.log(ps / (1 - ps)); cal = caliper_sd * lps.std()
    nn = NearestNeighbors(n_neighbors=1).fit(lps[t == 0].reshape(-1, 1))
    dist, idx = nn.kneighbors(lps[t == 1].reshape(-1, 1))
    ok = dist[:, 0] <= cal
    att = (yy[t == 1][ok] - yy[t == 0][idx[ok, 0]]).mean() if ok.any() else np.nan
    return ipw, aipw, att, ps, t, X, ok.sum()

def ps_report(data, treat, y, num, cat, label):
    ipw, aipw, att, ps, t, X, nm = ps_methods(data, treat, y, num, cat)
    bs = boot(data.dropna(subset=[treat, y]), lambda d: ps_methods(d, treat, y, num, cat)[:3])
    ci = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    print(f"{label}\n  IPW ATE  = {ipw:+.3f} [{ci[0,0]:+.3f},{ci[1,0]:+.3f}]\n  AIPW ATE = {aipw:+.3f} [{ci[0,1]:+.3f},{ci[1,1]:+.3f}]"
          f"\n  Matched ATT = {att:+.3f} [{ci[0,2]:+.3f},{ci[1,2]:+.3f}] (matched treated: {nm} of {int(t.sum())})")
    # covariate balance before / after weighting
    w = np.where(t == 1, 1 / ps, 1 / (1 - ps))
    smd = lambda x, w_: (np.average(x[t == 1], weights=w_[t == 1]) - np.average(x[t == 0], weights=w_[t == 0])) / np.sqrt((x[t == 1].var() + x[t == 0].var()) / 2 + 1e-9)
    names = list(design(data.dropna(subset=[treat, y]), num, cat).columns)
    bal = pd.DataFrame({"SMD_before": [smd(X[:, j], np.ones(len(t))) for j in range(X.shape[1])],
                        "SMD_after_IPW": [smd(X[:, j], w) for j in range(X.shape[1])]}, index=names).round(3)
    bal.to_csv(OUT / f"balance_{treat}.csv")
    print(f"  worst |SMD| before {bal.SMD_before.abs().max():.2f} -> after weighting {bal.SMD_after_IPW.abs().max():.2f} (aim for < 0.1 to 0.2)")
    return dict(label=label, IPW=ipw, AIPW=aipw, ATT_match=att)

def base(extra_mask=None, y="success", age_ok=True):
    d = df.copy()
    if age_ok:
        d = d[~d.age_implausible]
    d = d[d[y].notna()] if y in d else d
    return d if extra_mask is None else d[extra_mask(d)]



# %% 7. New controls and groups
MATURE_FY = int(os.environ.get("MATURE_FY", 2013))     # "mature" = founded in this year or earlier (still-active share jumps from about 30% to over 65% for 2014+ cohorts)
V2 = OUT / "v2"; V2.mkdir(exist_ok=True)

# exact YC batch (e.g. W12, S15); rare batches are pooled so the model stays stable
b = df["batch"].astype(str).str.strip().str.upper().replace({"NAN": "unknown", "": "unknown"})
cnt = b.value_counts()
df["batch_fe"] = np.where(b.map(cnt) >= 15, b, "other")
BATCH_CONTROLS = "C(sector) + C(batch_fe) + C(region)"

# company id: cofounders of one company share this id
cid = df.company_in_dataset.map(lambda t: norm(t) if pd.notna(t) else np.nan)
cid = cid.where(cid.notna() & (cid != ""), "row" + pd.Series(range(len(df)), index=df.index).astype(str))
df["company_id"] = pd.factorize(cid)[0]
print(f"\nfounders: {len(df)} | companies: {df.company_id.nunique()} | "
      f"companies with 2+ founder rows: {(df.groupby('company_id').size() > 1).sum()}")
print("batches used as fixed effects:", df.batch_fe.nunique())

df["age_lo"] = (np.minimum(df.age, KNOT) - 30) / 10
df["age_hi"] = np.maximum(df.age - KNOT, 0) / 10

# age quality tiers
am = df["Age Method"].fillna("")
exact = am.str.match(r"^(Exact|Estimated \((published age|birth date)\))") & ~df.low_conf
good = (exact | am.str.contains(r"grad year|master|Google Search", case=False)) & ~df.low_conf
df["tier_exact"] = exact
df["tier_good"] = good
print(f"age quality: exact/published {int(exact.sum())} | good (not low confidence) {int(good.sum())} | all {len(df)}")

def fitc(formula, data, cluster=True):
    kw = dict(cov_type="cluster", cov_kwds={"groups": data["company_id"].values}) if cluster else dict(cov_type="HC1")
    return smf.glm(formula, data=data, family=sm.families.Binomial()).fit(**kw)

def pick(m, name):
    if name not in m.params.index: return (np.nan,) * 4
    lo, hi = m.conf_int().loc[name]
    return np.exp(m.params[name]), np.exp(lo), np.exp(hi), m.pvalues[name]

def prep(y, mask=None, need=None):
    d = df[~df.age_implausible & OUTCOMES[y].notna()].copy()
    d["success"] = OUTCOMES[y].loc[d.index]
    if mask is not None: d = d[mask(d)]
    if need: d = d.dropna(subset=need)
    return d

def line(label, d, name, m):
    o, lo, hi, p = pick(m, name)
    return dict(spec=label, n=len(d), companies=d.company_id.nunique(), OR=o, lo=lo, hi=hi, p=p)




# %% 8. The causal diagram (assumptions written down)
V3 = OUT / "v3"; V3.mkdir(exist_ok=True)
N_BOOT_C = int(os.environ.get("N_BOOT_C", 200))
N_PERM = int(os.environ.get("N_PERM", 200))
AGE_SPLIT = int(os.environ.get("AGE_SPLIT", 30))     # H1 binary contrast: founded at this age or older vs younger
print("""
=== Causal assumptions (read before the numbers) ===
Adjustment set for every treatment: sector, YC batch (calendar time), region. These are fixed before the founder's education
and age, so they are valid confounders.
 - Ivy League and graduate degree: age is NOT adjusted for in the main estimate, because degrees raise age at founding
   (age is a mediator, so adjusting would remove part of the effect). Secondary estimate: also adjusting for age (direct effect).
 - Age: also reported with education added to the adjustment set.
 - Unmeasured: founder ability, family wealth, networks. These likely raise both the chance of an Ivy school / graduate degree
   and the chance of success, so estimates for H2 and H3 are probably biased UPWARD if anything.
 - Selection: every founder was admitted to YC. If YC admits Ivy or younger founders on weaker business ideas, this biases the comparison.
 - Outcome: companies that are still active are dropped (primary) or counted as not successful; the mature-cohort run reduces this problem.
""")
fig, ax = plt.subplots(figsize=(9, 5.2)); ax.axis("off")
pos = {"Ability*": (0.08, 0.55), "Ivy": (0.33, 0.85), "Degree": (0.33, 0.55), "Age": (0.33, 0.22),
       "Experience": (0.58, 0.22), "Sector": (0.58, 0.88), "Batch": (0.58, 0.72), "Region": (0.58, 0.56), "Success": (0.9, 0.5)}
for k, (x, y) in pos.items():
    ax.text(x, y, k, ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round", fc="#e8eef6" if k != "Ability*" else "white", ec="#2b4c7e", ls="--" if k == "Ability*" else "-"))
edges = [("Ability*", "Ivy"), ("Ability*", "Degree"), ("Ability*", "Success"), ("Ability*", "Experience"),
         ("Ivy", "Degree"), ("Ivy", "Success"), ("Degree", "Age"), ("Degree", "Success"), ("Age", "Success"),
         ("Experience", "Success"), ("Experience", "Age"), ("Sector", "Success"), ("Batch", "Success"), ("Region", "Success"),
         ("Sector", "Ivy"), ("Batch", "Age"), ("Region", "Ivy")]
for a, b in edges:
    ax.annotate("", xy=pos[b], xytext=pos[a], arrowprops=dict(arrowstyle="->", color="#555", shrinkA=14, shrinkB=14, lw=1))
ax.text(0.02, 0.02, "* unmeasured. Dashed box = not in the data.  All founders were admitted to Y Combinator (selection).",
        fontsize=8, transform=ax.transAxes)
ax.set_title("Assumed causal diagram")
plt.tight_layout(); plt.savefig(V3 / "dag.png", dpi=200); plt.show()


# %% 9. Estimators with company-level resampling
CAT = ["sector", "batch_fe", "region"]
mat_mask = lambda d: d.fy <= MATURE_FY   # mature cohorts: founded in this year or earlier
df["age_old"] = np.where(df.age.notna(), (df.age >= AGE_SPLIT).astype(float), np.nan)

def boot_cl(d, stat, B):
    ids = d.company_id.unique(); groups = {k: g for k, g in d.groupby("company_id")}
    out = []
    for _ in range(B):
        pick_ = rng.choice(ids, len(ids), replace=True)
        try:
            out.append(stat(pd.concat([groups[k] for k in pick_], ignore_index=True)))
        except Exception:
            pass
    return np.array(out, dtype=float)

def est_binary(d, treat, num=()):
    """g-computation RD/RR, IPW, AIPW, matched ATT."""
    f = f"success ~ {treat} + " + "".join(f"{n} + " for n in num) + BATCH_CONTROLS
    p1, p0, rd, rr = gcomp(d, f, treat)
    ipw, aipw, att, ps, t, X, nm = ps_methods(d, treat, "success", list(num), CAT)
    return np.array([rd, rr, ipw, aipw, att]), (ps, t, nm)

NAMES = ["g-comp RD", "g-comp RR", "IPW", "AIPW", "Matched ATT"]
all_rows = []
def analyse(label, d, treat, num=(), scenario=""):
    d = d.dropna(subset=[treat, "success"]).reset_index(drop=True)
    if d[treat].nunique() < 2 or d[treat].sum() < 15:
        print(f"\n--- {label} [{scenario}]: too few treated founders ({int(d[treat].sum())}), skipped ---"); return
    est, (ps, t, nm) = est_binary(d, treat, num)
    bs = boot_cl(d, lambda x: est_binary(x, treat, num)[0], N_BOOT_C)
    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    ev = evalue(est[1]); evlim = evalue(lo[1] if est[1] >= 1 else hi[1])
    # placebo: permute the treatment; a sound estimator should find about zero
    perm = []
    f = f"success ~ {treat} + " + "".join(f"{n} + " for n in num) + BATCH_CONTROLS
    for _ in range(N_PERM):
        dp = d.copy(); dp[treat] = rng.permutation(dp[treat].values)
        try: perm.append(gcomp(dp, f, treat)[2])
        except Exception: pass
    pl, ph = np.nanpercentile(perm, [2.5, 97.5])
    print(f"\n--- {label} [{scenario}]  n={len(d)}, treated={int(d[treat].sum())}, companies={d.company_id.nunique()}, "
          f"base rate={d.success.mean():.3f} ---")
    for i, nme in enumerate(NAMES):
        if i == 4:      # resampling does not give valid intervals for matching: report the point estimate only
            print(f"  {nme:12s} {est[i]:+.3f}   (point estimate only; see Rosenbaum bounds below for the matched design)")
        elif i == 1:
            print(f"  {nme:12s} {est[i]:.2f} [{lo[i]:.2f}, {hi[i]:.2f}]   E-value {ev:.2f} (CI limit {evlim:.2f})")
        else:
            print(f"  {nme:12s} {est[i]:+.3f} [{lo[i]:+.3f}, {hi[i]:+.3f}]")
    print(f"  placebo (treatment shuffled) g-comp RD 95% range: [{pl:+.3f}, {ph:+.3f}]  (the real estimate should sit outside this to be distinguishable from noise)")
    print(f"  propensity scores: min {ps.min():.2f}, max {ps.max():.2f}; matched treated {nm} of {int(t.sum())}")
    for i, nme in enumerate(NAMES):
        all_rows.append(dict(scenario=scenario, treatment=label, n=len(d), treated=int(d[treat].sum()), estimator=nme,
                             estimate=est[i], lo=np.nan if i == 4 else lo[i], hi=np.nan if i == 4 else hi[i],
                             E_value=ev if i == 1 else np.nan))
    plt.figure(figsize=(5.5, 3)); plt.hist(ps[t == 1], bins=20, alpha=.6, label="treated"); plt.hist(ps[t == 0], bins=20, alpha=.6, label="comparison")
    plt.title(f"Overlap: {label} [{scenario}]", fontsize=9); plt.legend(); plt.tight_layout()
    plt.savefig(V3 / f"overlap_{treat}_{scenario.replace(' ', '_')}.png", dpi=150); plt.close()


# %% 10. Causal estimates: H2 (Ivy), H3 (graduate degree), H1 (age), H5 (experience)
SCEN = [("A all cohorts", "A. Exit vs inactive (active dropped)", None),
        ("A mature cohorts", "A. Exit vs inactive (active dropped)", mat_mask),
        ("B mature cohorts", "B. Exit vs everything else (active = 0)", mat_mask)]
for scen, ykey, mask in SCEN:
    d0 = prep(ykey, mask)
    print(f"\n\n################  {scen}  ################")
    analyse("H2 Ivy League (total effect)", d0, "ivy", scenario=scen)
    analyse("H2 Ivy League (adjusting for age)", d0, "ivy", num=("age_c",), scenario=scen)
    analyse("H3 Master's/PhD vs bachelor's (total effect)", d0, "has_grad", scenario=scen)
    analyse("H3 Master's/PhD vs bachelor's (adjusting for age)", d0, "has_grad", num=("age_c",), scenario=scen)
    analyse(f"H1 Age {AGE_SPLIT}+ vs younger", d0, "age_old", scenario=scen)
    d1 = d0.dropna(subset=["has_grad", "ivy"])
    analyse(f"H1 Age {AGE_SPLIT}+ vs younger (also adjusting for education)", d1, "age_old", num=("ivy", "has_grad"), scenario=scen)
d5 = prep("A. Exit vs inactive (active dropped)", None)
d5 = d5[d5.exp_known == 1]
analyse("H5 3+ years relevant experience (EXPLORATORY)", d5, "exp3", num=("age_c",), scenario="A all cohorts")


# %% 10b. Rosenbaum bounds (sensitivity of the matched comparison to a hidden factor)
from scipy.stats import binom
GAMMAS = [1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]

def matched_pairs(d, treat, num=()):
    """1:1 propensity matching WITHOUT replacement inside a caliper. Returns outcomes of the matched treated and control members."""
    d = d.dropna(subset=[treat, "success"]).reset_index(drop=True)
    Xd = design(d, list(num), CAT); X = Xd.values; t = d[treat].values.astype(int); yy = d["success"].values.astype(int)
    ps = LogisticRegression(C=1.0, max_iter=2000).fit(X, t).predict_proba(X)[:, 1].clip(0.03, 0.97)
    lps = np.log(ps / (1 - ps)); cal = 0.2 * lps.std()
    ctrl = list(np.where(t == 0)[0]); used = set(); pairs = []; ti = []; ci_ = []
    for i in rng.permutation(np.where(t == 1)[0]):
        cand = [c for c in ctrl if c not in used]
        if not cand: break
        j = min(cand, key=lambda c: abs(lps[c] - lps[i]))
        if abs(lps[j] - lps[i]) <= cal:
            used.add(j); pairs.append((yy[i], yy[j])); ti.append(i); ci_.append(j)
    # covariate balance inside the matched sample (standardised mean difference, treated minus matched comparison)
    sd = np.sqrt((X[t == 1].var(axis=0) + X[t == 0].var(axis=0)) / 2 + 1e-9)
    smd = pd.Series((X[ti].mean(axis=0) - X[ci_].mean(axis=0)) / sd, index=Xd.columns)
    return np.array(pairs), smd

def rosenbaum(label, d, treat, num=(), scenario=""):
    pr, smd = matched_pairs(d, treat, num)
    if len(pr) < 20:
        print(f"\n--- Rosenbaum bounds: {label} [{scenario}] too few matched pairs ({len(pr)}), skipped ---"); return
    n10 = int(((pr[:, 0] == 1) & (pr[:, 1] == 0)).sum()); n01 = int(((pr[:, 0] == 0) & (pr[:, 1] == 1)).sum()); n = n10 + n01
    print(f"\n--- Rosenbaum bounds: {label} [{scenario}] ---")
    print(f"  matched-pair risk difference (treated minus comparison): {(n10 - n01) / len(pr):+.3f}")
    w = smd.abs().sort_values(ascending=False).head(3)
    print("  balance check, largest standardised differences in the matched sample (want under 0.1): " +
          ", ".join(f"{k} {smd[k]:+.2f}" for k in w.index))
    fav = n10 >= n01                       # direction of the observed difference
    k = n10 if fav else n01
    print(f"  matched pairs: {len(pr)}; pairs where only the treated succeeded: {n10}; only the comparison succeeded: {n01}")
    out = []
    for g in GAMMAS:
        pmax = min(1.0, 2 * binom.sf(k - 1, n, g / (1 + g)))     # worst-case two-sided p-value at hidden-bias level gamma
        out.append((g, pmax))
    print("  Gamma (odds of the treatment differing by hidden factor within a pair) -> worst-case p-value")
    print("  " + " | ".join(f"{g:g}: {p:.3f}" for g, p in out))
    ok = [g for g, p in out if p < 0.05]
    if not ok:
        print("  Result: the matched comparison is not statistically significant even with no hidden bias (Gamma = 1). Nothing to overturn.")
    elif ok[-1] == GAMMAS[-1]:
        print(f"  Result: significant up to the largest Gamma tested ({GAMMAS[-1]:g}); a very strong hidden factor would be needed to overturn it.")
    else:
        print(f"  Result: significant (p < 0.05) up to Gamma = {ok[-1]:g}; a hidden factor that changes the odds of treatment by more than that could overturn it.")
    for g, p in out:
        rb_rows.append(dict(scenario=scenario, treatment=label, matched_pairs=len(pr), only_treated_succeeded=n10,
                            only_comparison_succeeded=n01, gamma=g, worst_case_p=p))

rb_rows = []
for scen, ykey, mask in SCEN[:2]:
    d0 = prep(ykey, mask)
    rosenbaum("H2 Ivy League", d0, "ivy", scenario=scen)
    rosenbaum("H3 Master's/PhD vs bachelor's", d0, "has_grad", scenario=scen)
    rosenbaum(f"H1 Age {AGE_SPLIT}+ vs younger", d0, "age_old", scenario=scen)
pd.DataFrame(rb_rows).to_csv(V3 / "rosenbaum_bounds.csv", index=False)


# %% 10c. Cleaner matched design: same YC batch, one founder per company, company-level intervals
# Why: cofounders share one outcome, so the pairs above are not fully independent, and matching on one score can mix batches.
# Here every pair is from the same batch group, each company contributes at most one founder, and the interval comes from
# resampling companies. The founder kept for each company is drawn at random, so the whole procedure is repeated N_DRAWS times.
N_DRAWS = int(os.environ.get("N_DRAWS", 40))

def match_once(d, treat, num, r):
    one = d.sample(frac=1, random_state=int(r.integers(1_000_000_000))).drop_duplicates("company_id").reset_index(drop=True)
    X = design(one, list(num), ["sector", "region"]).values
    t = one[treat].values.astype(int); yy = one["success"].values.astype(int); bt = one["batch_fe"].values
    ps = LogisticRegression(C=1.0, max_iter=2000).fit(X, t).predict_proba(X)[:, 1].clip(0.03, 0.97)
    lps = np.log(ps / (1 - ps)); cal = 0.2 * lps.std()
    used = np.zeros(len(one), bool); pairs = []
    for i in r.permutation(np.where(t == 1)[0]):
        cand = np.where((t == 0) & (~used) & (bt == bt[i]))[0]
        if len(cand) == 0: continue
        j = cand[np.argmin(np.abs(lps[cand] - lps[i]))]
        if abs(lps[j] - lps[i]) <= cal:
            used[j] = True; pairs.append((yy[i], yy[j]))
    return np.array(pairs).reshape(-1, 2), int(t.sum())

def worst_p(pr, g):
    n10 = int(((pr[:, 0] == 1) & (pr[:, 1] == 0)).sum()); n01 = int(((pr[:, 0] == 0) & (pr[:, 1] == 1)).sum()); n = n10 + n01
    if n == 0: return 1.0
    k = n10 if n10 >= n01 else n01
    return min(1.0, 2 * binom.sf(k - 1, n, g / (1 + g)))

v2_rows = []
def matched_v2(label, d, treat, num=(), scenario=""):
    d = d.dropna(subset=[treat, "success"]).reset_index(drop=True)
    if d[treat].sum() < 20:
        print(f"\n--- Matched design v2: {label} [{scenario}] too few treated founders, skipped ---"); return
    rds, npairs, ntreat, pg = [], [], [], []
    for _ in range(N_DRAWS):
        pr, nt = match_once(d, treat, num, rng)
        if len(pr) < 20: continue
        rds.append(pr[:, 0].mean() - pr[:, 1].mean()); npairs.append(len(pr)); ntreat.append(nt)
        pg.append([worst_p(pr, g) for g in GAMMAS])
    if not rds:
        print(f"\n--- Matched design v2: {label} [{scenario}] no usable matches ---"); return
    groups = {k: g for k, g in d.groupby("company_id")}; ids = list(groups); bs = []
    for _ in range(N_BOOT_C):
        pk = rng.choice(len(ids), len(ids), replace=True)
        dd = pd.concat([groups[ids[k]].assign(company_id=i) for i, k in enumerate(pk)], ignore_index=True)
        try:
            pr, _ = match_once(dd, treat, num, rng)
            if len(pr) >= 20: bs.append(pr[:, 0].mean() - pr[:, 1].mean())
        except Exception:
            pass
    est = float(np.mean(rds)); lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if len(bs) > 10 else (np.nan, np.nan)
    med = np.median(np.array(pg), axis=0)
    ok = [g for g, p in zip(GAMMAS, med) if p < 0.05]
    print(f"\n--- Matched design v2: {label} [{scenario}] ---")
    print(f"  pairs per draw (median): {int(np.median(npairs))} of {int(np.median(ntreat))} treated companies; same-batch matches only")
    print(f"  matched risk difference: {est:+.3f} [{lo:+.3f}, {hi:+.3f}]  (95% interval from resampling companies)")
    print("  Rosenbaum bounds, median worst-case p over draws: " + " | ".join(f"{g:g}: {p:.3f}" for g, p in zip(GAMMAS, med)))
    if not ok:
        print("  Result: not significant even with no hidden bias (Gamma = 1).")
    elif ok[-1] == GAMMAS[-1]:
        print(f"  Result: significant up to the largest Gamma tested ({GAMMAS[-1]:g}).")
    else:
        print(f"  Result: significant (p < 0.05) up to Gamma = {ok[-1]:g}.")
    v2_rows.append(dict(scenario=scenario, treatment=label, pairs_median=int(np.median(npairs)), risk_difference=est,
                        lo=lo, hi=hi, gamma_holds_to=(ok[-1] if ok else np.nan)))

for scen, ykey, mask in SCEN[:2]:
    d0 = prep(ykey, mask)
    matched_v2("H2 Ivy League", d0, "ivy", scenario=scen)
    matched_v2("H3 Master's/PhD vs bachelor's", d0, "has_grad", scenario=scen)
    matched_v2(f"H1 Age {AGE_SPLIT}+ vs younger", d0, "age_old", scenario=scen)
mv2 = pd.DataFrame(v2_rows); mv2.to_csv(V3 / "matched_design_v2.csv", index=False)
if len(mv2):
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(mv2) + 1.5))
    ax.errorbar(mv2.risk_difference, range(len(mv2)),
                xerr=[np.maximum(mv2.risk_difference - mv2.lo, 0), np.maximum(mv2.hi - mv2.risk_difference, 0)],
                fmt="o", color="#2b4c7e", capsize=3)
    ax.axvline(0, color="grey", ls="--"); ax.set_yticks(range(len(mv2)))
    ax.set_yticklabels([f"{t} [{s}]" for t, s in zip(mv2.treatment, mv2.scenario)], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("matched risk difference in probability of exit (same batch, one founder per company, 95% CI)")
    ax.set_title("Cleaner matched design"); plt.tight_layout(); plt.savefig(V3 / "matched_design_v2.png", dpi=200); plt.show()


# %% 11. H1 as a dose-response: effect of +5 years of age (g-computation)
def age_shift(d, years=5):
    m = fit(f"success ~ age_c + age_c2 + {BATCH_CONTROLS}", d)
    a = d.age.clip(AGE_MIN, AGE_MAX - years)
    p0 = m.predict(d.assign(age_c=(a - 30) / 10, age_c2=((a - 30) / 10) ** 2)).mean()
    p1 = m.predict(d.assign(age_c=(a + years - 30) / 10, age_c2=((a + years - 30) / 10) ** 2)).mean()
    return p1 - p0, p1 / p0
for scen, ykey, mask in SCEN[:2]:
    d = prep(ykey, mask)
    est = np.array(age_shift(d))
    bs = boot_cl(d, lambda x: np.array(age_shift(x)), N_BOOT_C)
    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    print(f"\nH1 +5 years of age [{scen}] n={len(d)}: risk difference {est[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}] | "
          f"risk ratio {est[1]:.2f} [{lo[1]:.2f}, {hi[1]:.2f}] | E-value {evalue(est[1]):.2f}")
    all_rows.append(dict(scenario=scen, treatment="H1 +5 years of age", n=len(d), treated=np.nan, estimator="g-comp RD",
                         estimate=est[0], lo=lo[0], hi=hi[0], E_value=evalue(est[1])))


# %% 12. Save and plot
res = pd.DataFrame(all_rows)
res.to_csv(V3 / "causal_estimates.csv", index=False)
g = res[(res.estimator == "g-comp RD") & res.scenario.isin(["A all cohorts", "A mature cohorts"])].reset_index(drop=True)
if len(g):
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(g) + 1.5))
    ax.errorbar(g.estimate, range(len(g)), xerr=[np.maximum(g.estimate - g.lo, 0), np.maximum(g.hi - g.estimate, 0)], fmt="o", color="#2b4c7e", capsize=3)
    ax.axvline(0, color="grey", ls="--"); ax.set_yticks(range(len(g)))
    ax.set_yticklabels([f"{t} [{s}]" for t, s in zip(g.treatment, g.scenario)], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("estimated change in probability of exit (risk difference, 95% CI, companies resampled)")
    ax.set_title("Causal estimates under stated assumptions (observational data)"); plt.tight_layout()
    plt.savefig(V3 / "causal_estimates.png", dpi=200); plt.show()
print("\nREMINDER: these are conditional causal estimates from observational data. Unmeasured founder ability and selection into "
      "Y Combinator are not controlled; read each estimate together with its E-value and placebo range.")
print(f"\nDone. Tables and figures are in: {V3.resolve()}")
