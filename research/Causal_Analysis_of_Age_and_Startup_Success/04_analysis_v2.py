# %% [markdown]
# # 04 - Stronger version of the analysis (v2)
# Same data and hypotheses as 03_analysis_2002.py, with four fixes:
#   1. Standard errors grouped by company (cofounders share one outcome, so they are not independent rows)
#   2. A "mature cohorts" analysis (founded in 2018 or earlier) so that dropping still-active companies matters much less
#   3. Exact Y Combinator batch (W12, S15, ...) instead of broad time periods
#   4. Age quality: the age result for exact / good / all ages, plus a simple measurement-error sensitivity (SIMEX)
# The six hypotheses and the Bayesian model stay in 03; this script re-tests H1, H2, H3 and the success definitions (H4).
#
# Put the same four files next to this script as for 03:
#   PB_scraping_2002_founder_age_estimates.xlsx, result_combined_2002.csv,
#   founders_linkedin_filled_final_with_kaggle_PB_ages.xlsx   (or the file named ...with_kaggle.xlsx)
#
# pip install pandas openpyxl numpy scipy statsmodels scikit-learn matplotlib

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


# %% 8. How many companies are still active, by founding year (why the mature-cohort check matters)
tab = pd.crosstab(df.fy.where(df.fy.between(2005, 2024)), df.status.str.lower())
tab["share_active"] = (tab.get("active", 0) / tab.sum(axis=1)).round(2)
print("\nstatus by founding year:")
print(tab.to_string())
tab.to_csv(V2 / "status_by_founding_year.csv")
mat = df[df.fy <= MATURE_FY]
print(f"\nmature cohorts (founded {MATURE_FY} or earlier): {len(mat)} founders, share active = {(mat.status.str.lower() == 'active').mean():.2f} "
      f"(all founders: {(df.status.str.lower() == 'active').mean():.2f})")


# %% 9. H1 age across specifications (primary outcome A: exit vs inactive)
PRIMARY = "A. Exit vs inactive (active dropped)"
rows = []
def run_age(label, mask=None, controls=CONTROLS, cluster=True):
    d = prep(PRIMARY, mask)
    try:
        m = fitc(f"success ~ age_c + {controls}", d, cluster)
        mp = fitc(f"success ~ age_lo + age_hi + {controls}", d, cluster)
        r = line(label, d, "age_c", m)
        r["OR_below40"], r["lo_below40"], r["hi_below40"], r["p_below40"] = pick(mp, "age_lo")
    except Exception as e:
        print("  could not fit:", label, e); return
    rows.append(r)

mat_mask = lambda d: d.fy <= MATURE_FY
run_age("1. Baseline (as in 03, robust SE)", cluster=False)
run_age("2. + grouped by company")
run_age("3. + exact YC batch", controls=BATCH_CONTROLS)
run_age("4. Mature cohorts only, batch, grouped", mat_mask, BATCH_CONTROLS)
run_age("5. Mature + good ages only", lambda d: (d.fy <= MATURE_FY) & d.tier_good, BATCH_CONTROLS)
run_age("6. Mature + exact/published ages only", lambda d: (d.fy <= MATURE_FY) & d.tier_exact, BATCH_CONTROLS)
run_age("7. All cohorts, good ages only", lambda d: d.tier_good, BATCH_CONTROLS)
run_age("8. All cohorts, exact/published ages only", lambda d: d.tier_exact, BATCH_CONTROLS)
res_age = pd.DataFrame(rows)
print("\n=== H1: age effect (odds ratio per +10 years, linear; and slope below 40) across specifications ===")
print(res_age.round(3).to_string(index=False))
res_age.to_csv(V2 / "h1_age_specifications.csv", index=False)
print("Note: 'exact/published' specs have few founders, so wide intervals are expected.")

fig, ax = plt.subplots(figsize=(8, 4.5))
ok = res_age.dropna(subset=["OR"]).reset_index(drop=True)
ax.errorbar(ok.OR, range(len(ok)), xerr=[ok.OR - ok.lo, ok.hi - ok.OR], fmt="o", color="#2b4c7e", capsize=3)
ax.axvline(1, color="grey", ls="--"); ax.set_yticks(range(len(ok))); ax.set_yticklabels(ok.spec, fontsize=8)
ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlabel("odds ratio per +10 years of age (95% CI)")
ax.set_title("H1: does the age effect survive stricter choices?"); plt.tight_layout()
plt.savefig(V2 / "h1_age_specifications.png", dpi=200); plt.show()


# %% 10. H2 (Ivy) and H3 (graduate degree) with grouped SEs, batch and mature cohorts
rows = []
for label, mask in [("All cohorts", None), (f"Mature (<= {MATURE_FY})", mat_mask)]:
    for name, var, need in [("Ivy League", "ivy", ["ivy"]), ("Master's/PhD", "has_grad", ["has_grad"])]:
        d = prep(PRIMARY, mask, need)
        for ctl_label, ctl in [("period, SE grouped", CONTROLS), ("batch, SE grouped", BATCH_CONTROLS)]:
            for with_age in [False, True]:
                f = f"success ~ {var} + " + ("age_c + " if with_age else "") + ctl
                try:
                    m = fitc(f, d)
                    r = line(f"{name} | {label} | {ctl_label} | {'with age' if with_age else 'no age'}", d, var, m)
                    rows.append(r)
                except Exception as e:
                    print("  could not fit:", name, label, ctl_label, e)
res_edu = pd.DataFrame(rows)
print("\n=== H2 / H3: odds ratios (success vs inactive) ===")
print(res_edu.round(3).to_string(index=False))
res_edu.to_csv(V2 / "h2_h3_specifications.csv", index=False)
d_ivy = prep(PRIMARY, None, ["ivy"])
if len(d_ivy):
    # how large an Ivy effect can the data rule out? (grouped SE)
    m = fitc(f"success ~ ivy + age_c + {BATCH_CONTROLS}", d_ivy)
    o, lo, hi, p = pick(m, "ivy")
    print(f"\nIvy: odds ratio {o:.2f} (95% CI {lo:.2f} to {hi:.2f}). The data rule out an Ivy benefit above about {hi:.2f}x in the odds "
          f"and a penalty below about {lo:.2f}x.")


# %% 11. H4 - the five success definitions, all cohorts vs mature cohorts
rows = []
for y in OUTCOMES:
    for label, mask in [("all cohorts", None), (f"mature (<= {MATURE_FY})", mat_mask)]:
        d = prep(y, mask, ["ivy", "has_grad"])
        try:
            m = fitc(f"success ~ age_c + ivy + has_grad + {BATCH_CONTROLS}", d)
        except Exception as e:
            print("  could not fit:", y, label, e); continue
        for term in ["age_c", "ivy", "has_grad"]:
            r = line(f"{y} | {label} | {term}", d, term, m); r["term"] = term; rows.append(r)
res_h4 = pd.DataFrame(rows)
print("\n=== H4: odds ratios under each success definition (batch + grouped SE) ===")
print(res_h4[["spec", "n", "OR", "lo", "hi", "p"]].round(3).to_string(index=False))
res_h4.to_csv(V2 / "h4_definitions.csv", index=False)
d_te = prep("B. Exit vs everything else (active = 0)", mat_mask)
print(f"\nIn mature cohorts {(d_te.status.str.lower() == 'active').mean():.0%} of founders are still active "
      f"(all cohorts: {(df.status.str.lower() == 'active').mean():.0%}), so definition B (active counted as not successful) is less biased there.")


# %% 12. Age measurement error: SIMEX sensitivity
# Idea: add MORE random noise to the ages on purpose, watch how the age effect shrinks, then extrapolate back to "no noise".
# The size of the error per age method is an ASSUMPTION (years of error, one standard deviation), shown below.
def err_sd(method, low):
    m = str(method)
    if low: return 3.5
    if re.match(r"^(Exact|Estimated \((published age|birth date)\))", m): return 0.5
    if "Google" in m: return 2.0
    if "master" in m.lower(): return 2.5
    return 2.0
d = prep(PRIMARY, None)
d["sd_i"] = [err_sd(a, l) for a, l in zip(d["Age Method"], d.low_conf)]
print("\n=== SIMEX: sensitivity to errors in age ===")
print("assumed age error (SD, years): exact/published 0.5 | graduation year or Google search 2.0 | inferred from master's 2.5 | low confidence 3.5")
print(f"average assumed error in this sample: {d.sd_i.mean():.2f} years, reliability of age about {1 - (d.sd_i**2).mean()/d.age.var():.2f}")
import patsy
y_, X_ = patsy.dmatrices(f"success ~ age_c + {CONTROLS}", d, return_type="dataframe")
ci = list(X_.columns).index("age_c")
LAMS = [0, 0.5, 1, 1.5, 2]
def simex_once(Xm, yv, sd, rg, B=10):
    bs = []
    for lam in LAMS:
        vals = []
        for _ in range(1 if lam == 0 else B):
            Xn = Xm.copy()
            Xn[:, ci] = Xm[:, ci] + rg.normal(0, 1, len(Xm)) * np.sqrt(lam) * sd / 10   # age_c is in decades
            try:
                vals.append(sm.GLM(yv, Xn, family=sm.families.Binomial()).fit().params[ci])
            except Exception:
                pass
        bs.append(np.mean(vals))
    return np.polyval(np.polyfit(LAMS, bs, 2), -1), bs
est, path = simex_once(X_.values, y_.values.ravel(), d.sd_i.values, np.random.default_rng(SEED), B=20)
naive = path[0]
nb = int(os.environ.get("N_SIMEX_BOOT", 100))
bs_est = []
rg = np.random.default_rng(SEED + 1)
for _ in range(nb):
    ix = rg.integers(0, len(d), len(d))
    try:
        bs_est.append(simex_once(X_.values[ix], y_.values.ravel()[ix], d.sd_i.values[ix], rg, B=5)[0])
    except Exception:
        pass
lo_s, hi_s = np.nanpercentile(bs_est, [2.5, 97.5])
print(f"age odds ratio per +10 years: as measured {np.exp(naive):.2f}; corrected for the assumed age errors {np.exp(est):.2f} (95% CI {np.exp(lo_s):.2f} to {np.exp(hi_s):.2f})")
print("Reading it: if the corrected value is clearly larger than the measured one, noisy ages are hiding part of the effect. "
      "The corrected value depends on the assumed error sizes, so report it as a sensitivity check, not a result.")
pd.DataFrame({"added_noise_lambda": LAMS, "mean_log_odds_per_decade": path}).to_csv(V2 / "simex_path.csv", index=False)

print(f"\nDone. Tables and figures are in: {V2.resolve()}")
