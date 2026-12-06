# -*- coding: utf-8 -*-
r"""
Reproducibility script for "Cross-Study Sign Reversals Are Common but Confined to
Weak Features: An Empirical-Bayes Analysis" by Asifur Rahaman
(ORCID 0009-0005-0653-7970). License: MIT.

Usage:
    python cross_study_sign_reversals.py                     # full run (reported results)
    RUN_LEVEL=quick python cross_study_sign_reversals.py     # smoke test (2 tasks, 1 seed)
    FIG_DIR=figures python cross_study_sign_reversals.py     # also save Figures 1-2 as PNG

Public data are downloaded at run time from fixed commits and verified by SHA-256.
Nothing is written to disk unless FIG_DIR is set. The final step prints a JSON summary
of all reported numbers.

# Cross-Study Sign Reversals Are Common but Confined to Weak Features: An Empirical-Bayes Analysis




| Step | Paper |
|---|---|
| 0 Configuration | Sec. 5.3 (tuning grids), Sec. 6.2 (seeds) |
| 1 Data | Sec. 6.1, Table 1 |
| 2 Building blocks | Sec. 4 (Eqs. 1–8), Sec. 5.1 (Eqs. 9–10) |
| 3 Numerical checks | Sec. 7.1; Propositions 1, 3–6 |
| 4 Methods | Algorithm 1, Table 2 |
| 5 Leave-one-study-out run | Sec. 6.2 |
| 6 Statistical tools | Sec. 6.4 |
| 7 Prediction results | Sec. 7.4–7.5; Tables 6–11; Figure 2 |
| 8 Leakage control | Sec. 7.6 |
| 9 Reversal atlas | Sec. 7.3; Tables 4–5; Figure 1 |
| 10 Calibration and power | Sec. 7.2; Table 3 |
| 11 JSON summary | all reported numbers |

**Method summary (author's notes from the original script)**

# Empirical-Bayes Reversal-Penalised Ridge (EBRR) for cross-study classification
### A fast, leakage-controlled evaluation on six real multi-study benchmarks

**Idea.** A feature whose class effect has opposite signs in different studies (a *cross-study sign reversal*) is a
poor basis for prediction in a new study. Testing reversals one feature at a time has little power, because each
feature must show two significant effects of opposite sign. EBRR instead **borrows strength across all features**.
For feature $j$ and study $e$, let $z_{je}$ be the normal score of the Welch statistic, so $z_{je} \approx N(\theta_{je}, 1)$.
The vectors $\theta_j \in \mathbb{R}^E$ are modelled as draws from an unknown prior $G$, estimated by the multivariate
nonparametric maximum likelihood estimator (Kiefer-Wolfowitz NPMLE; atoms at data points, their halves, their
coordinate projections and the origin; EM). A feature is a *practical reversal* if its standardised mean difference
$d_{je} = \theta_{je}\sqrt{1/n_{1e} + 1/n_{0e}}$ exceeds $c$ in one study and is below $-c$ in another ($c = 0.2$,
a small effect, fixed in advance). The empirical-Bayes posterior reversal probability is
$\pi_j = \Pr(\text{reversal}_j \mid z_j, \hat G)$.

**Predictor.** A class-balanced logistic model under a tilted study risk $T_t = t^{-1}\log\sum_e p_e e^{tR_e}$ with
feature-specific ridge penalties $\mu_j = \lambda(1 + \kappa\,\pi_j)$. $(\lambda, \kappa, t)$ with $\kappa \in \{0, 10, 100\}$ and
$t \in \{0, 10\}$ are chosen by stratified 3-fold CV (study labels kept) on the mean worst-study validation log-loss;
$\hat G$, $\pi$ and the preprocessing are re-estimated inside every inner fold.

**Formal properties** (checked numerically in Section 3).
1. *Posterior-precision interpretation.* If $\beta_j \mid R_j \sim N(0, \tau_j^{-1})$ with $\tau_j = \lambda(1 + \kappa R_j)$ and $R_j$ the
   reversal indicator, then $\mu_j = E[\tau_j \mid z_j, G]$: EBRR is generalised ridge with the posterior-mean prior precision.
2. *Bayes optimality of the reversal score.* For known $G$, ranking by $\pi_j$ maximises the expected number of true
   reversals among any $k$ selected features, and the calls $\{\pi_j > 1/2\}$ minimise the expected misclassification count;
   the Bayesian FDR of the set $\{\pi_j > u\}$ is estimated by the mean of $1 - \pi_j$ over that set.
3. *Convexity and uniqueness* (as in v1): for $t \ge 0$ and all $\mu_j > 0$ the objective is strictly convex and coercive.
4. *Nesting.* $\kappa = 0$ gives the tilted ridge, and $\kappa = 0, t = 0$ with one study gives class-balanced ridge, so the
   validation grid always contains the ridge-type baseline (the method can choose not to use reversal information).
5. *Penalty bounds.* $\lambda \le \mu_j \le \lambda(1 + \kappa)$ and $|\hat\beta_j| \le \sqrt{2\log 2/\mu_j}$.

**Relation to v1 (IWR).** v1 used a per-feature intersection-union test $\rho_j$, whose power was low (about 0.08 for a
reversal of 0.5 sd with 30 samples per study), so on real data the invariance weight was almost always inactive. The
ablation `IUT-Ridge` keeps everything of EBRR but replaces $\pi_j$ by $1 - \rho_j$.

**Protocol.** Leave one study out on six real tasks (gene expression on several microarray platforms and gut
metagenomics), with two preprocessing modes: inductive (raw) and label-free per-study standardisation (transductive).
Outer test data never enter any fitting step. Plus: a real-data reversal atlas with a permutation null, an
empirical-Bayes calibration study, and a permuted-label leakage control.

**Run time.** All preprocessing and inner folds are computed once per outer split and shared by every method.
Nothing is written to disk; the last cell prints a JSON summary.

## Step 0 — Configuration
### 0.1 Packages
"""

# Paper: Packages (Python, NumPy, SciPy, scikit-learn; Sec. 6)
import subprocess, sys

try:
    import rdata  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdata"], check=True)

import bz2, hashlib, json, os, platform, time, urllib.request, warnings
from functools import reduce

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
if "ipykernel" not in sys.modules and not hasattr(sys, "ps1"):
    matplotlib.use("Agg")                      # non-interactive when run as a script: figures never block
import matplotlib.pyplot as plt
FIG_DIR = os.environ.get("FIG_DIR")


def show_figure(name):
    """Display the current figure in a notebook; save it to FIG_DIR as PNG if that variable is set."""
    if FIG_DIR:
        os.makedirs(FIG_DIR, exist_ok=True)
        plt.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=200, bbox_inches="tight")
    if matplotlib.get_backend().lower() == "agg":
        plt.close()
    else:
        plt.show()
import rdata
import sklearn
from joblib import Parallel, delayed
from scipy import stats
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

r"""### 0.2 Run settings and tuning grids
`seeds = 3` inner-fold repetitions (Sec. 6.2); `n_null = 50` atlas permutations (Sec. 6.5); `REV_C = 0.2` is the reversal tolerance $c$ (Definition 1); `KAPPAS`, `TILTS`, `LAMS` are the grids of Sec. 5.3.
"""

# Paper: Run level and grids: kappa in {0,10,100}, t in {0,10}, lambda path of Sec. 5.3
RUN_LEVEL = os.environ.get("RUN_LEVEL", "full")          # "full" for reported results, "quick" for a smoke test
LEVELS = {"quick": dict(seeds=1, n_null=5, cal_reps=1, n_boot_auc=100, sets=["prostate-NvsP", "t2d-metagenome"]),
          "full": dict(seeds=3, n_null=50, cal_reps=6, n_boot_auc=500, sets=None)}
C = LEVELS[RUN_LEVEL]
N_JOBS, ALPHA, ROPE, REF = -1, 0.05, 0.01, "EBRR"
P_KEEP, CLIP, REV_C = 2000, 4.0, 0.2
KAPPAS, TILTS = (0.0, 10.0, 100.0), (0.0, 10.0)
LAMS = (1000.0, 300.0, 100.0, 30.0, 10.0, 3.0, 1.0, 0.3)

pd.set_option("display.width", 240)
pd.set_option("display.max_columns", 40)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False})
T_ALL = time.time()
print(f"python {platform.python_version()} | numpy {np.__version__} | scikit-learn {sklearn.__version__} | "
      f"cores {os.cpu_count()} | RUN_LEVEL = {RUN_LEVEL}")

r"""## Step 1 — Data (Section 6.1, Table 1)
### 1.1 Download helpers and label-free study standardisation
Files are read from fixed commits and verified by SHA-256. `study_standardise` is the transductive preprocessing mode of Sec. 6.2 (per-study median/MAD, no labels).
"""

# Paper: Sec. 6.1 data sources; Sec. 6.2 transductive mode
URL = {
    "prostate": "https://raw.githubusercontent.com/cran/MetaPCA/2f612fc3d571bbd1722ad4e9b64c94aca943d2d5/data/prostate.rda",
    "brain": "https://raw.githubusercontent.com/cran/MetaQC/b45237c99ea833b33c5fd7203f374925b935fbae/data/brain.rda",
    "autism": "https://raw.githubusercontent.com/cran/bapred/e24720be3c6f82c2d5422ae97a8f12f5edc15adc/data/autism.rda",
    "t2d": "https://raw.githubusercontent.com/SegataLab/metaml/52fbd54a3bf97569be9c54864fc8c6be445a9d8d/data/abundance.txt.bz2",
}
CHECKSUMS = {}


def _download(url, retries=3):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                raw = r.read()
            CHECKSUMS[url.rsplit("/", 1)[-1]] = hashlib.sha256(raw).hexdigest()
            return raw
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(5)


def load_rdata(url):
    return rdata.conversion.convert(rdata.parser.parse_data(_download(url)))


def study_standardise(X, study):
    """Unsupervised per-study median/MAD standardisation (no labels; applied identically to every method)."""
    Z = np.empty_like(X, dtype=float)
    for s in np.unique(study):
        m = study == s
        med = np.median(X[m], axis=0)
        mad = 1.4826 * np.median(np.abs(X[m] - med), axis=0)
        sd = X[m].std(axis=0)
        Z[m] = (X[m] - med) / np.where(mad > 1e-8, mad, np.where(sd > 1e-8, sd, 1.0))
    return np.clip(Z, -10, 10)


def stack_studies(mats, labels, positive, negative):
    X, y, st = [], [], []
    for name, M in mats.items():
        lab = np.asarray(labels[name]).astype(str)
        keep = np.isin(lab, [positive, negative])
        X.append(np.asarray(M, float)[:, keep].T)
        y.append((lab[keep] == positive).astype(int))
        st += [name] * int(keep.sum())
    return np.vstack(X), np.concatenate(y), np.array(st)

r"""### 1.2 Prostate (two comparisons, 4 studies, 3 platforms) and glioma (6 studies, 249 common genes)"""

# Paper: Table 1 rows prostate-NvsP, prostate-PvsM, glioma-AAvsGBM
MS_RAW, MS_DESC = {}, {}
pr = load_rdata(URL["prostate"])["prostate"]
mats, labs = {k: v.values for k, v in pr.items()}, {k: v.coords["dim_1"].values for k, v in pr.items()}
MS_RAW["prostate-NvsP"] = stack_studies(mats, labs, "Primary", "Normal")
MS_RAW["prostate-PvsM"] = stack_studies(mats, labs, "Metastasis", "Primary")
MS_DESC["prostate-NvsP"] = "normal vs primary prostate tumour; 4 studies, 3 platforms"
MS_DESC["prostate-PvsM"] = "primary vs metastatic prostate tumour; same 4 studies"
br = {k: v for k, v in load_rdata(URL["brain"])["brain"].items() if k != "Yamanaka"}
genes = sorted(reduce(set.intersection, [set(v.coords["dim_0"].values.astype(str)) for v in br.values()]))
mats = {k: v.values[[list(v.coords["dim_0"].values.astype(str)).index(g) for g in genes]] for k, v in br.items()}
MS_RAW["glioma-AAvsGBM"] = stack_studies(mats, {k: v.coords["dim_1"].values for k, v in br.items()}, "2", "1")
MS_DESC["glioma-AAvsGBM"] = f"anaplastic astrocytoma vs glioblastoma; 6 studies, {len(genes)} common genes"

r"""### 1.3 Autism (4 processing batches)"""

# Paper: Table 1 row autism-batch
au = load_rdata(URL["autism"])
MS_RAW["autism-batch"] = (np.asarray(au["X"], float), (np.asarray(au["y"]).astype(str) == "2").astype(int),
                          np.array(["batch" + b for b in np.asarray(au["batch"]).astype(str)]))
MS_DESC["autism-batch"] = "autism vs control, lymphoblast expression; 4 processing batches"

r"""### 1.4 Type-2 diabetes metagenome (3 cohorts)
Species with prevalence below 5% are removed; abundances are transformed to $\log_{10}(A + 10^{-3})$.
"""

# Paper: Table 1 row t2d-metagenome
rows = [line.split("\t") for line in bz2.decompress(_download(URL["t2d"])).decode().split("\n") if line]
tab = {r[0]: r[1:] for r in rows}
ds, dis = np.array(tab["dataset_name"]), np.array(tab["disease"])
keep = np.isin(ds, ["t2dmeta_long", "t2dmeta_short", "WT2D"]) & np.isin(dis, ["t2d", "n"])
species = [k for k in tab if k.startswith("k__") and "|s__" in k and "|t__" not in k]
A = np.array([tab[k] for k in species], float).T[keep]
A = A[:, (A > 0).mean(0) >= 0.05]                       # unsupervised prevalence filter
cohort = {"t2dmeta_long": "China-I", "t2dmeta_short": "China-II", "WT2D": "Europe"}
MS_RAW["t2d-metagenome"] = (np.log10(A + 1e-3), (dis[keep] == "t2d").astype(int), np.array([cohort[d] for d in ds[keep]]))
MS_DESC["t2d-metagenome"] = "type-2 diabetes vs control, gut metagenome species; 3 cohorts"

r"""### 1.5 Liver cirrhosis (4 sex × age environments within one study)"""

# Paper: Table 1 row cirrhosis-sex-age
qm = ds == "Quin_gut_liver_cirrhosis"                    # non-batch environments: sex x age group in one study
age = np.array(tab["age"])[qm].astype(float)
A = np.array([tab[k] for k in species], float).T[qm]
A = A[:, (A > 0).mean(0) >= 0.05]
MS_RAW["cirrhosis-sex-age"] = (np.log10(A + 1e-3), (dis[qm] == "cirrhosis").astype(int),
                               np.char.add(np.array(tab["gender"])[qm], np.where(age > np.median(age), "-older", "-younger")))
MS_DESC["cirrhosis-sex-age"] = "liver cirrhosis vs control, gut metagenome; 4 sex x age environments within one study"
del pr, br, au, rows, tab, A, age

r"""### 1.6 Assemble both preprocessing modes and print Table 1"""

# Paper: Output: Table 1 and SHA-256 checksums
SETS = C["sets"] or list(MS_RAW)
MS = {"study-std": {k: (study_standardise(X, s), y, s) for k, (X, y, s) in MS_RAW.items()},
      "raw": {k: (X, y, s) for k, (X, y, s) in MS_RAW.items()}}
MS_TAB = pd.DataFrame([dict(dataset=k, n=len(y), p=X.shape[1], n_pos=int(y.sum()), studies=len(np.unique(s)),
                            sizes="; ".join(f"{u}: {int((s == u).sum())} ({int(y[s == u].sum())}+)" for u in np.unique(s)),
                            description=MS_DESC[k]) for k, (X, y, s) in MS_RAW.items()])
print("MULTI-STUDY COLLECTIONS (known environments)\n" + MS_TAB.to_string(index=False))
print("\nSHA-256 of every downloaded file")
for _f, _h in sorted(CHECKSUMS.items()):
    print(f"  {_f:<28s} {_h}")

r"""## Step 2 — Building blocks
### 2.1 Label-free robust scaling
Median/MAD $z$-score winsorised at ±4, fitted on training data only (Sec. 6.2).
"""

# Paper: Sec. 6.2 robust scaling (applied to every method)
def expit(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


class RobustPrep:
    """Label-free: keep the p_keep features with the largest MAD, robust z-score, winsorise at +-clip."""

    def __init__(self, p_keep=P_KEEP, clip=CLIP):
        self.p_keep, self.clip = p_keep, clip

    def fit(self, X):
        med = np.median(X, axis=0)
        mad = 1.4826 * np.median(np.abs(X - med), axis=0)
        scale = np.where(mad > 1e-8, mad, X.std(axis=0))
        self.idx_ = np.sort(np.argsort(-scale, kind="stable")[: min(self.p_keep, X.shape[1])])
        self.med_, self.scale_ = med[self.idx_], np.maximum(scale[self.idx_], 1e-8)
        return self

    def transform(self, X):
        return np.clip((X[:, self.idx_] - self.med_) / self.scale_, -self.clip, self.clip)

r"""### 2.2 Welch statistics and per-study normal scores (Eqs. 1–2)
$z_{je} = \Phi^{-1}(F_{\nu_{je}}(T_{je}))$ and $s_e = (1/n_{1e} + 1/n_{0e})^{1/2}$; studies with fewer than three samples per class are skipped.
"""

# Paper: Eq. (1) normal scores; s_e of Eq. (2)
def welch_env(Z, y):
    """Welch statistic and Welch-Satterthwaite degrees of freedom of the class-mean difference, per feature."""
    a, b = Z[y == 1], Z[y == 0]
    v1, v0 = a.var(0, ddof=1) / len(a), b.var(0, ddof=1) / len(b)
    v = v1 + v0 + 1e-12
    nu = v ** 2 / (v1 ** 2 / (len(a) - 1) + v0 ** 2 / (len(b) - 1) + 1e-300)
    return (a.mean(0) - b.mean(0)) / np.sqrt(v), np.clip(nu, 1.0, None)


def welch_t(Z, y):
    return welch_env(Z, y)[0]


def study_scores(Z, y, env, min_per_class=3):
    """Normal scores z_je = Phi^{-1}(F_nu(T_je)) of the per-study Welch statistics (p x E), and the per-study
    factors sqrt(1/n1 + 1/n0) that convert z to a standardised mean difference. Studies with fewer than
    min_per_class samples in a class are skipped."""
    envs = [e for e in np.unique(env) if min(np.sum((env == e) & (y == c)) for c in (0, 1)) >= min_per_class]
    Zs, sc = [], []
    for e in envs:
        m = env == e
        t, nu = welch_env(Z[m], y[m])
        Zs.append(stats.norm.ppf(np.clip(stats.t.cdf(t, nu), 1e-12, 1 - 1e-12)))
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        sc.append(np.sqrt(1.0 / n1 + 1.0 / n0))
    return (np.array(Zs).T if Zs else np.zeros((Z.shape[1], 0))), np.array(sc)

r"""### 2.3 Empirical-Bayes reversal probabilities (Eqs. 3–7, Proposition 1)
Atom set of Eq. (4) (data points, halves, coordinate projections, origin); NPMLE weights of Eq. (5) by the EM iteration of Eq. (6); reversal set $\mathcal{R}_c$ of Eq. (2); posterior $\pi_j$ and prior mass $\hat\rho$ of Eq. (7).
"""

# Paper: Eqs. (3)-(7): multivariate NPMLE by EM, posterior reversal probability
def eb_reversal(Zm, scale, c=REV_C, n_atoms=300, iters=500, tol=1e-7, seed=0, return_all=False):
    """Empirical-Bayes posterior probability of a practical cross-study sign reversal.
    Zm: p x E normal scores, z_j ~ N(theta_j, I_E), theta_j ~ G.  G is estimated by the multivariate Kiefer-Wolfowitz
    NPMLE on a fixed atom set (data points, their halves, their coordinate projections and the origin) by EM.
    An atom is a reversal if its standardised mean difference exceeds c in one study and is below -c in another.
    Returns pi_j = P(reversal_j | z_j, G_hat) (and, if requested, the prior reversal mass and the EM log-likelihood path)."""
    p, E = Zm.shape
    if E < 2:
        out = np.zeros(p)
        return (out, 0.0, [], 0) if return_all else out
    rng = np.random.default_rng(seed)
    base = Zm[rng.choice(p, min(n_atoms, p), replace=False)]
    parts = [base, 0.5 * base, np.zeros((1, E))]
    for e in range(E):
        a = base.copy()
        a[:, e] = 0.0
        parts.append(a)
    At = np.unique(np.vstack(parts), axis=0)
    D = Zm @ At.T - 0.5 * (At * At).sum(1)[None]
    shift = D.max(1, keepdims=True)
    L = np.exp(D - shift)
    w = np.full(len(At), 1.0 / len(At))
    ll = []
    for _ in range(iters):
        den = L @ w
        ll.append(float(np.log(den).sum() + shift.sum()))
        w_new = w * (L.T @ (1.0 / den)) / p
        done = np.abs(w_new - w).max() < tol
        w = w_new
        if done:
            break
    post = L * w
    post /= post.sum(1, keepdims=True)
    smd = At * scale[None]
    rev = ((smd.max(1) > c) & (smd.min(1) < -c)).astype(float)
    pi = post @ rev
    return (pi, float(w @ rev), ll, len(At)) if return_all else pi

r"""### 2.4 Intersection–union reversal test (Remark 1; `IUT-Ridge` ablation)"""

# Paper: Remark 1: Sidak across studies, intersection-union over signs
def iut_rho(Zm):
    """v1 statistic: Sidak across studies, intersection-union over the two signs (normal approximation)."""
    p, E = Zm.shape
    if E < 2:
        return np.ones(p)
    sid = lambda P: 1.0 - (1.0 - P.min(1)) ** E
    return np.maximum(sid(stats.norm.cdf(Zm)), sid(stats.norm.sf(Zm)))

r"""### 2.5 Class-balanced weights within each study (Sec. 5.1)
$a_i = 1/(n_{y_i e}\, m_e)$, so each study's weights sum to one.
"""

# Paper: Sec. 5.1 weights a_i
def group_weights(y, groups):
    """Class-balanced sample weights within each group; every group sums to one."""
    a = np.zeros(len(y))
    for g in np.unique(groups):
        m = groups == g
        cls = np.unique(y[m])
        for c in cls:
            mc = m & (y == c)
            a[mc] = 1.0 / (mc.sum() * len(cls))
    return a

r"""### 2.6 Tilted-risk ridge-logistic solver (Eqs. 9–10, Lemma 1)
$T_t = t^{-1}\log\sum_e p_e e^{tR_e}$ plus $\tfrac12\sum_j \mu_j\beta_j^2$, minimised by L-BFGS-B with the analytic gradient. The `vrex` option is the V-REx baseline of Table 2.
"""

# Paper: Eqs. (9)-(10): tilted study risk + feature-specific ridge; V-REx variant
class GroupRiskLogistic:
    """Ridge-penalised logistic model under a group risk (L-BFGS-B, analytic gradient):
        min_{b, beta}  G(R_1, ..., R_E) + 1/2 sum_j mu_j beta_j^2,   R_e = class-balanced logistic risk of group e.
      risk='tilted':  G = (1/t) log sum_e p_e exp(t R_e)  (t = 0: sum_e p_e R_e); convex.
      risk='vrex'  :  G = sum_e p_e R_e + gamma * sum_e p_e (R_e - Rbar)^2  (Krueger et al. 2021)."""

    def __init__(self, mu, t=0.0, risk="tilted", gamma=0.0, max_iter=1000, tol=1e-7):
        self.mu, self.t, self.risk, self.gamma, self.max_iter, self.tol = mu, t, risk, gamma, max_iter, tol

    def _objective(self, w, Z, y):
        b, beta = w[0], w[1:]
        u = Z @ beta + b
        sig = expit(u)
        R = np.bincount(self.gi_, weights=self.a_ * (np.logaddexp(0.0, u) - y * u), minlength=len(self.p_))
        p = self.p_
        if self.risk == "tilted" and self.t > 0:
            s = np.log(p) + self.t * R
            m = s.max()
            q = np.exp(s - m)
            f = (m + np.log(q.sum())) / self.t
            q /= q.sum()
        elif self.risk == "vrex":
            Rbar = float(p @ R)
            f = Rbar + self.gamma * float(p @ (R - Rbar) ** 2)
            q = p + 2.0 * self.gamma * p * (R - Rbar)
        else:
            q, f = p, float(p @ R)
        r = q[self.gi_] * self.a_ * (sig - y)
        return f + 0.5 * float(np.sum(self.mu_ * beta * beta)), np.r_[r.sum(), Z.T @ r + self.mu_ * beta]

    def fit(self, Z, y, groups=None, warm=None):
        n, p = Z.shape
        groups = np.zeros(n, int) if groups is None else np.asarray(groups)
        _, self.gi_ = np.unique(groups, return_inverse=True)
        self.p_ = np.bincount(self.gi_) / n
        self.a_ = group_weights(y, groups)
        self.mu_ = np.broadcast_to(np.asarray(self.mu, float), (p,))
        w0 = np.zeros(p + 1) if warm is None else warm
        yf = y.astype(float)
        res = minimize(self._objective, w0, args=(Z, yf), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=self.max_iter, gtol=self.tol, ftol=1e-12))
        if not res.success:
            res = minimize(self._objective, res.x, args=(Z, yf), jac=True, method="L-BFGS-B",
                           options=dict(maxiter=5 * self.max_iter, gtol=self.tol, ftol=1e-14))
        self.w_, self.grad_norm_ = res.x, float(np.max(np.abs(res.jac)))
        self.n_iter_ = int(res.nit)
        self.converged_ = bool(res.success or self.grad_norm_ <= 1e-5)
        self.b_, self.beta_ = res.x[0], res.x[1:]
        return self

    def predict_proba(self, Z):
        return expit(Z @ self.beta_ + self.b_)

r"""### 2.7 Validation criterion (Sec. 5.3)
Worst study-wise class-balanced log-loss over validation studies with at least two samples per class; `select` takes the smallest mean over folds.
"""

# Paper: Sec. 5.3 worst-study validation criterion
def balanced_logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.mean([ll[y == c].mean() for c in np.unique(y)]))


def worst_study_loss(y, p, groups):
    """Worst balanced log-loss over validation studies with >= 2 samples per class (else the pooled loss)."""
    vals = [balanced_logloss(y[groups == g], p[groups == g]) for g in np.unique(groups)
            if min(np.bincount(y[groups == g], minlength=2)) >= 2]
    return max(vals) if len(vals) >= 2 else balanced_logloss(y, p)


def select(val):
    return min(val, key=lambda k: np.mean(val[k]))

r"""## Step 3 — Numerical checks (Section 7.1)
### 3.1 Solver: analytic gradient vs finite differences
"""

# Paper: Sec. 7.1: gradient relative error ~1e-10, convergence
def finite_difference_check(model, Z, y, groups, h=1e-6, n_coords=25, seed=0):
    model.fit(Z, y, groups)
    rng = np.random.default_rng(seed)
    w = model.w_ + rng.normal(scale=0.1, size=model.w_.shape)
    _, g = model._objective(w, Z, y.astype(float))
    idx = rng.choice(len(w), n_coords, replace=False)
    fd = np.array([(model._objective(w + h * e, Z, y.astype(float))[0] - model._objective(w - h * e, Z, y.astype(float))[0])
                   / (2 * h) for e in np.eye(len(w))[idx]])
    return float(np.linalg.norm(g[idx] - fd) / max(1.0, np.linalg.norm(fd)))


_r = np.random.default_rng(0)
_Z = _r.normal(size=(80, 40))
_y = (_Z[:, 0] - _Z[:, 1] + _r.normal(size=80) > 0).astype(int)
_g = _r.integers(0, 3, 80)
_mu = np.r_[np.full(20, 0.1), np.full(20, 3.0)]
UNIT = {}
for _name, _kw in {"tilted t=0": dict(t=0.0), "tilted t=10": dict(t=10.0), "V-REx g=10": dict(risk="vrex", gamma=10.0)}.items():
    _m = GroupRiskLogistic(_mu, **_kw)
    UNIT[_name] = dict(grad_rel_error=finite_difference_check(_m, _Z, _y, _g), max_abs_grad=_m.grad_norm_,
                       converged=_m.converged_)
UNIT = pd.DataFrame(UNIT).T
print("Solver unit checks\n" + UNIT.to_string(float_format=lambda v: f"{v:.2e}"))
assert (UNIT.grad_rel_error.astype(float) < 1e-5).all() and UNIT.converged.astype(bool).all()

r"""### 3.2 Formal properties
Labels printed by the code map to the paper as follows: `P1` → Proposition 3 (posterior expected penalty); `EB EM log-likelihood monotone` and the toy rows → Proposition 1; `P4` → Proposition 6 (nesting); `P5` → Proposition 5 (shrinkage bound); `P3` → Proposition 4 (strict convexity).
"""

# Paper: Sec. 7.1: Propositions 1, 3, 4, 5, 6
THEORY = {}
_rng = np.random.default_rng(1)
# P1: mu_j = lambda (1 + kappa pi_j) equals the posterior mean of tau_j = lambda (1 + kappa R_j)
_pi = _rng.uniform(size=5000)
_R = _rng.random((400, 5000)) < _pi                       # draws of R_j | data
THEORY["P1 max |mean_draws tau - lambda(1+kappa pi)| / lambda (MC, 400 draws)"] = round(float(
    np.abs((1 + 30.0 * _R).mean(0) - (1 + 30.0 * _pi)).max() / 31.0), 4)
# EB: EM log-likelihood is non-decreasing
_Zm = np.c_[_rng.normal(0, 1, (1500, 3))] + np.r_[np.zeros((1000, 3)), np.tile([2.0, 2.0, -2.0], (500, 1))]
_pi_t, _prior, _ll, _ = eb_reversal(_Zm, np.full(3, 0.3), return_all=True)
THEORY["EB EM log-likelihood monotone (max decrease)"] = float(max(0.0, -np.min(np.diff(_ll))))
THEORY["EB toy: prior reversal mass (truth 1/3)"] = round(_prior, 3)
THEORY["EB toy: mean pi on reversing / null rows"] = [round(float(_pi_t[1000:].mean()), 3), round(float(_pi_t[:1000].mean()), 3)]
# P4: kappa = 0, t = 0, one study == sklearn class-balanced ridge
_Zt = _rng.normal(size=(120, 30))
_yt = (_Zt[:, :3].sum(1) + _rng.normal(size=120) > 0).astype(int)
_ours = GroupRiskLogistic(1.0, t=0.0, tol=1e-10).fit(_Zt, _yt)
_skl = LogisticRegression(C=1.0 / len(_yt), class_weight="balanced", tol=1e-12, max_iter=100000).fit(_Zt, _yt)
THEORY["P4 kappa=0, t=0 == sklearn class-balanced ridge (max |coef diff|)"] = float(np.max(np.abs(_ours.beta_ - _skl.coef_.ravel())))
# P5: shrinkage bound
_gt = _rng.integers(0, 3, 120)
_pi5 = _rng.uniform(size=30)
_ok = True
for lam in (0.3, 3.0, 30.0):
    for t in (0.0, 10.0):
        mu = lam * (1 + 100.0 * _pi5)
        b = GroupRiskLogistic(mu, t=t).fit(_Zt, _yt, _gt).beta_
        _ok &= bool(np.all(np.abs(b) <= np.sqrt(2 * np.log(2) / mu) + 1e-8))
THEORY["P5 |beta_j| <= sqrt(2 log 2 / mu_j)"] = _ok
# P3: strict midpoint convexity
_E = GroupRiskLogistic(_rng.uniform(0.5, 3.0, 30), t=10.0).fit(_Zt, _yt, _gt)
_F = lambda w: _E._objective(w, _Zt, _yt.astype(float))[0]
THEORY["P3 midpoint convexity violations / 500"] = int(sum(
    _F(0.5 * (w1 + w2)) >= 0.5 * (_F(w1) + _F(w2)) - 1e-12
    for w1, w2 in ((_rng.normal(size=31), _rng.normal(size=31)) for _ in range(500))))
assert THEORY["EB EM log-likelihood monotone (max decrease)"] < 1e-6 and THEORY["P5 |beta_j| <= sqrt(2 log 2 / mu_j)"] \
    and THEORY["P3 midpoint convexity violations / 500"] == 0 \
    and THEORY["P4 kappa=0, t=0 == sklearn class-balanced ridge (max |coef diff|)"] < 1e-4, "formal-property check failed"
print("Formal-property checks\n" + "\n".join(f"  {k}: {v}" for k, v in THEORY.items()))

r"""## Step 4 — Methods (Algorithm 1, Table 2)
### 4.1 Shared per-split context
Inner stratified 3-fold split with study labels kept; preprocessing refitted inside every inner fold; reversal weights cached per fold (Algorithm 1, lines 1–4).
"""

# Paper: Algorithm 1 lines 1-4
class Context:
    """Everything a method may use for one outer split, computed once and shared by all methods:
    stratified 3-fold inner folds (study labels kept), label-free preprocessing refitted on every inner training fold,
    and the outer-training preprocessing applied to the held-out study."""

    def __init__(self, Xtr, ytr, st_tr, Xte, seed):
        self.y, self.st = ytr, np.unique(st_tr, return_inverse=True)[1]
        self.seed = seed
        self.inner = []
        for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(Xtr, ytr):
            pre = RobustPrep().fit(Xtr[a])
            self.inner.append(dict(tr=a, va=b, Ztr=pre.transform(Xtr[a]), Zva=pre.transform(Xtr[b])))
        pre = RobustPrep().fit(Xtr)
        self.Z, self.Zte = pre.transform(Xtr), pre.transform(Xte)
        self._cache = {}

    def reversal(self, key, which):
        """Reversal weight (pi for 'eb', 1 - rho for 'iut') on fold key ('final' or inner index); cached."""
        ck = (key, which)
        if ck not in self._cache:
            if key == "final":
                Z, y, st = self.Z, self.y, self.st
            else:
                f = self.inner[key]
                Z, y, st = f["Ztr"], self.y[f["tr"]], self.st[f["tr"]]
            Zm, sc = study_scores(Z, y, st)
            self._cache[ck] = eb_reversal(Zm, sc, seed=self.seed) if which == "eb" else 1.0 - iut_rho(Zm)
        return self._cache[ck]

r"""### 4.2 EBRR (proposed) and its ablations
$\mu_j = \lambda(1 + \kappa\pi_j)$; grid over $(\kappa, t, \lambda)$ with warm starts; final refit on all training studies (Algorithm 1, lines 5–10).
"""

# Paper: Algorithm 1 lines 5-10; Eq. (10)
class EBRR:
    """Empirical-Bayes reversal-penalised tilted ridge (proposed). which='eb' (pi_j) or 'iut' (1 - rho_j, v1 test)."""

    def __init__(self, which="eb", kappas=KAPPAS, tilts=TILTS, lams=LAMS):
        self.which, self.kappas, self.tilts, self.lams = which, kappas, tilts, lams

    def run(self, ctx):
        val = {}
        for k, f in enumerate(ctx.inner):
            w = ctx.reversal(k, self.which)
            ytr, gtr = ctx.y[f["tr"]], ctx.st[f["tr"]]
            for kap in self.kappas:
                for t in self.tilts:
                    warm = None
                    for lam in self.lams:
                        m = GroupRiskLogistic(lam * (1 + kap * w), t=t).fit(f["Ztr"], ytr, gtr, warm)
                        warm = m.w_
                        val.setdefault((kap, t, lam), []).append(
                            worst_study_loss(ctx.y[f["va"]], m.predict_proba(f["Zva"]), ctx.st[f["va"]]))
        kap, t, lam = self.best_ = select(val)
        w = ctx.reversal("final", self.which)
        self.model_ = GroupRiskLogistic(lam * (1 + kap * w), t=t).fit(ctx.Z, ctx.y, ctx.st)
        self.info_ = dict(kappa=kap, tilt=t, lam=lam, mean_w=float(w.mean()), converged=self.model_.converged_,
                          grad_norm=self.model_.grad_norm_)
        return ctx.Zte @ self.model_.beta_ + self.model_.b_

r"""### 4.3 VREx-Ridge (Table 2)"""

# Paper: Table 2: VREx-Ridge
class VREx:
    def __init__(self, gammas=(0.1, 1.0, 10.0), lams=(1000.0, 100.0, 10.0, 1.0)):
        self.gammas, self.lams = gammas, lams

    def run(self, ctx):
        val = {}
        for f in ctx.inner:
            for g in self.gammas:
                warm = None
                for lam in self.lams:
                    m = GroupRiskLogistic(lam, risk="vrex", gamma=g).fit(f["Ztr"], ctx.y[f["tr"]], ctx.st[f["tr"]], warm)
                    warm = m.w_
                    val.setdefault((g, lam), []).append(worst_study_loss(ctx.y[f["va"]], m.predict_proba(f["Zva"]), ctx.st[f["va"]]))
        g, lam = select(val)
        self.model_ = GroupRiskLogistic(lam, risk="vrex", gamma=g).fit(ctx.Z, ctx.y, ctx.st)
        self.info_ = dict(converged=self.model_.converged_, grad_norm=self.model_.grad_norm_)
        return ctx.Zte @ self.model_.beta_ + self.model_.b_

r"""### 4.4 GroupDRO-Ridge (Table 2)"""

# Paper: Table 2: GroupDRO-Ridge (tilt t = 10)
class GroupDRO:
    """Tilted (t = 10) ridge-logistic on all features; lambda by the same inner CV (worst validation study)."""

    def run(self, ctx):
        val = {}
        for f in ctx.inner:
            warm = None
            for lam in LAMS:
                m = GroupRiskLogistic(lam, t=10.0).fit(f["Ztr"], ctx.y[f["tr"]], ctx.st[f["tr"]], warm)
                warm = m.w_
                val.setdefault(lam, []).append(worst_study_loss(ctx.y[f["va"]], m.predict_proba(f["Zva"]), ctx.st[f["va"]]))
        self.model_ = GroupRiskLogistic(select(val), t=10.0).fit(ctx.Z, ctx.y, ctx.st)
        self.info_ = dict(converged=self.model_.converged_, grad_norm=self.model_.grad_norm_)
        return ctx.Zte @ self.model_.beta_ + self.model_.b_

r"""### 4.5 Ridge-LR and Lasso-LR (Table 2)"""

# Paper: Table 2: Ridge-LR, Lasso-LR
class SkLogit:
    """Pooled class-balanced logistic regression, ridge or lasso; C by inner CV on pooled balanced log-loss."""
    GRIDS = {"ridge": np.logspace(-5, -1, 8), "lasso": np.logspace(-2, 1, 10)}

    def __init__(self, kind):
        self.kind = kind

    def _est(self, Cv):
        if self.kind == "lasso":
            return LogisticRegression(penalty="l1", solver="liblinear", C=Cv, class_weight="balanced", max_iter=500)
        return LogisticRegression(C=Cv, class_weight="balanced", max_iter=2000)

    def run(self, ctx):
        val = {}
        for f in ctx.inner:
            for Cv in self.GRIDS[self.kind]:
                m = self._est(Cv).fit(f["Ztr"], ctx.y[f["tr"]])
                val.setdefault(Cv, []).append(balanced_logloss(ctx.y[f["va"]], m.predict_proba(f["Zva"])[:, 1]))
        self.model_ = self._est(select(val)).fit(ctx.Z, ctx.y)
        self.info_ = {}
        return self.model_.decision_function(ctx.Zte)

r"""### 4.6 MetaFilter-Ridge (Table 2)"""

# Paper: Table 2: MetaFilter-Ridge
class MetaFilter:
    """Features ranked by the smallest |t| across studies among sign-consistent features (maxP), then ridge-logistic;
    (M, C) by inner CV on the worst validation study."""
    Ms, Cs = (10, 25, 50, 100), (1e-2, 1e-1, 1.0, 10.0)

    @staticmethod
    def _order(Z, y, st):
        T = np.array([welch_t(Z[st == e], y[st == e]) for e in np.unique(st) if min(np.bincount(y[st == e], minlength=2)) >= 3])
        if len(T) == 0:
            return np.argsort(-np.abs(welch_t(Z, y)), kind="stable")
        return np.argsort(-(np.abs(T).min(0) * np.all(np.sign(T) == np.sign(T[0]), axis=0)), kind="stable")

    def run(self, ctx):
        val = {}
        for f in ctx.inner:
            o = self._order(f["Ztr"], ctx.y[f["tr"]], ctx.st[f["tr"]])
            for M in self.Ms:
                for Cv in self.Cs:
                    m = LogisticRegression(C=Cv, class_weight="balanced", max_iter=2000).fit(f["Ztr"][:, o[:M]], ctx.y[f["tr"]])
                    val.setdefault((M, Cv), []).append(worst_study_loss(ctx.y[f["va"]], m.predict_proba(f["Zva"][:, o[:M]])[:, 1], ctx.st[f["va"]]))
        M, Cv = select(val)
        o = self._order(ctx.Z, ctx.y, ctx.st)[:M]
        self.model_ = LogisticRegression(C=Cv, class_weight="balanced", max_iter=2000).fit(ctx.Z[:, o], ctx.y)
        self.info_ = {}
        return self.model_.decision_function(ctx.Zte[:, o])

r"""### 4.7 Study-Ensemble (Table 2)"""

# Paper: Table 2: Study-Ensemble
class StudyEnsemble:
    """Cross-study ensemble (Patil & Parmigiani 2018): one ridge-logistic per study (C fixed at the pooled-ridge
    choice of the inner CV), averaged with study-size weights."""

    def run(self, ctx):
        Cv = SkLogit("ridge")
        val = {}
        for f in ctx.inner:
            for c in Cv.GRIDS["ridge"]:
                m = Cv._est(c).fit(f["Ztr"], ctx.y[f["tr"]])
                val.setdefault(c, []).append(balanced_logloss(ctx.y[f["va"]], m.predict_proba(f["Zva"])[:, 1]))
        c = select(val)
        S, W = [], []
        for e in np.unique(ctx.st):
            m = ctx.st == e
            if min(np.bincount(ctx.y[m], minlength=2)) >= 5:
                S.append(Cv._est(c).fit(ctx.Z[m], ctx.y[m]).decision_function(ctx.Zte))
                W.append(m.sum())
        self.info_ = {}
        if not S:
            return Cv._est(c).fit(ctx.Z, ctx.y).decision_function(ctx.Zte)
        return np.average(S, axis=0, weights=W)

r"""### 4.8 Random forest (Table 2)"""

# Paper: Table 2: RF
class RF:
    def __init__(self, seed=0):
        self.seed = seed

    def run(self, ctx):
        self.model_ = RandomForestClassifier(300, class_weight="balanced", n_jobs=1, random_state=ctx.seed).fit(ctx.Z, ctx.y)
        self.info_ = {}
        return self.model_.predict_proba(ctx.Zte)[:, 1] - 0.5

r"""### 4.9 The eleven methods of Table 2"""

# Paper: Table 2: method registry
METHODS = {
    "EBRR":            lambda: EBRR("eb"),                                 # proposed
    "EBRR [kappa=30]": lambda: EBRR("eb", kappas=(30.0,)),                 # ablation: reversal penalty always on
    "IUT-Ridge":       lambda: EBRR("iut"),                                # ablation: v1 per-feature test instead of EB
    "Tilted-Ridge":    lambda: EBRR("eb", kappas=(0.0,)),                  # ablation: no reversal information
    "VREx-Ridge":      lambda: VREx(),
    "GroupDRO-Ridge":  lambda: GroupDRO(),
    "Study-Ensemble":  lambda: StudyEnsemble(),
    "MetaFilter-Ridge": lambda: MetaFilter(),
    "Ridge-LR":        lambda: SkLogit("ridge"),
    "Lasso-LR":        lambda: SkLogit("lasso"),
    "RF":              lambda: RF(),
}
ORDER = list(METHODS)

r"""## Step 5 — Leave-one-study-out experiment (Section 6.2)
### 5.1 Outer splits
Every study with at least five samples per class is held out (24 studies) in both preprocessing modes, three seeds each; plus within-study permuted-label controls (Sec. 6.4).
"""

# Paper: Sec. 6.2 outer splits; Sec. 6.4 leakage control
def build_tasks():
    T = []
    for mode in ("study-std", "raw"):
        for d in SETS:
            _, y, st = MS[mode][d]
            for s in np.unique(st):
                te = st == s
                if min(np.bincount(y[te], minlength=2)) < 5 or min(np.bincount(y[~te], minlength=2)) < 5:
                    continue
                for seed in range(C["seeds"]):
                    T.append(dict(mode=mode, dataset=d, study=s, seed=seed, perm=False))
    for d in SETS:                                   # permuted-label leakage control (within-study label permutation)
        _, y, st = MS["study-std"][d]
        for s in np.unique(st):
            te = st == s
            if min(np.bincount(y[te], minlength=2)) >= 5 and min(np.bincount(y[~te], minlength=2)) >= 5:
                T.append(dict(mode="study-std", dataset=d, study=s, seed=0, perm=True))
    return T

r"""### 5.2 One outer split: fit all methods, score the held-out study"""

# Paper: Sec. 6.2: AUC, balanced accuracy, Brier, log-loss
def run_task(task):
    warnings.filterwarnings("ignore")
    X, y, st = MS[task["mode"]][task["dataset"]]
    if task["perm"]:
        rng = np.random.default_rng(123)
        y = y.copy()
        for s in np.unique(st):
            m = np.flatnonzero(st == s)
            y[m] = rng.permutation(y[m])
    te = st == task["study"]
    t0 = time.time()
    ctx = Context(X[~te], y[~te], st[~te], X[te], task["seed"])
    yte, rows = y[te], []
    names = ["EBRR", "Ridge-LR"] if task["perm"] else ORDER
    for name in names:
        t1 = time.time()
        model = METHODS[name]()
        s = model.run(ctx)
        pr = np.clip(expit(s) if name != "RF" else s + 0.5, 1e-6, 1 - 1e-6)
        row = dict(**{k: task[k] for k in ("mode", "dataset", "study", "seed", "perm")}, method=name,
                   auc=roc_auc_score(yte, s), bacc=balanced_accuracy_score(yte, (s > 0).astype(int)),
                   brier=float(group_weights(yte, np.zeros(len(yte), int)) @ (pr - yte) ** 2),
                   logloss=balanced_logloss(yte, pr), time=time.time() - t1, **model.info_)
        if not task["perm"]:
            rng = np.random.default_rng(task["seed"])
            i1, i0 = np.flatnonzero(yte == 1), np.flatnonzero(yte == 0)
            bs = [roc_auc_score(yte[ix], s[ix]) for ix in
                  (np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))] for _ in range(C["n_boot_auc"]))]
            row["auc_lo"], row["auc_hi"] = np.percentile(bs, [2.5, 97.5])
        rows.append(row)
    for r in rows:
        r["task_time"] = time.time() - t0
    return rows

r"""### 5.3 Run all splits"""

# Paper: Sec. 6.2: 168 outer splits
TASKS = build_tasks()
print(f"{len(TASKS)} outer splits ({sum(not t['perm'] for t in TASKS)} benchmark + {sum(t['perm'] for t in TASKS)} "
      f"permuted-label controls), {len(ORDER)} methods")
t_start, results = time.time(), []
gen = Parallel(n_jobs=N_JOBS, return_as="generator")(delayed(run_task)(t) for t in TASKS)
for i, rows in enumerate(gen):
    results += rows
    if (i + 1) % 25 == 0 or i + 1 == len(TASKS):
        print(f"  {i + 1}/{len(TASKS)} splits  ({(time.time() - t_start) / 60:.1f} min)")
df = pd.DataFrame(results)
RUNTIME_LOSO = (time.time() - t_start) / 60
print(f"Leave-one-study-out runtime: {RUNTIME_LOSO:.1f} min")

r"""## Step 6 — Statistical tools (Section 6.4)
Holm correction, bootstrap and two-stage hierarchical bootstrap intervals, Bayesian signed-rank test (ROPE ±0.01), average ranks.
"""

# Paper: Sec. 6.4 statistical analysis
def holm(p):
    keys, adj, run = sorted(p, key=p.get), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * p[k]))
        adj[k] = run
    return adj


def boot_ci(d, n_boot=10000, seed=0):
    d = np.asarray(d, float)
    m = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def hierarchical_boot_ci(index, d, n_boot=5000, seed=0):
    """Two-stage bootstrap: resample tasks, then held-out studies within each task (95% percentile interval)."""
    tasks = np.array([i.split(" / ")[0] for i in index])
    groups = [np.asarray(d)[tasks == t] for t in np.unique(tasks)]
    rng = np.random.default_rng(seed)
    stat = [np.mean([rng.choice(groups[k], len(groups[k])).mean() for k in rng.integers(0, len(groups), len(groups))])
            for _ in range(n_boot)]
    return np.percentile(stat, [2.5, 97.5])


def bayes_signed_rank(d, rope=ROPE, n_samples=20000, seed=0):
    """Bayesian signed-rank test (Benavoli et al. 2014, 2017): posterior P(reference better / equivalent / worse)."""
    z = np.r_[0.0, np.asarray(d, float)]
    S = z[:, None] + z[None, :]
    H = lambda A: (A > 0).astype(float) + 0.5 * (A == 0)
    W = np.random.default_rng(seed).dirichlet(np.r_[0.5, np.ones(len(d))], n_samples)
    right, left = ((W @ H(S - 2 * rope)) * W).sum(1), ((W @ H(-S - 2 * rope)) * W).sum(1)
    return np.bincount(np.argmax(np.c_[right, 1.0 - right - left, left], axis=1), minlength=3) / n_samples


def compare_to(tab, ref):
    raw = {m: (1.0 if np.allclose(tab[ref], tab[m]) else
               stats.wilcoxon(tab[ref], tab[m], zero_method="zsplit").pvalue) for m in tab.columns if m != ref}
    adj, out = holm(raw), {}
    for m in raw:
        d = (tab[ref] - tab[m]).values
        lo, hi = boot_ci(d)
        hlo, hhi = hierarchical_boot_ci(tab.index, d)
        pb = bayes_signed_rank(d)
        out[m] = dict(diff=d.mean(), median=np.median(d), ci_lo=lo, ci_hi=hi, hier_lo=hlo, hier_hi=hhi,
                      p_raw=raw[m], p_holm=adj[m], wins=int((d > 1e-9).sum()), losses=int((d < -1e-9).sum()),
                      P_better=pb[0], P_equiv=pb[1], P_worse=pb[2])
    return pd.DataFrame(out).T


def avg_rank(tab):
    return tab.rank(axis=1, ascending=False, method="average").mean()


def banner(title):
    print(f"\n{'=' * 118}\n{title}\n{'=' * 118}")


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(f"{float(o):.5g}")
    if isinstance(o, (np.integer, np.bool_)):
        return int(o)
    return o


SUMMARY = dict(run_level=RUN_LEVEL, reference=REF, rope=ROPE, reversal_c=REV_C, checksums=CHECKSUMS,
               unit_checks=UNIT.astype(str).to_dict(orient="index"), theory_checks=THEORY,
               versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__))

r"""## Step 7 — Prediction results (Section 7.4)
### 7.1 Per preprocessing mode
Prints Table 6 (task means, MEAN, WORST, RANK), the per-study AUCs of Table 11, the per-mode comparison of Table 9 and the metrics of Table 10.
"""

# Paper: Tables 6, 9, 10, 11
B = df[~df.perm]
LOSO = {}
for mode in ("study-std", "raw"):
    L = B[B["mode"] == mode]
    per = L.groupby(["dataset", "study", "method"]).auc.mean().unstack()[ORDER]
    per.index = [f"{a} / {b}" for a, b in per.index]
    task_mean = L.groupby(["dataset", "study", "method"]).auc.mean().groupby(["dataset", "method"]).mean().unstack()[ORDER]
    task_worst = L.groupby(["dataset", "study", "method"]).auc.mean().groupby(["dataset", "method"]).min().unstack()[ORDER]
    chi2, pf = stats.friedmanchisquare(*[per[m] for m in ORDER])
    cmp_ = compare_to(per, REF)
    kind = "inductive: no test-study information" if mode == "raw" else "transductive: label-free standardisation of each test study"
    banner(f"LEAVE-ONE-STUDY-OUT AUC, preprocessing = '{mode}' ({kind}; {len(per)} held-out studies, {C['seeds']} seeds)")
    show = task_mean.T.copy()
    show["MEAN"], show["WORST-STUDY MEAN"], show["AVG RANK"] = show.mean(1), task_worst.mean(), avg_rank(per)
    print(show.round(3).to_string())
    print(f"\nAUC per held-out study\n{per.T.round(3).to_string()}")
    print(f"\nFriedman over held-out studies: chi2 = {chi2:.2f} (p = {pf:.3g}); held-out studies of one task share "
          "training data, so p-values are descriptive.")
    print(f"\n{REF} minus each method over {len(per)} held-out studies (hier: two-stage bootstrap over tasks and studies, "
          f"the primary interval; Bayesian signed-rank with ROPE = +-{ROPE})\n{cmp_.round(4).to_string()}")
    probs = pd.DataFrame({k: L.groupby(["dataset", "study", "method"])[k].mean().unstack()[ORDER].mean()
                          for k in ("bacc", "brier", "logloss")}).T
    print(f"\nBalanced accuracy, class-balanced Brier and log-loss (mean over held-out studies)\n{probs.round(4).to_string()}")
    LOSO[mode] = per
    SUMMARY[f"loso_{mode}"] = dict(task_mean=task_mean.T.to_dict(orient="index"), task_worst=task_worst.T.to_dict(orient="index"),
                                   per_study=per.T.to_dict(orient="index"), avg_rank=avg_rank(per).to_dict(),
                                   friedman=dict(chi2=chi2, p=pf), vs_ref=cmp_.to_dict(orient="index"),
                                   other_metrics=probs.to_dict(orient="index"))

r"""### 7.2 Pooled over both modes (Table 7)"""

# Paper: Table 7
both = pd.concat([LOSO["study-std"], LOSO["raw"]], keys=["study-std", "raw"])
both.index = [f"{a}:{b}" for a, b in both.index]
banner("POOLED OVER BOTH PREPROCESSING MODES (48 held-out-study evaluations; tasks = dataset x mode)")
cmp_b = compare_to(both, REF)
print(pd.DataFrame(dict(mean_auc=both.mean(), avg_rank=avg_rank(both))).T.round(4).to_string())
print(f"\n{REF} minus each method\n{cmp_b[['diff', 'median', 'hier_lo', 'hier_hi', 'wins', 'losses', 'p_holm', 'P_better', 'P_equiv', 'P_worse']].round(4).to_string()}")
SUMMARY["loso_pooled"] = dict(mean_auc=both.mean().to_dict(), vs_ref=cmp_b.to_dict(orient="index"))

r"""### 7.3 What validation chose (Section 7.5, Table 8), convergence and fit times (Section 7.6)"""

# Paper: Table 8; Sec. 7.6
E = B[B.method == "EBRR"]
banner("EBRR: what validation chose")
print("share of fits per chosen kappa (0 = reversal information not used)\n"
      + E.groupby("mode").kappa.value_counts(normalize=True).unstack().round(3).to_string())
print("\nshare of fits per chosen tilt\n" + E.groupby("mode").tilt.value_counts(normalize=True).unstack().round(3).to_string())
print("\nmean reversal probability pi over features, by task\n" + E.groupby(["mode", "dataset"]).mean_w.mean().unstack(0).round(4).to_string())
conv = B.dropna(subset=["converged"]).groupby("method").agg(converged=("converged", "mean"), max_grad=("grad_norm", "max"))
print("\nsolver convergence of the final fits\n" + conv.to_string(float_format=lambda v: f"{v:.3g}"))
tim = B.groupby("method").time.mean().reindex(ORDER)
print("\nmean fit time per outer split (s)\n" + tim.round(2).to_string())
SUMMARY["ebrr_choices"] = dict(kappa=E.groupby("mode").kappa.value_counts(normalize=True).unstack().to_dict(orient="index"),
                               tilt=E.groupby("mode").tilt.value_counts(normalize=True).unstack().to_dict(orient="index"))
SUMMARY["fit_time_s"] = tim.to_dict()

r"""### 7.4 Figure 2 — leave-one-study-out AUC per held-out study
Saved as `figure2_loso_auc.png` when FIG_DIR is set.
"""

# Paper: Figure 2
pick = ["EBRR", "IUT-Ridge", "Tilted-Ridge", "VREx-Ridge", "GroupDRO-Ridge", "Study-Ensemble", "Ridge-LR", "RF"]
cols = ["#1f4e79", "#7fa7cf", "#9fb7cc", "#b07aa1", "#5a9e6f", "#c9733b", "0.6", "0.25"]
fig, axes = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)
for ax, (mode, per) in zip(axes, LOSO.items()):
    x, w = np.arange(len(per)), 0.8 / len(pick)
    for i, (m, col) in enumerate(zip(pick, cols)):
        ax.bar(x + (i - len(pick) / 2 + 0.5) * w, per[m].values, w, color=col, label=m)
    ax.axhline(0.5, color="k", lw=0.5); ax.set_ylim(0.2, 1.02); ax.grid(axis="y", alpha=0.3)
    ax.set_ylabel("held-out-study AUC"); ax.set_title(f"Leave-one-study-out AUC (preprocessing: {mode})", fontsize=9)
axes[0].legend(fontsize=7, ncol=8, loc="lower left")
axes[1].set_xticks(np.arange(len(LOSO["raw"])))
axes[1].set_xticklabels([s.replace(" / ", "\n") for s in LOSO["raw"].index], rotation=60, ha="right", fontsize=6.5)
plt.tight_layout()
show_figure("figure2_loso_auc")

r"""## Step 8 — Permuted-label leakage control (Section 7.6)"""

# Paper: Sec. 7.6: expected AUC 0.5
P = df[df.perm].groupby(["dataset", "study", "method"]).auc.mean().unstack()
perm_tab = pd.DataFrame({m: dict(mean_auc=P[m].mean(), ci_lo=boot_ci(P[m])[0], ci_hi=boot_ci(P[m])[1],
                                 p_vs_half=stats.wilcoxon(P[m] - 0.5).pvalue) for m in P.columns}).T
banner("NEGATIVE CONTROL: labels permuted within every study (expected AUC 0.5; an excess would indicate leakage)")
print(perm_tab.round(4).to_string())
SUMMARY["permutation_control"] = perm_tab.to_dict(orient="index")

r"""## Step 9 — Real-data reversal atlas (Section 7.3)
### 9.1 Atlas of one task
Prior reversal mass $\hat\rho$, calls at Bayesian FDR ≤ 0.10 (Eq. 8), within-class permutation null, reversal probability by decile of pooled $|t|$, and the IUT + Benjamini–Hochberg count.
"""

# Paper: Sec. 6.5 atlas definition; Eq. (8)
def reversal_atlas(X, y, st, n_null=C["n_null"], seed=0):
    """Empirical-Bayes reversal profile of one task (all studies, label-free preprocessing): prior reversal mass,
    number of features called at estimated Bayesian FDR <= 0.10, the same under a null in which study labels are
    permuted within each class, reversal probability by decile of pooled |t|, and the v1 test count (BH 0.05)."""
    Z = RobustPrep().fit(X).transform(X)
    env = np.unique(st, return_inverse=True)[1]
    Zm, sc = study_scores(Z, y, env)
    pi, prior, _, _ = eb_reversal(Zm, sc, return_all=True)

    def bfdr_calls(p_):
        o = np.argsort(-p_)
        fdr = np.cumsum(1 - p_[o]) / np.arange(1, len(p_) + 1)
        return int((fdr <= 0.10).sum())

    rng, nul_prior, nul_calls = np.random.default_rng(seed), [], []
    for _ in range(n_null):
        pe = env.copy()
        for c in (0, 1):
            pe[y == c] = rng.permutation(env[y == c])
        Zn, scn = study_scores(Z, y, pe)
        pn, prn, _, _ = eb_reversal(Zn, scn, return_all=True)
        nul_prior.append(prn); nul_calls.append(bfdr_calls(pn))
    strength = np.abs(welch_t(Z, y))
    dec = np.minimum((stats.rankdata(strength, method="ordinal") - 1) * 10 // len(strength), 9)
    bh = stats.false_discovery_control(iut_rho(Zm), method="bh")
    return dict(prior_reversal=prior, null_prior_mean=float(np.mean(nul_prior)), null_prior_q95=float(np.quantile(nul_prior, 0.95)),
                perm_p=float((1 + np.sum(np.array(nul_prior) >= prior)) / (n_null + 1)),
                calls_bFDR10=bfdr_calls(pi), null_calls_mean=float(np.mean(nul_calls)),
                top_decile_mean_pi=float(pi[dec == 9].mean()), spearman_pi_strength=float(stats.spearmanr(pi, strength)[0]),
                iut_BH05=int((bh < 0.05).sum()), n_features=int(len(pi)), studies=int(Zm.shape[1]),
                by_decile=[float(pi[dec == b].mean()) for b in range(10)])

r"""### 9.2 All six tasks (Tables 4 and 5)"""

# Paper: Tables 4 and 5
t0 = time.time()
ATLAS = {d: reversal_atlas(*MS["study-std"][d]) for d in SETS}
atlas_tab = pd.DataFrame({d: {k: v for k, v in r.items() if k != "by_decile"} for d, r in ATLAS.items()}).T
banner("REAL-DATA REVERSAL ATLAS (study-standardised data; empirical Bayes, permutation null within class)")
print(atlas_tab.round(4).to_string())
print("\nmean reversal probability per decile of pooled |t| (1 = weakest, 10 = strongest)\n"
      + pd.DataFrame({d: r["by_decile"] for d, r in ATLAS.items()}, index=range(1, 11)).T.round(3).to_string())
print(f"(atlas: {time.time() - t0:.0f} s)")
SUMMARY["reversal_atlas"] = ATLAS

r"""### 9.3 Figure 1 — reversal probability by decile of predictive strength
Saved as `figure1_reversal_atlas.png` when FIG_DIR is set.
"""

# Paper: Figure 1
fig, axes = plt.subplots(1, len(ATLAS), figsize=(3.0 * len(ATLAS), 3.0), sharey=True)
for ax, (d, r) in zip(np.atleast_1d(axes), ATLAS.items()):
    ax.plot(range(1, 11), r["by_decile"], color="#1f4e79", marker="o", ms=3.5)
    ax.axhline(r["null_prior_mean"], color="0.5", ls="--", lw=1, label="null prior mass")
    ax.set_title(d, fontsize=8.5); ax.set_xlabel("decile of pooled |t|"); ax.grid(alpha=0.3)
np.atleast_1d(axes)[0].set_ylabel("mean reversal probability")
np.atleast_1d(axes)[0].legend(fontsize=7)
plt.tight_layout()
show_figure("figure1_reversal_atlas")

r"""## Step 10 — Calibration and power of the reversal probabilities (Section 7.2)
### 10.1 One simulated dataset
"""

# Paper: Sec. 6.5 calibration design
def cal_sim(n_e, mag, frac_rev, K=3, p=2000, seed=0):
    """60% null features, the rest concordant with heterogeneous effects |N(.5, .3)|, a share frac_rev of which is
    replaced by reversals (+-mag, opposite sign in study 1). Returns true FDR and power of the calls at estimated
    Bayesian FDR <= 0.10, the estimated FDR, ranking AUC (EB vs v1 test), and the v1 test power at 0.05."""
    rng = np.random.default_rng(seed)
    y = np.tile(np.r_[np.zeros(n_e // 2), np.ones(n_e - n_e // 2)], K).astype(int)
    env = np.repeat(np.arange(K), n_e)
    D = np.abs(rng.normal(0.5, 0.3, (K, p))) * rng.choice([-1, 1], p)
    D[:, : int(0.6 * p)] = 0.0
    truth = np.zeros(p, bool)
    idx = np.arange(int(0.6 * p), int(0.6 * p) + int(frac_rev * p))
    D[:, idx] = mag * rng.choice([-1, 1], len(idx))
    D[0, idx] *= -1
    truth[idx] = True
    X = rng.normal(size=(len(y), p)) + y[:, None] * D[env]
    Zm, sc = study_scores(X, y, env)
    pi = eb_reversal(Zm, sc, seed=seed)
    o = np.argsort(-pi)
    est = np.cumsum(1 - pi[o]) / np.arange(1, p + 1)
    k = int((est <= 0.10).sum())
    call = np.zeros(p, bool); call[o[:k]] = True
    rho = iut_rho(Zm)
    res = dict(est_FDR=float(est[k - 1]) if k else 0.0, true_FDR=float((call & ~truth).sum() / max(k, 1)),
               false_calls_null=float(call[~truth].mean()))
    if truth.any():
        res.update(power_EB=float(call[truth].mean()), power_IUT=float((rho[truth] < 0.05).mean()),
                   AUC_EB=roc_auc_score(truth, pi), AUC_IUT=roc_auc_score(truth, -rho))
    return res

r"""### 10.2 Seven scenarios × six datasets (Table 3)"""

# Paper: Table 3
CAL = {"no reversals, n_e = 40": dict(n_e=40, mag=0.6, frac_rev=0.0),
       "no reversals, n_e = 12": dict(n_e=12, mag=0.6, frac_rev=0.0),
       "10% reversals of .6, n_e = 40": dict(n_e=40, mag=0.6, frac_rev=0.10),
       "10% reversals of .6, n_e = 20": dict(n_e=20, mag=0.6, frac_rev=0.10),
       "10% reversals of .4, n_e = 40": dict(n_e=40, mag=0.4, frac_rev=0.10),
       "3% reversals of .6, n_e = 40": dict(n_e=40, mag=0.6, frac_rev=0.03),
       "3% reversals of .6, n_e = 80": dict(n_e=80, mag=0.6, frac_rev=0.03)}
cal = pd.DataFrame({k: pd.DataFrame([cal_sim(seed=100 + r, **kw) for r in range(C["cal_reps"])]).mean()
                    for k, kw in CAL.items()}).T
banner(f"EMPIRICAL-BAYES CALIBRATION AND POWER ({C['cal_reps']} datasets x 2000 features per scenario; calls at "
       "estimated Bayesian FDR <= 0.10)")
print(cal.round(4).to_string())
SUMMARY["eb_calibration"] = cal.to_dict(orient="index")


r"""## Step 11 — JSON summary of all reported numbers"""

# Paper: all reported numbers (restored final cell; uses clean() defined in Step 6)
SUMMARY["total_runtime_min"] = (time.time() - T_ALL) / 60
banner("JSON SUMMARY")
print(json.dumps(clean(SUMMARY), indent=1, default=str))
