# SYNTHETIC power simulation (no real data, no model outputs). Purpose: estimate the sampling SD of paired
# metric differences on a test set shaped like RAGTruth test (450 clusters x 6 responses, prevalence ~0.35),
# to judge whether SESOIs (dAUPRC 0.02, dAUROC 0.01, dBrier 0.005) are detectable.
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
rng = np.random.default_rng(0)
C, M, prev = 450, 6, 0.35
def sim(d_prime, rho, icc_sd=0.8):
    u = rng.normal(0, icc_sd, C).repeat(M)               # cluster effect on label propensity
    base = np.log(prev/(1-prev))
    y = rng.random(C*M) < 1/(1+np.exp(-(base+u)))
    shared = rng.normal(0,1,C*M)                          # shared noise between detectors (correlation rho)
    e1 = np.sqrt(rho)*shared + np.sqrt(1-rho)*rng.normal(0,1,C*M)
    e2 = np.sqrt(rho)*shared + np.sqrt(1-rho)*rng.normal(0,1,C*M)
    s1 = d_prime*y + e1; s2 = d_prime*y + e2              # equal true performance -> null distribution
    def prob(s):  # approx calibrated probs via logistic fit on the scores (in-sample; fine for variance)
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression().fit(s[:,None],y).predict_proba(s[:,None])[:,1]
    p1,p2 = prob(s1),prob(s2)
    return (roc_auc_score(y,s1)-roc_auc_score(y,s2),
            average_precision_score(y,s1)-average_precision_score(y,s2),
            np.mean((p1-y)**2)-np.mean((p2-y)**2), roc_auc_score(y,s1), average_precision_score(y,s1), np.mean((p1-y)**2))
from scipy.stats import norm
for d in (1.2, 1.8):           # d'=1.2 -> AUROC~0.80 ; 1.8 -> ~0.90
  for rho in (0.6, 0.8, 0.9):
    R = np.array([sim(d,rho) for _ in range(1500)])
    sd = R[:,:3].std(0)
    for a_lbl, a in (("a=.05 one-sided", .05), ("Holm worst a=.0125", .0125)):
        mde = (norm.ppf(1-a)+norm.ppf(.8))*sd
        print(f"d'={d} AUROC~{R[:,3].mean():.3f} AUPRC~{R[:,4].mean():.3f} Brier~{R[:,5].mean():.3f} rho={rho} {a_lbl}: "
              f"SD(dAUROC)={sd[0]:.4f} SD(dAUPRC)={sd[1]:.4f} SD(dBrier)={sd[2]:.4f} | MDE80: AUROC {mde[0]:.4f} AUPRC {mde[1]:.4f} Brier {mde[2]:.4f}")
