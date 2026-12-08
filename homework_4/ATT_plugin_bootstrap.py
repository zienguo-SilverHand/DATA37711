"""
ATT estimation on LaLonde data: plug-in (outcome-regression) estimator + bootstrap 95% CI.

Based on: ATE_Estimation_with_Machine_Learning.ipynb (same folder)
  (original: https://github.com/vveitch/causality-tutorials/blob/main/ATE_Estimation_with_Machine_Learning.ipynb)

Everything (data, nuisance models, cross-fitting) is copied from that notebook.
The only difference is the ATT estimator:

    tau_hat_ATT = (1/n1) * sum_{i: a_i = 1} [ y_i - Q_hat(0, x_i) ]
"""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

N_SPLITS = 10      # number of cross-fitting folds (same as notebook)
N_BOOT = 200       # number of bootstrap replicates; lower it for a quick run


# ---------------------------------------------------------------------------
# Load and format LaLonde observational data (copied from notebook)
# ---------------------------------------------------------------------------
def make_data_lalonde(df):
    df_new = df.drop(['nodegree'], axis=1)
    df_new['pos74'] = (df_new['RE74'] > 0).astype(int)
    df_new['pos75'] = (df_new['RE75'] > 0).astype(int)
    df_new['treatment'] = df_new['treatment'].astype(int)
    return df_new


col_names = ['treatment', 'age', 'education', 'black',
             'hispanic', 'married', 'nodegree', 'RE74', 'RE75', 'RE78']
control = pd.read_csv('https://raw.githubusercontent.com/anishazaveri/austen_plots/master/data/imbens-raw/psid_controls.txt', header=None, sep=r"\s\s", names=col_names, engine='python')
treatment = pd.read_csv('https://raw.githubusercontent.com/anishazaveri/austen_plots/master/data/imbens-raw/nswre74_treated.txt', header=None, sep=r"\s\s", names=col_names, engine='python')

lalonde1 = pd.concat([control, treatment]).reset_index(drop=True)
lalonde1 = make_data_lalonde(lalonde1)

confounders = lalonde1.drop(columns=['RE78', 'treatment'])
outcome = lalonde1['RE78']
treatment = lalonde1['treatment']


# ---------------------------------------------------------------------------
# Nuisance models (copied from notebook)
# ---------------------------------------------------------------------------
def make_Q_model():
    # n_jobs=-1 only parallelises tree fitting; with a fixed random_state the
    # fitted forest is identical to the notebook's.
    return RandomForestRegressor(random_state=RANDOM_SEED, n_estimators=500, max_depth=None, n_jobs=-1)


def make_g_model():
    #  return LogisticRegression(max_iter=1000)
    return RandomForestClassifier(n_estimators=100, max_depth=5)


# ---------------------------------------------------------------------------
# Cross-fitting helpers (copied from notebook)
# ---------------------------------------------------------------------------
def treatment_k_fold_fit_and_predict(make_model, X: pd.DataFrame, A: np.array, n_splits: int):
    """
    Implements K fold cross-fitting for the model predicting the treatment A.
    That is,
    1. Split data into K folds
    2. For each fold j, the model is fit on the other K-1 folds
    3. The fitted model is used to make predictions for each data point in fold j
    Returns an array containing the predictions
    """
    predictions = np.full_like(A, np.nan, dtype=float)
    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    for train_index, test_index in kf.split(X, A):
        X_train = X.loc[train_index]
        A_train = A.loc[train_index]
        g = make_model()
        g.fit(X_train, A_train)

        # get predictions for split
        predictions[test_index] = g.predict_proba(X.loc[test_index])[:, 1]

    assert np.isnan(predictions).sum() == 0
    return predictions


def outcome_k_fold_fit_and_predict(make_model, X: pd.DataFrame, y: np.array, A: np.array, n_splits: int, output_type: str):
    """
    Implements K fold cross-fitting for the model predicting the outcome Y.
    That is,
    1. Split data into K folds
    2. For each fold j, the model is fit on the other K-1 folds
    3. The fitted model is used to make predictions for each data point in fold j
    Returns two arrays containing the predictions for all units untreated, all units treated
    """
    predictions0 = np.full_like(A, np.nan, dtype=float)
    predictions1 = np.full_like(y, np.nan, dtype=float)
    if output_type == 'binary':
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    elif output_type == 'continuous':
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    # include the treatment as input feature
    X_w_treatment = X.copy()
    X_w_treatment["A"] = A

    # for predicting effect under treatment / control status for each data point
    X0 = X_w_treatment.copy()
    X0["A"] = 0
    X1 = X_w_treatment.copy()
    X1["A"] = 1

    for train_index, test_index in kf.split(X_w_treatment, y):
        X_train = X_w_treatment.loc[train_index]
        y_train = y.loc[train_index]
        q = make_model()
        q.fit(X_train, y_train)

        if output_type == 'binary':
            predictions0[test_index] = q.predict_proba(X0.loc[test_index])[:, 1]
            predictions1[test_index] = q.predict_proba(X1.loc[test_index])[:, 1]
        elif output_type == 'continuous':
            predictions0[test_index] = q.predict(X0.loc[test_index])
            predictions1[test_index] = q.predict(X1.loc[test_index])

    assert np.isnan(predictions0).sum() == 0
    assert np.isnan(predictions1).sum() == 0
    return predictions0, predictions1


# ---------------------------------------------------------------------------
# AIPTW estimators (copied from notebook, kept for comparison only)
# ---------------------------------------------------------------------------
def att_aiptw(Q0, Q1, g, A, Y, prob_t=None):
    """
    # Double ML estimator for the ATT
    This uses the ATT specific scores, see equation 3.9 of https://www.econstor.eu/bitstream/10419/149795/1/869216953.pdf
    """
    if prob_t is None:
        prob_t = A.mean()  # estimate marginal probability of treatment

    tau_hat = (A*(Y-Q0) - (1-A)*(g/(1-g))*(Y-Q0)).mean() / prob_t

    scores = (A*(Y-Q0) - (1-A)*(g/(1-g))*(Y-Q0) - tau_hat*A) / prob_t
    n = Y.shape[0]  # number of observations
    std_hat = np.std(scores) / np.sqrt(n)

    return tau_hat, std_hat


def ate_aiptw(Q0, Q1, g, A, Y, prob_t=None):
    """
    # Double ML estimator for the ATE
    """
    tau_hat = (Q1 - Q0 + A*(Y-Q1)/g - (1-A)*(Y-Q0)/(1-g)).mean()

    scores = Q1 - Q0 + A*(Y-Q1)/g - (1-A)*(Y-Q0)/(1-g) - tau_hat
    n = Y.shape[0]  # number of observations
    std_hat = np.std(scores) / np.sqrt(n)

    return tau_hat, std_hat


# ---------------------------------------------------------------------------
# NEW: plug-in ATT estimator  tau_hat = (1/n1) * sum_{a_i=1} [y_i - Q_hat(0, x_i)]
# ---------------------------------------------------------------------------
def att_plugin(Q0, A, Y):
    A = np.asarray(A)
    Y = np.asarray(Y)
    Q0 = np.asarray(Q0)
    treated = A == 1
    return (Y[treated] - Q0[treated]).mean()


def att_plugin_from_data(X: pd.DataFrame, y: pd.Series, A: pd.Series, n_splits: int = N_SPLITS):
    """Run the full pipeline (cross-fit Q, then plug-in ATT) on one dataset."""
    Q0, _ = outcome_k_fold_fit_and_predict(make_Q_model, X=X, y=y, A=A,
                                           n_splits=n_splits, output_type="continuous")
    return att_plugin(Q0, A, y), Q0


def bootstrap_att_plugin(X: pd.DataFrame, y: pd.Series, A: pd.Series, n_boot: int = N_BOOT, seed: int = RANDOM_SEED):
    """
    Nonparametric bootstrap: resample rows with replacement, then re-run the
    whole cross-fitting + plug-in procedure on each resample.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    boot_estimates = np.empty(n_boot)
    t0 = time.time()
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        X_b = X.iloc[idx].reset_index(drop=True)
        y_b = y.iloc[idx].reset_index(drop=True)
        A_b = A.iloc[idx].reset_index(drop=True)
        boot_estimates[b], _ = att_plugin_from_data(X_b, y_b, A_b)
        if (b + 1) % 10 == 0 or b == 0:
            elapsed = time.time() - t0
            print(f"  bootstrap {b + 1}/{n_boot}  ({elapsed:.0f}s elapsed, "
                  f"~{elapsed / (b + 1) * (n_boot - b - 1):.0f}s left)")
    return boot_estimates


if __name__ == "__main__":
    print(f"n = {len(outcome)}, n_treated = {int(treatment.sum())}")

    # --- point estimate on the original data ---
    tau_hat, Q0 = att_plugin_from_data(confounders, outcome, treatment)
    print(f"\nPlug-in ATT estimate: {tau_hat:.2f}")

    # --- for comparison: AIPTW ATT from the notebook, using the same Q0 ---
    g = treatment_k_fold_fit_and_predict(make_g_model, X=confounders, A=treatment, n_splits=N_SPLITS)
    tau_aiptw, std_aiptw = att_aiptw(Q0=Q0, Q1=None, g=g, A=treatment, Y=outcome)
    print(f"AIPTW ATT estimate (notebook method, for comparison): "
          f"{tau_aiptw:.2f} pm {1.96 * std_aiptw:.2f}")

    # --- bootstrap ---
    print(f"\nRunning {N_BOOT} bootstrap replicates ...")
    boot = bootstrap_att_plugin(confounders, outcome, treatment, n_boot=N_BOOT)

    boot_se = boot.std(ddof=1)
    ci_percentile = np.percentile(boot, [2.5, 97.5])
    ci_normal = (tau_hat - 1.96 * boot_se, tau_hat + 1.96 * boot_se)

    print("\n================ Plug-in ATT ================")
    print(f"Point estimate          : {tau_hat:.2f}")
    print(f"Bootstrap SE            : {boot_se:.2f}")
    print(f"95% CI (percentile)     : [{ci_percentile[0]:.2f}, {ci_percentile[1]:.2f}]")
    print(f"95% CI (normal approx.) : [{ci_normal[0]:.2f}, {ci_normal[1]:.2f}]")
    print(f"Bootstrap mean          : {boot.mean():.2f}")
