"""In-memory train+score adapter for HHAD (HMM + Hellinger), driven by train_deep_detection.py.

Launched as a SUBPROCESS so HHAD's HMM training (which repeatedly resets the global
``np.random.seed(0)``) and hmmlearn threading stay isolated from the parent process.

This reimplements only the BASELINE HHAD detector (no adversarial augmentation):
  1. fit a GaussianHMM, choosing the number of states by BIC,
  2. score each sliding window of the test series by the Hellinger distance between the
     dominant state's Gaussian and the window-data Gaussian,
  3. map the per-window scores to point level.

It deliberately does NOT import ``adv_data_aug_hmm.py`` (whose top-level imports pull in
tensorflow/keras, tsaug, imblearn and a Cython extension). The two pure-numpy helpers below
(``hellinger_dist``, ``BIC``) are copied verbatim from that file. Dependencies: hmmlearn,
scipy, scikit-learn, numpy.

Files exchanged with the parent:
  --train_npy / --test_npy : (T, C) float arrays (project-normalized)
  --score_out              : per-point anomaly score -> .npy
  --timing_out             : {"train_duration": float, "test_duration": float} -> .json
"""
import argparse
import json
import time
import warnings

import numpy as np
from scipy import linalg
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from hmmlearn import hmm

warnings.filterwarnings(action="ignore")


# --- copied verbatim from adv_data_aug_hmm.py (pure numpy, no extra deps) ----
def hellinger_dist(mu_model, cov_model, mu_data, cov_data):
    num_comp1 = (linalg.det(cov_model) ** (1 / 4)) * (linalg.det(cov_data) ** (1 / 4))
    den_comp1 = (linalg.det((cov_model + cov_data) / 2) ** (1 / 2))
    comp1 = num_comp1 / den_comp1
    comp2 = float(
        np.exp(
            (-1 / 8)
            * (mu_model - mu_data)
            @ np.linalg.matrix_power((cov_model + cov_data) / 2, -1)
            @ (mu_model - mu_data).T
        )
    )
    return 1 - comp1 * comp2


def BIC(size, n_states, n_comp, ll):
    p = n_states ** 2 + n_comp * n_states - 1
    return -2 * ll + p * np.log(size)


def load_series(path: str) -> np.ndarray:
    arr = np.asarray(np.load(path), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    return arr


def front_pad(arr: np.ndarray, min_len: int) -> np.ndarray:
    if len(arr) >= min_len:
        return arr
    pad = np.repeat(arr[:1], min_len - len(arr), axis=0)
    return np.concatenate([pad, arr], axis=0)


def dominant_state(state_seq: np.ndarray) -> int:
    vals, counts = np.unique(state_seq, return_counts=True)
    return int(vals[int(np.argmax(counts))])


def state_gaussian(model, st: int):
    """Return (mu (1,nf), cov (nf,nf)) for HMM state ``st``."""
    mu = np.asarray(model.means_[st], dtype=np.float64).reshape(1, -1)
    cov = np.asarray(model.covars_[st], dtype=np.float64)
    if cov.ndim == 1:  # diag stored as (nf,)
        cov = np.diag(cov)
    return mu, cov


def window_gaussian(window: np.ndarray, state_seq: np.ndarray, st: int, n_features: int):
    """Mean (1,nf) and diagonal covariance (nf,nf) of the window points in state ``st``."""
    X = window[state_seq == st]
    if X.shape[0] == 0:
        X = window
    mu = np.reshape(np.mean(X, axis=0), [1, n_features])
    var = np.var(X, axis=0) + 1e-5  # robust diagonal (works for univariate, unlike np.cov)
    cov = np.diag(np.atleast_1d(var))
    return mu, cov


def hellinger_window_scores(model, data: np.ndarray, window: int) -> np.ndarray:
    n_features = data.shape[1]
    scores = []
    last = 0.0
    i = window
    while i <= data.shape[0]:
        Wt = data[i - window : i]
        try:
            _, St = model.decode(Wt)
            st = dominant_state(St)
            mu_model, cov_model = state_gaussian(model, st)
            mu_data, cov_data = window_gaussian(Wt, St, st, n_features)
            score = float(hellinger_dist(mu_model, cov_model, mu_data, cov_data))
            if not np.isfinite(score):
                score = last
            last = score
        except Exception:
            score = last
        scores.append(score)
        i += 1
    return np.asarray(scores, dtype=np.float64)


def fit_hmm_with_bic(train: np.ndarray, max_states: int, seed: int):
    n_features = train.shape[1]
    bics = []
    candidates = list(range(2, max(3, max_states)))
    for K in candidates:
        try:
            np.random.seed(seed)
            model = hmm.GaussianHMM(
                n_components=K, covariance_type="diag", n_iter=100, random_state=seed
            ).fit(train)
            ll = model.decode(train)[0]
            bics.append(BIC(train.shape[0], K, 2 * n_features, ll))
        except Exception:
            bics.append(np.inf)
    best_k = candidates[int(np.argmin(bics))] if np.any(np.isfinite(bics)) else 2
    np.random.seed(seed)
    model = hmm.GaussianHMM(
        n_components=best_k, covariance_type="diag", n_iter=100, random_state=seed
    )
    np.random.seed(seed)
    model.fit(train)
    return model, best_k


def main() -> None:
    parser = argparse.ArgumentParser(description="HHAD (HMM + Hellinger) train+score adapter.")
    parser.add_argument("--train_npy", required=True)
    parser.add_argument("--test_npy", required=True)
    parser.add_argument("--score_out", required=True)
    parser.add_argument("--timing_out", required=True)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--max_states", type=int, default=10)
    parser.add_argument("--pca", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    window = int(args.window)
    train_data = load_series(args.train_npy)
    test_data = load_series(args.test_npy)

    # HHAD-style preprocessing: standardize on train, apply to both; PCA only if requested
    # (skipped for univariate data, where pca=0).
    scaler = StandardScaler()
    train_data = scaler.fit_transform(train_data)
    test_data = scaler.transform(test_data)
    if args.pca and args.pca > 0 and train_data.shape[1] > args.pca:
        np.random.seed(args.seed)
        pca = PCA(n_components=args.pca)
        train_data = pca.fit_transform(train_data)
        test_data = pca.transform(test_data)

    test_len = len(test_data)
    train_data = front_pad(train_data, window)
    test_data = front_pad(test_data, window)

    train_start = time.time()
    model, _ = fit_hmm_with_bic(train_data, args.max_states, args.seed)
    train_duration = time.time() - train_start

    test_start = time.time()
    window_scores = hellinger_window_scores(model, test_data, window)
    # Window scores cover points [window-1 : len(test_data)]; prepend window-1 leading values
    # (matches the original's ``gt = gt[w-1:]`` alignment), then trim any front padding.
    point_scores = np.concatenate(
        [np.zeros(window - 1, dtype=np.float64), window_scores]
    )
    if len(point_scores) > test_len:
        point_scores = point_scores[len(point_scores) - test_len :]
    inference_time = time.time() - test_start

    np.save(args.score_out, point_scores)
    with open(args.timing_out, "w", encoding="utf-8") as fh:
        json.dump(
            {"train_duration": float(train_duration), "test_duration": float(inference_time)},
            fh,
        )


if __name__ == "__main__":
    main()
