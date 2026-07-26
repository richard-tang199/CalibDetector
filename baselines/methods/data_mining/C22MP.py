# -*- coding: utf-8 -*-
from typing import Optional

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


def cal_extra_features(x):
    return [np.max(x)]


def cal_catch22(x, cal_addtional_features=False):
    import pycatch22

    transformed_data = pycatch22.catch22_all(x)["values"]
    if cal_addtional_features:
        additional_features = cal_extra_features(x)
        transformed_data.extend(additional_features)
    return transformed_data


def cal_feature_profiles(ts, win, step=1, cal_addtional_features=False):
    transformed_seq = []
    for i in tqdm(np.arange(0, len(ts) - win + 1, step), desc="fp"):
        new_subseq = ts[i : i + win]
        tr_new_subseq = cal_catch22(
            new_subseq, cal_addtional_features=cal_addtional_features
        )
        transformed_seq.append(tr_new_subseq)
    transformed_seq = np.asarray(transformed_seq)
    return transformed_seq


def ffill(arr):
    mask = np.isnan(arr)
    idx = np.where(~mask, np.arange(mask.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = arr[np.arange(idx.shape[0])[:, None], idx]
    return out


def bfill(arr):
    return ffill(arr[:, ::-1])[:, ::-1]


def get_feature_profiles(ts, win, step=1, cal_addtional_features=False):
    feature_profiles = cal_feature_profiles(ts, win, step, cal_addtional_features)
    feature_profiles = ffill(feature_profiles)
    feature_profiles = bfill(feature_profiles)
    feature_profiles_scaled = MinMaxScaler().fit_transform(feature_profiles)
    return feature_profiles_scaled


def eudis1(v1, v2):
    return np.linalg.norm(v1 - v2)


def init_bsf(x, start_idx, exclude_zone):
    rep = x[start_idx]
    normals = []
    for i in np.arange(start_idx - 1 - exclude_zone, -1, -1):
        d = eudis1(rep, x[i])
        normals.append(d)
    return np.quantile(normals, 0.05)


def rolling_window(a, window):
    shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
    strides = a.strides + (a.strides[-1],)
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)


def left_c22_mp(
    X,
    start_idx,
    win,
    earlly_abaondon=True,
    get_c22_mp_idxs=False,
    you_can_do_better=False,
    dynamic_bsf_update=False,
    look_back_window=None,
    weights=None,
    mad=None,
    exclude_zone=None,
    verbose=False,
):
    if exclude_zone is None:
        exclude_zone = win // 2

    if weights is not None:
        if np.ndim(weights) == 1:
            not_important_features_idx = []
            for i, w in enumerate(weights):
                if np.isclose(w, 0.0):
                    not_important_features_idx.append(i)
            important_features_idx = np.arange(weights.shape[0])
            important_features_idx = np.delete(
                important_features_idx, not_important_features_idx
            )
            X = np.multiply(X[:, important_features_idx], weights[important_features_idx])
        else:
            X = np.multiply(X, weights)

    n_subseq = len(X)
    bsf = init_bsf(X, start_idx, exclude_zone)
    if verbose:
        print("init bsf", bsf)
    look_back_to_this_point = 0
    left_C22_MP = np.zeros((X.shape[0],))
    n_skipped = 0
    n_full_back = 0
    anomaly_idxs = {}
    bsf_mem = [bsf]
    bsf_mem_idx = [0]
    len_train = n_subseq - start_idx
    left_c22_mp_idxs = np.zeros((X.shape[0],))
    if earlly_abaondon:
        for i in tqdm(np.arange(start_idx, n_subseq), desc="first"):
            curr = X[i]
            lbsf = np.inf
            lbsf_idx = None
            for j in np.arange(i - 1 - exclude_zone, -1, -1):
                if look_back_window is not None:
                    look_back_to_this_point = i - (look_back_window)

                d = eudis1(curr, X[j])

                if d < lbsf:
                    lbsf = d
                    lbsf_idx = j

                if d < bsf and j > look_back_to_this_point:
                    n_skipped += 1
                    if you_can_do_better:
                        continue
                    break

                elif d >= bsf and j > look_back_to_this_point:
                    continue

                elif d >= bsf and j <= look_back_to_this_point:
                    n_full_back += 1
                    if dynamic_bsf_update and i > start_idx + 2:
                        temp = np.median(left_C22_MP[-(win * 10) :])
                        if temp <= np.quantile(bsf_mem, 0.7):
                            pass
                        else:
                            bsf = temp
                    else:
                        bsf = lbsf
                    anomaly_idxs[i] = j
                    bsf_mem.append(bsf)
                    bsf_mem_idx.append(i)
                    if verbose:
                        print("found anomaly at {}, update bsf to:{}".format(i, bsf))
                    break

            left_C22_MP[i] = lbsf
            if get_c22_mp_idxs:
                left_c22_mp_idxs[i] = lbsf_idx

    else:
        for i in np.arange(start_idx, n_subseq):
            curr = X[i]
            lbsf = np.inf
            for j in np.arange(i - 1 - exclude_zone, -1, -1):
                d = eudis1(curr, X[j])
                if d < lbsf:
                    lbsf = d
                    if get_c22_mp_idxs:
                        left_c22_mp_idxs[i] = j

            left_C22_MP[i] = lbsf

    anomaly_idxs = np.asarray([[k, v] for k, v in anomaly_idxs.items()])

    if mad is not None:
        left_C22_MP = np.min(rolling_window(left_C22_MP, mad), 1)
    left_C22_MP = np.pad(left_C22_MP, (win // 2, 0), "constant")
    return (
        left_C22_MP,
        anomaly_idxs,
        n_skipped,
        n_full_back,
        bsf_mem,
        left_c22_mp_idxs,
        bsf_mem_idx,
    )


class Catch22MP:
    def __init__(
        self,
        win: int,
        start_idx: Optional[int] = None,
        step: int = 1,
        cal_addtional_features: bool = False,
        earlly_abaondon: bool = True,
        get_c22_mp_idxs: bool = False,
        you_can_do_better: bool = False,
        dynamic_bsf_update: bool = True,
        look_back_window: Optional[int] = None,
        weights=None,
        mad=None,
        exclude_zone: Optional[int] = None,
        verbose: bool = False,
    ) -> None:
        self.win = win
        self.start_idx = start_idx
        self.step = step
        self.cal_addtional_features = cal_addtional_features
        self.earlly_abaondon = earlly_abaondon
        self.get_c22_mp_idxs = get_c22_mp_idxs
        self.you_can_do_better = you_can_do_better
        self.dynamic_bsf_update = dynamic_bsf_update
        self.look_back_window = look_back_window
        self.weights = weights
        self.mad = mad
        self.exclude_zone = exclude_zone
        self.verbose = verbose

    def fit(self, ts, y=None):
        ts = np.asarray(ts, dtype=np.float64).reshape(-1)
        feature_profiles = get_feature_profiles(
            ts,
            self.win,
            self.step,
            cal_addtional_features=self.cal_addtional_features,
        )
        start_idx = self.start_idx
        if start_idx is None:
            start_idx = 2 * self.win

        result = left_c22_mp(
            X=feature_profiles,
            start_idx=start_idx,
            win=self.win,
            earlly_abaondon=self.earlly_abaondon,
            get_c22_mp_idxs=self.get_c22_mp_idxs,
            you_can_do_better=self.you_can_do_better,
            dynamic_bsf_update=self.dynamic_bsf_update,
            look_back_window=self.look_back_window,
            weights=self.weights,
            mad=self.mad,
            exclude_zone=self.exclude_zone,
            verbose=self.verbose,
        )
        self.decision_scores_ = result[0]
        self.anomaly_idxs_ = result[1]
        self.n_skipped_ = result[2]
        self.n_full_back_ = result[3]
        self.bsf_mem_ = result[4]
        self.left_c22_mp_idxs_ = result[5]
        self.bsf_mem_idx_ = result[6]
        return self

    def fit_predict(self, ts, y=None):
        self.fit(ts, y=y)
        return self.decision_scores_


C22MP = Catch22MP
