"""Privacy metric: Distance to Closest Record (DCR) and Wasserstein-DCR (WDCR).

Distance between two records x and y:

    d(x, y) = sqrt( sum_{k in num} (r_k(x_k) - r_k(y_k))^2  +  sum_{l in cat} 1[x_l != y_l] )

with r_k(x) = P(X_k < x) + P(X_k = x) / 2.

"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

CAT_ATTRIBUTE_TYPE = ["binary", "boolean", "category"]
NUM_ATTRIBUTE_TYPE = ["int", "float"]

DCR_COLUMNS = ["DCR train", "DCR test"]
MATCH_COLUMNS = ["Exact match train", "Exact match test"]


###########################################################################
### Numerical attributes: rank transform r_k                            ###
###########################################################################

def load_proportion_data(proportion_test_file):
    """Load the marginal frequencies of the test set (computed by the SRMSE step)."""
    proportion_test = np.load(f"{proportion_test_file}_1.npy").reshape(-1)
    combi_test = np.load(f"{proportion_test_file}_1_comb.npy").reshape(-1)
    value_test = np.load(f"{proportion_test_file}_1_values.npy", allow_pickle=True).reshape(-1)
    return proportion_test, combi_test, value_test


def preprocess_numerical_data(value_test, combi_test, proportion_test, col_num):
    """For each numerical column, return its sorted observed values and r_k at these values.

    col_num must be indexed by the position of the attribute in df_info (the ids stored
    in the *_comb.npy file), i.e. df_info must have been passed through reset_index().
    """
    cdfs, values_num = [], []
    for attr_id in col_num.index:
        mask = combi_test == attr_id
        values_variable = value_test[mask].astype(float)
        order = np.argsort(values_variable, kind="stable")
        cum_prob = np.cumsum(proportion_test[mask][order])
        temp = np.concatenate([[0.0], cum_prob])
        cdfs.append((temp[:-1] + temp[1:]) / 2.0)      # P(X < x) + P(X = x) / 2
        values_num.append(values_variable[order])
    return cdfs, values_num


def _rank_transform(x: np.ndarray, values: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    """r_k(x): exact at observed values, linear interpolation in between, clamped outside."""
    pos = np.searchsorted(values, x, side="right")
    inf = np.maximum(pos - 1, 0)
    sup = np.minimum(pos, len(values) - 1)
    lo, hi = values[inf], values[sup]
    denom = hi - lo
    w = np.divide(x - lo, denom, out=np.zeros_like(x), where=denom > 0)
    w = np.clip(w, 0.0, 1.0)
    out = cdf[inf] + w * (cdf[sup] - cdf[inf])
    return np.where(np.isnan(x), 0.5, out)


###########################################################################
### Encoding                                                            ###
###########################################################################

def _encode_sets(frames, num_cols, values_num, cdfs, cat_cols):
    """Encode every frame as (float64 rank matrix, int32 category-code matrix).

    Category codes refer to a vocabulary built on the union of all frames, so a category
    missing from one set (typically the small WDCR test set) is still a category of its own.
    """
    num_parts = []
    for df in frames:
        cols = [
            _rank_transform(pd.to_numeric(df[c], errors="coerce").to_numpy(float), v, F)
            for c, v, F in zip(num_cols, values_num, cdfs)
        ]
        num_parts.append(np.column_stack(cols) if cols else np.zeros((len(df), 0)))

    code_parts = [[] for _ in frames]
    cardinalities = []
    for c in cat_cols:
        as_str = [df[c].astype(str).to_numpy() for df in frames]
        vocab = np.unique(np.concatenate(as_str))       # sorted -> deterministic codes
        cardinalities.append(len(vocab))
        for k, values in enumerate(as_str):
            code_parts[k].append(pd.Categorical(values, categories=vocab).codes.astype(np.int32))

    codes = [
        np.column_stack(p) if p else np.zeros((len(f), 0), np.int32)
        for p, f in zip(code_parts, frames)
    ]
    offsets = np.concatenate([[0], np.cumsum(cardinalities)[:-1]]).astype(np.int64)
    total = int(np.sum(cardinalities))
    return num_parts, codes, offsets, total


def _one_hot(codes: np.ndarray, offsets: np.ndarray, total: int) -> np.ndarray:
    """0/1 matrix; the product of two of them counts matching attributes exactly."""
    out = np.zeros((len(codes), total), dtype=np.float32)
    if codes.shape[1] > 0:
        rows = np.repeat(np.arange(len(codes)), codes.shape[1])
        out[rows, (codes + offsets[None, :]).ravel()] = 1.0
    return out


###########################################################################
### Nearest record search                                               ###
###########################################################################

def _closest_records(query_num, query_codes, ref_num, ref_codes, offsets, total,
                     query_batch_size=1024, ref_batch_size=8192):
    """Return (DCR, index of the closest reference record) for every query record."""
    n_query, n_cat = len(query_num), query_codes.shape[1]
    best_d2 = np.full(n_query, np.inf)
    best_idx = np.zeros(n_query, dtype=np.int64)
    q_sq = np.einsum("ij,ij->i", query_num, query_num)
    r_sq = np.einsum("ij,ij->i", ref_num, ref_num)

    n_steps = -(-len(ref_num) // ref_batch_size) * -(-n_query // query_batch_size)
    pbar = tqdm(total=n_steps, desc="DCR")
    for r0 in range(0, len(ref_num), ref_batch_size):
        r1 = min(r0 + ref_batch_size, len(ref_num))
        r_num = ref_num[r0:r1]
        r_oh = _one_hot(ref_codes[r0:r1], offsets, total) if n_cat else None
        for q0 in range(0, n_query, query_batch_size):
            q1 = min(q0 + query_batch_size, n_query)
            # numerical part (float64; only used to rank candidates, recomputed exactly below)
            d2 = q_sq[q0:q1, None] + r_sq[None, r0:r1] - 2.0 * (query_num[q0:q1] @ r_num.T)
            if n_cat:
                # number of matching categorical attributes: exact integer in float32
                matches = _one_hot(query_codes[q0:q1], offsets, total) @ r_oh.T
                d2 += n_cat - matches.astype(np.float64)
            j = np.argmin(d2, axis=1)
            v = d2[np.arange(q1 - q0), j]
            better = v < best_d2[q0:q1]                 # strict: first occurrence wins
            best_d2[q0:q1][better] = v[better]
            best_idx[q0:q1][better] = j[better] + r0
            pbar.update(1)
    pbar.close()

    # Exact distance to the selected neighbour (no cancellation, no float32 rounding)
    num_sq = np.sum((query_num - ref_num[best_idx]) ** 2, axis=1)
    mismatches = np.sum(query_codes != ref_codes[best_idx], axis=1)
    return np.sqrt(num_sq + mismatches), best_idx


def _exact_matches(query_df, ref_df, num_cols, cat_cols):
    """Boolean array: is each query record identical, on the raw values, to a reference record?"""
    cols = list(num_cols) + list(cat_cols)

    def canonical(df):
        out = {}
        for c in num_cols:
            out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
        for c in cat_cols:
            out[c] = df[c].astype(str).to_numpy()
        return pd.DataFrame(out, columns=cols)

    query = canonical(query_df)
    ref = canonical(ref_df).drop_duplicates()
    ref["__exact_match__"] = True
    merged = query.merge(ref, on=cols, how="left")      # left join keeps query order and length
    return merged["__exact_match__"].fillna(False).to_numpy(bool)


###########################################################################
### Public functions                                                    ###
###########################################################################

def Distance_to_Closest_Records(generated_data: pd.DataFrame, training_data: pd.DataFrame,
                                test_data: pd.DataFrame, df_info: pd.DataFrame,
                                proportion_test_file: str,
                                query_batch_size: int = 1024, ref_batch_size: int = 8192):
    """DCR of every generated record to the training set and to the (equal-size) test set.

    df_info must have been passed through reset_index() (same convention as before).

    Returns a DataFrame indexed like generated_data with columns
    "DCR train", "DCR test", "Exact match train", "Exact match test".
    """
    print("Start Computation of Distance to Closest Records")
    if (len(training_data) < len(test_data))|(len(training_data) > 1.08 *len(test_data)):
    # Should be done in the data split, small tolerence if len(dcr_train)>len(dcr_test) / 5%
        raise ValueError(
            f"WDCR requires a test set of the same size as the training set "
            f"(training: {len(training_data)}, test: {len(test_data)}). "
            "The training set must not be cropped."
        )
    print(f"Datasets size:\tTraining:{len(training_data)}\tTesting:{len(test_data)}\tGenerated:{len(generated_data)}")

    col_cat = df_info[df_info["Type"].isin(CAT_ATTRIBUTE_TYPE)]["Variable_name"]
    col_num = df_info[df_info["Type"].isin(NUM_ATTRIBUTE_TYPE)]["Variable_name"]

    proportion_test, combi_test, value_test = load_proportion_data(proportion_test_file)
    cdfs, values_num = preprocess_numerical_data(value_test, combi_test, proportion_test, col_num)

    frames = (generated_data, training_data, test_data)
    (gen_num, train_num, test_num), (gen_codes, train_codes, test_codes), offsets, total = _encode_sets(
        frames, list(col_num), values_num, cdfs, list(col_cat))

    dcr_train, _ = _closest_records(gen_num, gen_codes, train_num, train_codes, offsets, total,
                                    query_batch_size, ref_batch_size)
    dcr_test, _ = _closest_records(gen_num, gen_codes, test_num, test_codes, offsets, total,
                                   query_batch_size, ref_batch_size)

    match_train = _exact_matches(generated_data, training_data, list(col_num), list(col_cat))
    match_test = _exact_matches(generated_data, test_data, list(col_num), list(col_cat))

    # Consistency checks: an exact copy must be at distance 0
    for name, dcr, match in (("train", dcr_train, match_train), ("test", dcr_test, match_test)):
        n_bad = int(np.sum(dcr[match] > 1e-12))
        if n_bad:
            print(f"Warning: {n_bad} exact copies of the {name} set had a non-zero DCR; set to 0.")
        n_zero_not_copy = int(np.sum((dcr == 0) & ~match))
        if n_zero_not_copy:
            print(f"Note: {n_zero_not_copy} records at DCR 0 from the {name} set without being exact copies "
                  "(different raw values with the same rank r_k).")
    dcr_train = np.where(match_train, 0.0, dcr_train)
    dcr_test = np.where(match_test, 0.0, dcr_test)

    res = pd.DataFrame({
        "DCR train": dcr_train,
        "DCR test": dcr_test,
        "Exact match train": match_train,
        "Exact match test": match_test,
    }, index=generated_data.index)
    print(f"Exact copies: training {match_train.mean():.2%}, test {match_test.mean():.2%}, "
          f"test but not training {(match_test & ~match_train).mean():.2%}")
    print("Computation of Distance to Closest Records over")
    return res


def Wasserstein_DCR(df_DCR: pd.DataFrame) -> float:
    """W2 distance between the empirical DCR distributions (1/n normalisation)."""
    dcr_train = np.sort(df_DCR["DCR train"].to_numpy(float))
    dcr_test = np.sort(df_DCR["DCR test"].to_numpy(float))
    if len(dcr_train) != len(dcr_test):
        raise ValueError("Both DCR distributions must have the same number of samples.")
    return float(np.sqrt(np.mean((dcr_test - dcr_train) ** 2)))


def exact_match_rates(df_DCR: pd.DataFrame) -> dict:
    """Shares of generated records that exactly copy a training and/or a test record."""
    m_train = df_DCR["Exact match train"].to_numpy(bool)
    m_test = df_DCR["Exact match test"].to_numpy(bool)
    return {
        "Exact copies (training)": float(m_train.mean()),
        "Exact copies (test)": float(m_test.mean()),
        "Exact copies (test, not training)": float((m_test & ~m_train).mean()),   # sampling zeros
        "Exact copies (training, not test)": float((m_train & ~m_test).mean()),
    }


def generate_histogram_DCR(df, path):
    """Generate and save a histogram of the DCR values (DCR columns only)."""
    cols = [c for c in DCR_COLUMNS if c in df.columns]
    all_values = df[cols].to_numpy(float)
    q01, q99 = np.quantile(all_values, 0.01), np.quantile(all_values, 0.99)
    plt.figure(figsize=[7, 7])
    for col in cols:
        values = df[col][df[col] <= df[col].quantile(0.99)].copy()   # avoid long tail
        if (values.max() - values.min()) < (q99 - q01) * 0.3:        # avoid invisible plot
            values.iloc[int(np.argmin(values.to_numpy()))] = q01
            values.iloc[int(np.argmax(values.to_numpy()))] = q99
        plt.hist(values, 100, label=col, alpha=0.6)
    plt.title("Distribution DCR")
    plt.legend()
    plt.savefig(f"{path}/hist_DCR.png")
    plt.close()