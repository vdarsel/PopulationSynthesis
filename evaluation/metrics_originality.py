import numpy as np
import pandas as pd
from tqdm import tqdm

from evaluation.proportion_sampling import adapt_numerical_values

NUM_ATTRIBUTE_TYPE = ["int", "float"]
OUT_OF_SUPPORT_POLICIES = ("structural_zero", "map_to_observed")


def get_SSCIOD(df_generated, df_info, prop_observed, prop_gen, columns, combs, values,
               dict_unique_values, out_of_support="structural_zero"):
    """
    SSCIOD : share of generated individuals having at
    least one pair of modalities that appears in neither the training nor the testing data.

    Parameters
    ----------
    df_generated : pd.DataFrame
        Generated population, raw values (as loaded for evaluation).
    df_info : pd.DataFrame
        Attribute description (needs "Variable_name", "Type", "Geographical_attribute").
    prop_observed : np.ndarray
        Frequencies of every pair of modalities in the observed data. Pass
        prop_train + prop_test: a pair is observed iff it appears in either set.
    prop_gen : np.ndarray
        Frequencies of every pair in the generated data (same ordering), computed after
        adapt_numerical_values. Only used to pre-select the pairs worth checking.
    columns, combs, values : np.ndarray
        Attribute names, attribute indices and modality values of every pair
        (the *_2_comb.npy and *_2_values.npy files).
    dict_unique_values : dict
        Observed modalities of every attribute (training ∪ testing), as strings.
    out_of_support : {"structural_zero", "map_to_observed"}
        Treatment of a generated numerical value never observed in the data (e.g. Age 107).
        - "structural_zero" (Eq. 1.10): every pair involving this value is absent from the
          data, so the individual is a structural zero.
        - "map_to_observed": the value is first mapped to an observed value with
          adapt_numerical_values, exactly as for SRMSE; the individual is then judged on
          the mapped value.
        A categorical value never observed is a structural zero under both policies.

    Returns
    -------
    (float, float)
        SSCIOD without geographical attributes, SSCIOD with all attributes.
    """
    columns = np.asarray(columns)
    df, is_geo, is_num = prepare_generated_for_SSCIOD(df_generated, df_info, columns,
                                                      dict_unique_values, out_of_support)

    # 1. Values never observed in the data (every pair containing them is unobserved)
    out_support = get_out_of_support_mask(df, columns, is_num, dict_unique_values)

    # 2. Pairs of observed values that never appear together in training ∪ testing
    flagged_pair = {False: np.zeros(len(df), bool), True: np.zeros(len(df), bool)}  # key: pair has geo
    for pair, matched in iter_unobserved_pair_matches(df, columns, prop_observed, prop_gen, combs, values):
        flagged_pair[bool(is_geo[pair].any())][matched["__row__"].to_numpy()] = True

    sz_non_geo = out_support[:, ~is_geo].any(1) | flagged_pair[False]
    sz_all = sz_non_geo | out_support[:, is_geo].any(1) | flagged_pair[True]
    return float(sz_non_geo.mean()), float(sz_all.mean())


def prepare_generated_for_SSCIOD(df_generated, df_info, columns, dict_unique_values,
                                 out_of_support="structural_zero"):
    """
    Select the attributes of the generated population and apply the out-of-support policy
    (see get_SSCIOD). Returns the prepared DataFrame (index 0..n-1) and, for every attribute
    of `columns`, whether it is geographical and whether it is numerical.
    """
    if out_of_support not in OUT_OF_SUPPORT_POLICIES:
        raise ValueError(f"out_of_support must be one of {OUT_OF_SUPPORT_POLICIES}")
    columns = np.asarray(columns)
    df = df_generated[list(columns)].reset_index(drop=True)
    if out_of_support == "map_to_observed":
        df = adapt_numerical_values(df, dict_unique_values, df_info)

    info = df_info.set_index("Variable_name").loc[columns]
    is_geo = info["Geographical_attribute"].to_numpy(bool)
    is_num = info["Type"].isin(NUM_ATTRIBUTE_TYPE).to_numpy()
    return df, is_geo, is_num


def get_out_of_support_mask(df, columns, is_num, dict_unique_values):
    """(n, p) boolean array: True where the generated value was never observed in the data."""
    out_support = np.zeros((len(df), len(columns)), dtype=bool)
    for j, col in enumerate(columns):
        if is_num[j]:
            observed = dict_unique_values[col].astype(float)
            out_support[:, j] = ~np.isin(pd.to_numeric(df[col], errors="coerce").to_numpy(float), observed)
        else:
            out_support[:, j] = ~df[col].astype(str).isin(dict_unique_values[col]).to_numpy()
    return out_support


def iter_unobserved_pair_matches(df, columns, prop_observed, prop_gen, combs, values):
    """
    For every pair of attributes having at least one pair of modalities generated but never
    observed (prop_observed == 0 & prop_gen != 0), yield (pair, matched) where `pair` holds the
    attribute indices and `matched` is a DataFrame with the two attribute values and "__row__",
    the index of every generated individual having one of these unobserved pairs of modalities.
    """
    columns = np.asarray(columns)
    df_str = df.astype(str)
    df_str["__row__"] = np.arange(len(df))

    mask = (prop_observed == 0) & (prop_gen != 0)
    prob_combs = combs[mask].astype(int)
    prob_values = values[mask].astype(str)
    for pair in tqdm(np.unique(prob_combs, axis=0), desc="SSCIOD pairs"):
        cols = list(columns[pair])
        bad = pd.DataFrame(prob_values[(prob_combs == pair).all(1)], columns=cols).drop_duplicates()
        matched = df_str[cols + ["__row__"]].merge(bad, on=cols, how="inner")
        yield pair, matched


def get_rate_of_impossible_combinations(df_generated, df_info, prop_ori, prop_gen, columns, combs, values):
    """
    Calculates the rate of impossible combinations in a generated dataset.

    Impossible combinations are cases where a combination of categorical values appears in 
    the generated dataset but was absent in the original dataset.

    Parameters:
    -----------
    df_generated : pd.DataFrame
        The generated dataset containing synthetic data.
    
    df_info : pd.DataFrame
        A DataFrame containing metadata or additional information about the dataset.
        Specifically, it includes geographic attributes under the "Geographical_attribute" column.
    
    prop_ori : np.array
        An array representing the proportions of each combination in the original dataset.
        Used to identify combinations that do not exist in the original data (i.e., prop_ori == 0).
    
    prop_gen : np.array
        An array representing the proportions of each combination in the generated dataset.
        Helps identify combinations that were generated but do not exist in the original dataset 
        (i.e., prop_ori == 0 and prop_gen != 0).
    
    columns : pd.Series or np.array
        A list or array of column names from df_generated, representing different categorical features.
        Used to identify which columns form the impossible combinations.
    
    combs : np.array
        An array representing all possible unique combinations of categorical variables in the dataset.
        The function filters out combinations that exist in df_generated but were absent in the original data.
    
    values : np.array
        An array containing the actual values corresponding to the combs array.
        It holds the specific categorical values that form impossible combinations.

    Returns:
    --------
    tuple (float, float)
        - Rate of impossible combinations **without** geographic attributes.
        - Rate of impossible combinations **with** geographic attributes.
    """
    df_final = df_generated.copy().astype(str)
    df_final["idx"] = df_final.index 
    prob_combs = combs[(prop_ori==0)&(prop_gen!=0)]
    prob_values = values[(prop_ori==0)&(prop_gen!=0)].astype(str)

    geo_array = df_info["Geographical_attribute"].to_numpy()
    prob_cols = columns[prob_combs.astype(int)]
    prob_combs_unique = np.unique(prob_combs.astype(int), axis = 0)
    has_geo = geo_array[prob_combs_unique.astype(int)].any(1)
    prob_combs_non_geo_unique = prob_combs_unique[~has_geo]
    prob_combs_with_geo_unique = prob_combs_unique[has_geo]
    prob_cols_with_geo_unique = columns[prob_combs_with_geo_unique]
    prob_cols_non_geo_unique = columns[prob_combs_non_geo_unique]
    for i in tqdm(range(len(prob_cols_non_geo_unique))):
        cols = prob_cols_non_geo_unique[i]
        prob_values_comb = prob_values[(prob_cols == cols).all(1)]
        bool_array = df_final.index.isin((df_final).merge(pd.DataFrame(prob_values_comb, columns=cols), how='inner').idx)
        df_final = df_final[~bool_array]
    df_final_non_geo = df_final.copy()
    for i in tqdm(range(len(prob_cols_with_geo_unique))):
        cols = prob_cols_with_geo_unique[i]
        prob_values_comb = prob_values[(prob_cols == cols).all(1)]
        bool_array = df_final.index.isin((df_final).merge(pd.DataFrame(prob_values_comb, columns=cols), how='inner').idx)
        df_final = df_final[~bool_array]
    return 1-len(df_final_non_geo)/len(df_generated), 1-len(df_final)/len(df_generated)

def get_proportion_from_original_data(original_data, generated_data):
    '''
    Goal:
    Proportion of generated samples that are identical to a sample from the original data

    Input:
    original_data: either the full dataset or the training dataset
    The training dataset allows to compute how original the samples are
    The full original dataset allows to compute to what extend, the samples are close to the reality/realistic

    generated_data: the synthetic population generated
    
    Output:
    Proportion of generated samples that are identical to a sample from the original data
    '''
    res = np.zeros(len(generated_data),bool)
    for i in tqdm(range(len(generated_data))):
        res[i] = (generated_data[i]==original_data).all(1).any()
    return np.mean(res)

def get_proportion_from_original_data_df(df_original_data, df_generated_data, columns):
    '''
    Goal:
    Proportion of generated samples that are identical to a sample from the original data

    Input:
    original_data: either the full dataset or the training dataset
    The training dataset allows to compute how original the samples are
    The full original dataset allows to compute to what extend, the samples are close to the reality/realistic

    generated_data: the synthetic population generated
    
    Output:
    Proportion of generated samples that are identical to a sample from the original data
    '''
    df_generated_data = df_generated_data[columns]
    df_generated_data = df_generated_data.value_counts().reset_index()
    count = df_generated_data["count"]
    df_generated_data = df_generated_data[columns]
    df_original_data = df_original_data[columns].drop_duplicates()
    count_tot = pd.Series(0, index=df_original_data.index)
    data_concat = pd.concat([df_original_data,df_generated_data])
    count_concat = pd.concat([count_tot,count])
    n_copy = count_concat[data_concat.duplicated()].sum()
    n = count_concat.sum()
    return n_copy/n


def get_proportion_from_original_data_df_not_in_other_df_previous(df_original_data, df_execpt_data, df_generated_data, columns):
    '''
    Goal:
    Proportion of generated samples that are identical to a sample from the original data

    Input:
    original_data: either the full dataset or the training dataset
    The training dataset allows to compute how original the samples are
    The full original dataset allows to compute to what extend, the samples are close to the reality/realistic

    generated_data: the synthetic population generated
    
    Output:
    Proportion of generated samples that are identical to a sample from the original data 
    # \sum_{\hat x\in \hat X}  1_{\hat x \in X\ X_{train]}/|\hat X|
    '''
    df_generated_data = df_generated_data[columns]
    df_generated_data = df_generated_data.value_counts().reset_index()
    count = df_generated_data["count"] # \hat X
    df_generated_data = df_generated_data[columns]
    df_original_data = df_original_data[columns].drop_duplicates()
    df_execpt_data = df_execpt_data[columns].drop_duplicates()
    count_tot = pd.Series(0, index=df_original_data.index) # X
    count_tot_execpt = pd.Series(0, index=df_execpt_data.index) # X train
    data_concat_0 = pd.concat([df_original_data,df_generated_data])
    count_concat_0 = pd.concat([count_tot,count])
    data_concat_1 = pd.concat([df_execpt_data,data_concat_0[data_concat_0.duplicated()]])
    count_concat_1 = pd.concat([count_tot_execpt,count_concat_0[data_concat_0.duplicated()]])
    n_copy = count_concat_0[data_concat_0.duplicated()].sum() # \sum_{\hatx\in\hat X} 1_{\hat x \in X}
    n_copy_both = count_concat_1[data_concat_1.duplicated()].sum() # \sum_{\hatx\in\hat X} 1_{\hat x \in X \cup X_{train]}}
    n = count_concat_0.sum() # |\hat X|
    return (n_copy-n_copy_both)/n # \sum_{\hatx\in\hat X} 1_{\hat x \in X} -  \sum_{\hatx\in\hat X} 1_{\hat x \in X \cup X_{train]}}/|\hat X|
                                #  = \sum_{\hat x\in \hat X}  1_{\hat x \in X\ X_{train]}/|\hat X|

def get_proportion_from_original_data_df_not_in_other_df(df_original_data, df_execpt_data, df_generated_data, columns):
    '''
    Goal:
    Proportion of generated samples that are identical to a sample from the original data

    Input:
    original_data: either the full dataset or the training dataset
    The training dataset allows to compute how original the samples are
    The full original dataset allows to compute to what extend, the samples are close to the reality/realistic

    generated_data: the synthetic population generated
    
    Output:
    Proportion of generated samples that are identical to a sample from the original data
    '''
    df_generated_data = df_generated_data[columns]
    df_generated_data = df_generated_data.value_counts().reset_index()
    count = df_generated_data["count"] # \hat X
    df_generated_data = df_generated_data[columns]
    df_original_data = df_original_data[columns].drop_duplicates()
    df_execpt_data = df_execpt_data[columns].drop_duplicates()
    count_tot = pd.Series(0, index=df_original_data.index) # X
    count_tot_execpt = pd.Series(0, index=df_execpt_data.index) # X train
    data_concat_0 = pd.concat([df_original_data,df_generated_data])
    count_concat_0 = pd.concat([count_tot,count])
    data_concat_1 = pd.concat([df_execpt_data,data_concat_0[data_concat_0.duplicated()]])
    count_concat_1 = pd.concat([count_tot_execpt,count_concat_0[data_concat_0.duplicated()]])
    data_concat_2 = pd.concat([df_execpt_data,df_generated_data])
    count_concat_2 = pd.concat([count_tot_execpt,count])
    n_copy = count_concat_0[data_concat_0.duplicated()].sum() # \sum_{\hatx\in\hat X} 1_{\hat x \in X}
    n_copy_both = count_concat_1[data_concat_1.duplicated()].sum() # \sum_{\hatx\in\hat X} 1_{\hat x \in X \cup X_{train]}}
    n_copy_in_generated = count_concat_2[data_concat_2.duplicated()].sum() # \sum_{\hatx\in\hat X} 1_{\hat x \in X_{train]}}
    n = count.sum() # |\hat X|
    print(n, n_copy, n_copy_both, n_copy_in_generated)
    if (n==n_copy_in_generated):
        return "NA"
    else:
        return (n_copy-n_copy_both)/(n-n_copy_in_generated) 
                                # \sum_{\hatx\in\hat X} 1_{\hat x \in X} -  \sum_{\hatx\in\hat X} 1_{\hat x \in X \cup X_{train]}}/(|\hat X|-\sum_{\hatx\in\hat X} 1_{\hat x \in X_{train]}})
                                #  = \sum_{\hat x\in \hat X}  1_{\hat x \in X\ X_{train]}/(\sum_{\hat x\in\hat X} 1_{\hat x \in \hatX\X_{train]}})

def get_0_proportion_respected(prop_original_data, prop_generated_data):
    '''
    Goal:
    For a given size of comparison (marginal, bivariate, trivariate) computes the proportion of combination in the generated data that is not present in the original data, ie with 0% of apparition. 

    Input:
    prop_original_data: either the full dataset or the training dataset
    The training dataset allows to compute how original the samples are from the training data
    The full original dataset allows to compute to what extend the model has guesses some new combinations

    prop_generated_data: proportion of the synthetic population generated
    
    Output:
    Number of combinations in the generated population that are not present in the original data, number of combinations that are not present in the original data, number of combinations present in the sampled data
    '''
    n_zeros_original = np.sum(prop_original_data==0)
    n_non_zeros_samples_zeros_original = np.sum((prop_generated_data>0)&(prop_original_data==0))
    n_non_zeros_samples = np.sum((prop_generated_data>0))
    return n_non_zeros_samples_zeros_original,n_zeros_original, n_non_zeros_samples