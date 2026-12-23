"""
Pairs of modalities that explain the structural zeros (SSCIOD) of the generated populations.

For every selected model and training size, the generated individuals counted as structural
zeros by the SSCIOD are inspected: the pairs of modalities never observed in training ∪ testing
(and the values never observed at all, e.g. Age = 107) are counted, and the top X are written in
a LaTeX table (one block per model and size).

Usage (same arguments as full_process.py, the models must already be sampled and evaluated):
    python get_worst_duo.py --variable socio --size_data 0.03 1 --seed 0 --Diffusion --BN_hill --top 6

Models with hyperparameters (Diffusion, beta VAE, WGAN, MCMC Bayesian) use the best
hyperparameters selected on the validation split, exactly as full_process.py does.
"""
import os
import argparse
import warnings

import numpy as np
import pandas as pd
import yaml

from conf_fctn import odict, dict2namespace
from full_process import dims, betas, alphas, size_validation

STRUCTURAL_ZERO_UNOBSERVED_VALUE = r"\textit{value never observed}"
DEFAULT_CAPTION = r"Undesired pairs of attributes most present in \textit{structural zeros} for different models"
DEFAULT_LABEL = "tab:structural_zeros_criteria"


##########################
### Configuration      ###
##########################

def get_str_float(size_data):
    if (size_data == int(size_data)):
        return "_".join(str(size_data).split(".0")[0].split("."))
    return "_".join(str(size_data).split("."))


def load_config(variable, size_data, seed):
    """Same configuration as full_process.py (testing part, original training files)."""
    with open(os.path.join("conf", "conf_variable", variable + ".yml"), "r") as f:
        config = dict2namespace(yaml.safe_load(f))

    str_float = get_str_float(size_data)
    with open(os.path.join("conf", "conf_size", str_float + "%.yml"), "r") as f:
        config_2 = dict2namespace(yaml.safe_load(f))
    for key, val in config_2._get_kwargs():
        setattr(config, key, val)

    setattr(config, "seed", seed)
    setattr(config, "variable", variable)
    setattr(config, "str_float", str_float)
    setattr(config, "size_data_str", str_float + "%")
    config.term = ""
    return config


##########################
### Model selection    ###
##########################

def build_validation_models(args, term_val):
    from model_launcher import (Diffusion_model, beta_VAE, beta_VAE_embedding, WGAN, WGAN_embedding,
                                MCMC_Bayesian, Bayesian_Network_hill)
    models = []
    if args.Diffusion:
        models += [Diffusion_model(dim, term_val) for dim in dims]
    if args.beta_VAE:
        models += [beta_VAE(beta, dim, term_val) for dim in dims for beta in betas]
    if args.beta_VAE_embedded:
        models += [beta_VAE_embedding(beta, dim, term_val) for dim in dims for beta in betas]
    if args.WGAN:
        models += [WGAN(dim, term_val) for dim in dims]
    if args.WGAN_embedded:
        models += [WGAN_embedding(dim, term_val) for dim in dims]
    if args.MCMC_Bayesian:
        models += [MCMC_Bayesian(alpha, term_val) for alpha in alphas]
    models.append(Bayesian_Network_hill(term_val))  # reference for the hyperparameter selection
    return models


def select_models(args, config):
    """Models compared in full_process.py, with their best hyperparameters for this size and seed."""
    from model_launcher import (Diffusion_model, beta_VAE, beta_VAE_embedding, WGAN, WGAN_embedding,
                                MCMC_Bayesian, MCMC_frequentist, Bayesian_Network_hill,
                                Bayesian_Network_tree, LCA, Direct_Inflating, IPF_Refitting)
    from evaluation.scores_comparison import get_references_scores_validation, get_best_hyperparameters

    term = ""
    tuned = args.Diffusion or args.beta_VAE or args.beta_VAE_embedded or args.WGAN \
        or args.WGAN_embedded or args.MCMC_Bayesian
    if tuned:
        term_val = f"_val_{str(size_validation).replace('.', '_')}"
        models_validation = build_validation_models(args, term_val)
        ref_score_validation = get_references_scores_validation(config, models_validation)

        def best(model_target):
            return get_best_hyperparameters(config, models_validation, ref_score_validation, model_target)

    models = []
    if args.Diffusion:
        dim, = best(Diffusion_model(1))
        models.append(Diffusion_model(dim, term))
    if args.beta_VAE:
        dim, beta = best(beta_VAE(1, 1))
        models.append(beta_VAE(beta, dim, term))
    if args.beta_VAE_embedded:
        dim, beta = best(beta_VAE_embedding(1, 1))
        models.append(beta_VAE_embedding(beta, dim, term))
    if args.WGAN:
        dim, = best(WGAN(1))
        models.append(WGAN(dim, term))
    if args.WGAN_embedded:
        dim, = best(WGAN_embedding(1))
        models.append(WGAN_embedding(dim, term))
    if args.BN_hill:
        models.append(Bayesian_Network_hill(term))
    if args.BN_tree:
        models.append(Bayesian_Network_tree(term))
    if args.LCA:
        models.append(LCA())
    if args.MCMC_frequence:
        models.append(MCMC_frequentist(term))
    if args.MCMC_Bayesian:
        alpha, = best(MCMC_Bayesian(1))
        models.append(MCMC_Bayesian(alpha, term))
    if args.Direct_Inflating:
        models.append(Direct_Inflating(term))
    if args.IPF_Refitting:
        models += [IPF_Refitting(model) for model in list(models)]
    return models


##########################
### Worst duos         ###
##########################

def compute_worst_duos(config, term, include_geo=True):
    """
    Count, among the generated individuals that are structural zeros, how many carry each
    unobserved pair of modalities (and each never-observed value).

    Returns
    -------
    (pd.DataFrame, float)
        One row per pair of modalities (Variable 1, Value 1, Variable 2, Value 2, Count,
        Proportion of structural zeros), sorted by decreasing count; and the SSCIOD
        (computed with the same rules as get_SSCIOD).
    """
    from utils.utils_import import get_info_file
    from utils.utils_dir import get_folder_evaluation, get_file_path_sampling, get_filename_sampling
    from utils.utils_unique_values import get_dict_unique_values
    from evaluation.evaluation_from_parameters import (load_data, load_reference_datasets,
                                                       get_reference_proportion_files)
    from evaluation.metrics_originality import (prepare_generated_for_SSCIOD, get_out_of_support_mask,
                                                iter_unobserved_pair_matches)

    df_info = get_info_file(config)
    columns = df_info["Variable_name"].to_numpy()

    proportion_test_file, proportion_train_file = get_reference_proportion_files(config)
    file_generated = get_file_path_sampling(config, term)
    file_prop_gen = os.path.join(get_folder_evaluation(config, term), "Proportion_save",
                                 get_filename_sampling(config) + "_2.npy")
    required = [file_generated, file_prop_gen, f"{proportion_test_file}_2.npy",
                f"{proportion_test_file}_2_values.npy", f"{proportion_test_file}_2_comb.npy",
                f"{proportion_train_file}_2.npy"]
    missing = [f for f in required if not os.path.isfile(f)]
    if missing:
        raise FileNotFoundError("Missing files (run full_process.py with this model first):\n  "
                                + "\n  ".join(missing))

    dataset_train, dataset_test, _ = load_reference_datasets(config, df_info)
    dict_unique_values = get_dict_unique_values(config, pd.concat([dataset_test, dataset_train], ignore_index=True))
    df_sample = load_data(file_generated, df_info)

    prop_gen = np.load(file_prop_gen)
    prop_observed = np.load(f"{proportion_test_file}_2.npy") + np.load(f"{proportion_train_file}_2.npy")
    values = np.load(f"{proportion_test_file}_2_values.npy", allow_pickle=True)
    combs = np.load(f"{proportion_test_file}_2_comb.npy")

    df, is_geo, is_num = prepare_generated_for_SSCIOD(
        df_sample, df_info, columns, dict_unique_values,
        getattr(config, "ssciod_out_of_support", "structural_zero"))
    out_support = get_out_of_support_mask(df, columns, is_num, dict_unique_values)

    kept_columns = np.ones(len(columns), bool) if include_geo else ~is_geo
    structural_zero = out_support[:, kept_columns].any(1)

    records = []
    for pair, matched in iter_unobserved_pair_matches(df, columns, prop_observed, prop_gen, combs, values):
        if not kept_columns[pair].all():
            continue
        structural_zero[matched["__row__"].to_numpy()] = True
        cols = list(columns[pair])
        for (value_1, value_2), count in matched.groupby(cols).size().items():
            records.append((cols[0], value_1, cols[1], value_2, int(count)))

    # Values never observed at all: every pair containing them is unobserved
    for j in np.flatnonzero(kept_columns):
        counts = df.loc[out_support[:, j], columns[j]].astype(str).value_counts()
        for value, count in counts.items():
            records.append((columns[j], value, None, None, int(count)))

    res = pd.DataFrame(records, columns=["Variable 1", "Value 1", "Variable 2", "Value 2", "Count"])
    n_structural_zero = int(structural_zero.sum())
    res["Proportion of structural zeros"] = res["Count"] / n_structural_zero if n_structural_zero else 0.0
    res = res.sort_values("Count", ascending=False, kind="stable").reset_index(drop=True)
    return res, float(structural_zero.mean())


##########################
### LaTeX              ###
##########################

LATEX_ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def latex_escape(text):
    return "".join(LATEX_ESCAPE.get(c, c) for c in str(text))


def load_labels(path):
    """
    Optional YAML file giving readable names:
        variables:
          HouseholdSize: Number of persons in the household
        modalities:
          Diploma:
            "1": Out of scope (under 14)
    """
    if path is None:
        return {}, {}
    with open(path, "r", encoding="utf-8") as f:
        labels = yaml.safe_load(f) or {}
    variables = {str(k): str(v) for k, v in (labels.get("variables") or {}).items()}
    modalities = {str(var): {str(k): str(v) for k, v in (mods or {}).items()}
                  for var, mods in (labels.get("modalities") or {}).items()}
    return variables, modalities


def format_criterion(variable, value, variables_labels, modalities_labels):
    if variable is None:
        return STRUCTURAL_ZERO_UNOBSERVED_VALUE
    name = variables_labels.get(variable, variable)
    value_label = modalities_labels.get(variable, {}).get(str(value), value)
    return f"{latex_escape(name)} = {latex_escape(value_label)}"


def latex_block(model_name, size_label, metric_label, ssciod, df_worst, top, variables_labels, modalities_labels):
    lines = [
        r"\caption*{\texttt{" + latex_escape(model_name) + "} (" + size_label + r"\%) "
        + metric_label + f": {100 * ssciod:.2f}" + r"\%}",
        r"\begin{tabular}{|llr|}",
        r"\hline",
        r"Criteria 1 & Criteria 2 & Proportion of \textit{structural zeros} \\",
        r"\hline",
    ]
    for _, row in df_worst.head(top).iterrows():
        criterion_1 = format_criterion(row["Variable 1"], row["Value 1"], variables_labels, modalities_labels)
        criterion_2 = format_criterion(row["Variable 2"], row["Value 2"], variables_labels, modalities_labels)
        proportion = f"{round(100 * row['Proportion of structural zeros'], 1):g}" + r"\%"
        lines.append(f"{criterion_1} & {criterion_2} & {proportion} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    return lines


def latex_table(blocks, caption, label):
    indent = " " * 8
    lines = [r"\begin{table}[]", indent + r"\centering", indent + r"\tiny"]
    for k, block in enumerate(blocks):
        if k > 0:
            lines.append(indent + r"\caption*{}")
        lines += [indent + line for line in block]
    lines += [indent + r"\normalsize", indent + r"\caption{" + caption + "}",
              indent + r"\label{" + label + "}", r"\end{table}"]
    return "\n".join(lines)


##########################
### Main               ###
##########################

def main(args):
    from evaluation.scores_comparison import _model_family
    from utils.utils_dir import get_folder_evaluation

    variables_labels, modalities_labels = load_labels(args.labels)
    include_geo = not args.without_geo
    metric_label = "SSCIOD" if include_geo else "SSCIOD (without geo)"
    suffix = "" if include_geo else "_without_geo"

    entries = {}  # model family -> list of LaTeX blocks (one per size), in order of selection
    config = None
    for size_data in args.size_data:
        config = load_config(args.variable, size_data, args.seed)
        models = select_models(args, config)
        for model in models:
            name = model.termination_saving()
            family = _model_family(model)
            print(f"\n***{args.variable} {config.size_data_str} seed {args.seed}: {name}***")
            try:
                df_worst, ssciod = compute_worst_duos(config, name, include_geo)
            except FileNotFoundError as e:
                warnings.warn(f"Skipped {name} ({config.size_data_str}): {e}")
                continue

            csv_path = os.path.join(get_folder_evaluation(config, name), f"worst_duos_seed_{args.seed}{suffix}.csv")
            df_worst.to_csv(csv_path, sep=";", index=False)
            print(f"{metric_label}: {100 * ssciod:.2f}%  (full list saved in {csv_path})")
            print(df_worst.head(args.top).to_string(index=False))

            size_label = config.str_float.replace("_", ".")
            entries.setdefault(family, []).append(
                latex_block(family, size_label, metric_label, ssciod, df_worst, args.top,
                            variables_labels, modalities_labels))

    blocks = [block for family_blocks in entries.values() for block in family_blocks]
    if not blocks:
        print("No model could be analysed.")
        return
    text = latex_table(blocks, args.caption, args.label)

    output = args.output
    if output is None:
        output = os.path.join("results", config.sample_folder, args.variable,
                              f"worst_duos_top_{args.top}_seed_{args.seed}{suffix}.tex")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)
    print(f"\nLaTeX table saved in {output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Worst pairs of modalities explaining the structural zeros (SSCIOD)')

    parser.add_argument('--variable', type=str, required=True)
    parser.add_argument('--size_data', type=float, nargs="+", required=False, default=[1],
                        help="One or several training sizes (in %%), e.g. --size_data 0.03 1")
    parser.add_argument('--seed', type=int, required=False, default=0)

    parser.add_argument('--top', type=int, required=False, default=6, help="Number of pairs per model and size")
    parser.add_argument('--without_geo', action='store_true', help="Ignore geographical attributes (SSCIOD without geo)")
    parser.add_argument('--labels', type=str, required=False, default=None,
                        help="YAML file with readable variable / modality names")
    parser.add_argument('--output', type=str, required=False, default=None, help="Path of the .tex file")
    parser.add_argument('--caption', type=str, required=False, default=DEFAULT_CAPTION)
    parser.add_argument('--label', type=str, required=False, default=DEFAULT_LABEL)

    parser.add_argument('--Diffusion', action='store_true')
    parser.add_argument('--beta_VAE', action='store_true')
    parser.add_argument('--beta_VAE_embedded', action='store_true')
    parser.add_argument('--WGAN', action='store_true')
    parser.add_argument('--WGAN_embedded', action='store_true')
    parser.add_argument("--BN_hill", action='store_true')
    parser.add_argument("--BN_tree", action='store_true')
    parser.add_argument("--LCA", action='store_true')
    parser.add_argument("--MCMC_frequence", action='store_true')
    parser.add_argument("--MCMC_Bayesian", action='store_true')
    parser.add_argument("--Direct_Inflating", action='store_true')
    parser.add_argument("--IPF_Refitting", action='store_true')

    args = odict(vars(parser.parse_args()))
    main(args)
