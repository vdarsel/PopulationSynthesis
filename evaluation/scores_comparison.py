import os

import numpy as np
import pandas as pd

from model_launcher import Model_for_Population_Synthesis, Refitting_for_Population_Synthesis
from utils.utils_dir import get_folder_evaluation

METRICS = [r"\overline{SRMSE}_1", r"\overline{SRMSE}_2", r"\overline{SRMSE}_3", "SSCIOD", "Wasserstein-DCR"]
METRICS_VALIDATION = [r"\overline{SRMSE}_3", "SSCIOD", "Wasserstein-DCR"]


def _read_seed_overview_score(config, model):
    """Read the score file produced for the current seed."""
    name = model.termination_saving()
    path = os.path.join(
        get_folder_evaluation(config, name),
        f"overview_score_seed_{config.seed}.csv",
    )
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Score file not found for seed {config.seed}: {path}"
        )

    scores_model = pd.read_csv(path, sep=";", index_col="Metric")
    column = f"{config.attributes_setname}_{config.size_data_str}{name}"

    missing_metrics = [m for m in METRICS if m not in scores_model.index]
    if missing_metrics:
        raise ValueError(f"Missing metrics in {path}: {missing_metrics}")
    if column not in scores_model.columns:
        raise ValueError(f"Missing score column '{column}' in {path}")

    values = []
    for metric in METRICS:
        value = scores_model.loc[metric, column]
        if isinstance(value, str):
            value = value.strip()
            if value.endswith("%"):
                value = float(value[:-1]) / 100.0
            else:
                value = float(value)
        values.append(float(value))
    return np.asarray(values, dtype=float)

def _read_seed_overview_score_validation(config, model):
    mask = np.isin(METRICS, METRICS_VALIDATION)
    return _read_seed_overview_score(config, model)[mask]


def _model_family(model: Model_for_Population_Synthesis|Refitting_for_Population_Synthesis) -> str:
    """Return a seed-independent name for a selected model family."""
    class_name = type(model).__name__
    if isinstance(model, Refitting_for_Population_Synthesis):
        mapping_Refitting = {
            "IPF_Refitting": "IPF",
        }
        return _model_family(model.first_model)+" + "+ mapping_Refitting.get(class_name, class_name)
    # The R_AD/R_BD weights are not in get_hyperparameters() (only the tuned dim is), so they go in the name
    mapping_regularised = {
        "WGAN_R_AD_R_BD": "WGAN",
        "WGAN_embedding_R_AD_R_BD": "WGAN (embedding)",
    }
    if class_name in mapping_regularised:
        return f"{mapping_regularised[class_name]} + R_AD({model.gamma_ad}) + R_BD({model.gamma_bd})"
    mapping = {
        "Diffusion_model": "Diffusion",
        "beta_VAE": "Beta VAE",
        "beta_VAE_embedding": "Beta VAE (embedding)",
        "TVAE": "TVAE",
        "WGAN": "WGAN",
        "WGAN_embedding": "WGAN (embedding)",
        "CTGAN": "CTGAN",
        "Bayesian_Network_hill": "BN Hill",
        "Bayesian_Network_tree": "BN Tree",
        "MCMC_frequentist": "MCMC Frequentist",
        "MCMC_Bayesian": "MCMC Bayesian",
        "LCA": "LCA",
        "Direct_Inflating": "Direct Inflating",
    }
    return mapping.get(class_name, class_name)


def _hyperparameter_string(model):
    values = model.get_hyperparameters()
    if values is None:
        return ""
    if not isinstance(values, tuple):
        values = (values,)
    return ", ".join(str(v) for v in values)


def scores_comparison(config, models: list[Model_for_Population_Synthesis]):
    """Create one seed-specific score comparison in a common folder."""
    rows = []
    for model in models:
        score_values = _read_seed_overview_score(config, model)
        rows.append({
            "Model": _model_family(model),
            "Hyperparameters": _hyperparameter_string(model),
            **dict(zip(METRICS, score_values)),
        })

    scores = pd.DataFrame(rows).set_index("Model")

    # Display only: 3 significant figures (SSCIOD as a percentage). The overview score files
    # and the returned DataFrame keep full precision (used for hyperparameter selection).
    scores_display = scores.copy()
    for metric in METRICS:
        if metric == "SSCIOD":
            scores_display[metric] = scores[metric].map(lambda v: f"{100 * v:.3g}%")
        else:
            scores_display[metric] = scores[metric].map(lambda v: f"{v:.3g}")
    print(scores_display)

    output_path = os.path.join(
        "results",
        config.sample_folder,
        config.variable,
        config.size_data_str,
        f"quick_comparison_seed_{config.seed}.csv",
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    scores_display.to_csv(output_path, sep=";")
    return scores


def get_references_scores_validation(
    config, models: list[Model_for_Population_Synthesis]
) -> np.ndarray:
    for model in models:
        if "_Bayesian_Network_Hill_Climb" in model.termination_saving():
            return _read_seed_overview_score_validation(config, model)
    raise ValueError(
        "No model containing '_Bayesian_Network_Hill_Climb' was found in models list."
    )


def get_best_hyperparameters(
    config,
    models: list[Model_for_Population_Synthesis],
    references_scores: np.ndarray,
    model_target: Model_for_Population_Synthesis,
):
    best_score = float("inf")
    best_hyperparameters = None

    references_scores = np.asarray(references_scores, dtype=float)

    for model in models:
        if isinstance(model, type(model_target)):
            hyperparameters = model.get_hyperparameters()
            scores = _read_seed_overview_score_validation(config, model)
            score = np.sum(scores / references_scores)

            if score < best_score:
                best_score = score
                best_hyperparameters = hyperparameters

    return best_hyperparameters
