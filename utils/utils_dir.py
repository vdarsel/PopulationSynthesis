import os
import re


def get_info_path(config):
    datapath = "data"
    dataname = config.dataname
    infoname = config.infoname
    return os.path.join(datapath, dataname, infoname)


def get_data_dir(config):
    datapath = "data"
    dataname = config.dataname
    return os.path.join(datapath, dataname, config.data_folder_size, str(config.seed))


def get_testing_data_dir(config):
    datapath = "data"
    dataname = config.dataname
    dataname_evaluation = config.dataset_evaluation
    if dataname == dataname_evaluation:
        return os.path.join(datapath, dataname, config.data_folder_size, str(config.seed))
    return os.path.join(datapath, dataname_evaluation)


def get_ckpt_dir(config):
    """Return a seed-specific checkpoint directory.

    Results are shared across seeds, but trained models are not: each seed
    must have an independent checkpoint and embedding cache.
    """
    return os.path.join(
        "ckpt",
        config.folder_save,
        config.size_data_str,
        f"seed_{config.seed}",
    )



def get_unique_value_dir(config):
    """Return a seed-specific checkpoint directory.

    Results are shared across seeds, but trained models are not: each seed
    must have an independent checkpoint and embedding cache.
    """
    return os.path.join(
        "results",
        "Proportion_save",
        "Unique_Values",
        config.dataname, 
        config.data_folder_size, 
        str(config.seed),
        config.filename_training.split(".")[0]
    )




def get_common_model_term(term):
    """Collapse a concrete model termination to a seed/hyperparameter-independent family term.

    Tuned hyperparameters (dim, beta, alpha) are dropped. The R_AD/R_BD weights are fixed
    in the configuration (not tuned), so they are kept: changing them gives another folder.
    Patterns are tried in order, the R_AD_R_BD variants before the plain WGAN they start like.
    """
    gammas = r"_gamma_ad_(.+?)_gamma_bd_([^_]+(?:_\d+)?)"
    patterns = (
        (r"_beta_VAE_\(embedding\)_", "_beta_VAE_(embedding)"),
        (r"_beta_VAE_beta_", "_beta_VAE"),
        (r"_TVAE_beta_", "_TVAE"),
        (r"_WGAN_\(embedding\)_\d+" + gammas, r"_WGAN_(embedding)_R_AD_R_BD_gamma_ad_\1_gamma_bd_\2"),
        (r"_WGAN_\(embedding\)_", "_WGAN_(embedding)"),
        (r"_WGAN_\d+" + gammas, r"_WGAN_R_AD_R_BD_gamma_ad_\1_gamma_bd_\2"),
        (r"_WGAN_", "_WGAN"),
        (r"_CTGAN_", "_CTGAN"),
        (r"_diffusion_", "_diffusion"),
        (r"_MCMC_Bayesian_", "_MCMC_Bayesian"),
    )
    for pattern, replacement in patterns:
        match = re.match(pattern, term)
        if match:
            return match.expand(replacement)
    return term


def get_folder_sampling(config, term=""):
    """Return the common result folder for a model/configuration.

    The seed is deliberately NOT part of this path. Seed-specific files are
    identified by their filenames instead.
    """
    folder_term = (
        get_common_model_term(term)
        if getattr(config, "common_result_folder", False)
        else term
    )
    res = os.path.join(
        "results",
        config.sample_folder,
        config.variable,
        config.size_data_str,
        config.folder_save + folder_term,
    )
    os.makedirs(res, exist_ok=True)
    return res


def get_folder_evaluation(config, term=""):
    folder_sampling = get_folder_sampling(config, term)
    folder_evaluation = os.path.join(
        folder_sampling,
        f"Evaluation_on_{config.dataset_evaluation}_seed_{config.seed}",
    )
    os.makedirs(folder_evaluation, exist_ok=True)
    return folder_evaluation


def get_filename_sampling(config):
    """Seed-specific generated-population filename."""
    return f"generated_population_{config.n_generation}_seed_{config.seed}"


def get_file_path_sampling(config, term=""):
    filename_sampling = get_filename_sampling(config)
    folder_sampling = get_folder_sampling(config, term)
    return os.path.join(folder_sampling, filename_sampling + ".csv")


def get_encoded_filename(config, term):
    path_model_save = get_ckpt_dir(config)
    os.makedirs(path_model_save, exist_ok=True)
    return os.path.join(path_model_save, "encoded_generated" + term + ".npy")


def get_model_torch_path(config, name_model, term):
    path_model_save = get_ckpt_dir(config)
    model_path = os.path.join(path_model_save, name_model + "_" + term + ".pt")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    return model_path
