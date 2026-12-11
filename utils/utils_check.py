import os

from utils.utils_dir import get_file_path_sampling, get_folder_evaluation, get_model_torch_path

EVALUATED = "evaluated"
SAMPLED = "sampled"
MISSING = "missing"


def is_evaluated(config, term):
    return os.path.exists(os.path.join(get_folder_evaluation(config, term), f"overview_score_seed_{config.seed}.csv"))


def is_sampled(config, term):
    return os.path.isfile(get_file_path_sampling(config, term))


def is_trained(config, term, name_model="model"):
    return os.path.isfile(get_model_torch_path(config, name_model, term))


def get_status(config, term):
    """State of the model identified by `term` for the current config (area, validation, epochs...):
    EVALUATED if the scores exist, SAMPLED if only the generated population exists, MISSING otherwise."""
    if is_evaluated(config, term):
        return EVALUATED
    if is_sampled(config, term):
        return SAMPLED
    return MISSING
