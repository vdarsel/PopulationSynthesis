"""Data loading shared by the models using the CTGAN DataTransformer (TVAE, CTGAN)."""
import os

import numpy as np

from utils.utils_dir import get_data_dir, get_ckpt_dir
from utils.utils_import import import_data
from utils.utils_sample import preprocessing_cat_data_dataframe_sampling

CAT_ATTRIBUTE_TYPE = ["binary","boolean","category"]
NUM_ATTRIBUTE_TYPE = ["int","float"]


def get_transformer_path(args, term):
    """Fitted DataTransformer, saved next to the networks of the same model."""
    return os.path.join(get_ckpt_dir(args), f"data_transformer_{term}.pkl")


def load_training_data(args, info):
    """Training data in the order of the info file: categorical attributes as str, numerical as float."""
    columns = info["Variable_name"].to_list()
    name_cat = info["Variable_name"][info["Type"].isin(CAT_ATTRIBUTE_TYPE)].to_list()
    name_num = info["Variable_name"][info["Type"].isin(NUM_ATTRIBUTE_TYPE)].to_list()

    dataset = import_data(os.path.join(get_data_dir(args), args.filename_training), columns, name_cat)[columns]

    # Missing values, same policies as the other models
    if len(name_cat) > 0 and args.transform.cat_nan_policy == "drop-rows":
        dataset = dataset[~dataset[name_cat].isin(["nan", "None"]).any(axis=1)]
    for name in name_num:
        dataset[name] = dataset[name].astype(float)
        if args.transform.num_nan_policy == "drop-rows":
            dataset = dataset[dataset[name].notna()]
        else:
            dataset[name] = dataset[name].fillna(dataset[name].mean())
    dataset = dataset.reset_index(drop=True)

    dataset, _ = preprocessing_cat_data_dataframe_sampling(dataset, args.transform.cat_min_count, name_cat)
    return dataset, name_cat


def postprocess_generated_data(data, info):
    """Same column order and types as the other models (integers are rounded)."""
    data = data[info["Variable_name"].to_list()].copy()
    for name, type_ in zip(info["Variable_name"], info["Type"]):
        if type_ == "int":
            data[name] = np.round(data[name].astype(float)).astype(int)
        elif type_ == "float":
            data[name] = data[name].astype(float)
    return data
