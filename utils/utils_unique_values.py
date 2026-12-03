import numpy as np
from utils.utils_dir import get_unique_value_dir
import os

def get_dict_unique_values(config, dataset):
    dict_unique_values = {}
    for col in dataset.columns:
        folder_unique_file = get_unique_value_dir(config)
        unique_file =  os.path.join(folder_unique_file,f"unique_values_{col}.npy")
        if (not os.path.isfile(unique_file)):
            if (not os.path.isdir(folder_unique_file)):
                os.makedirs(folder_unique_file)
            unique_values = np.sort(dataset[col].unique())
            np.save(unique_file, unique_values, allow_pickle=True)   
        unique_values = np.load(unique_file, allow_pickle=True).astype(str)
        dict_unique_values[col] = np.sort(unique_values)
        
    return dict_unique_values