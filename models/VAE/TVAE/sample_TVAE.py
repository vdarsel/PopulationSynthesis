import os
import pickle
import shutil

import numpy as np
import torch

from models.VAE.TVAE.model_TVAE import Decoder_TVAE
from utils.utils_CTGAN.data_loading import get_transformer_path, postprocess_generated_data
from utils.utils_dir import get_folder_sampling, get_file_path_sampling
from utils.utils_import import get_info_file, import_torch_model


def sample_TVAE(args, beta, term, k=256):

    print("\n\nSampling TVAE model on raw data\n\n")

    ##################
    ### Parameters ###
    ##################

    device = args.device
    n_sample = args.n_generation
    n_batch = args.batch_size_generation

    folder_sampling = get_folder_sampling(args, term)
    sampling_file = get_file_path_sampling(args, term)

    #############################
    ### Import Data transform ###
    #############################

    info = get_info_file(args)[["Type", "Variable_name"]]

    transformer_path = get_transformer_path(args, term)
    if not os.path.isfile(transformer_path):
        raise FileNotFoundError(f"{transformer_path} not found: train the TVAE again (--force_training)")
    with open(transformer_path, "rb") as f:
        transformer_data = pickle.load(f)

    transformed_data_dim = transformer_data.output_dimensions

    ####################
    ### Import Model ###
    ####################

    decoder = Decoder_TVAE(k, transformed_data_dim).to(device)
    decoder.load_state_dict(import_torch_model(args, "decoder", term, device))
    decoder.eval()

    ################
    ### Sampling ###
    ################

    data = []
    tot = 0
    with torch.no_grad():
        while tot < n_sample:
            n_samples = min(n_sample - tot, n_batch)
            fake, sigmas = decoder.sample(n_samples, device, transformer_data.output_info_list)
            data.append(fake.cpu().numpy())
            tot += n_samples

    data = np.concatenate(data, axis=0)
    data = transformer_data.inverse_transform(data, sigmas.cpu().numpy())

    data = postprocess_generated_data(data, info)

    #################
    ### Save data ###
    #################

    if (not os.path.isdir(folder_sampling)):
        os.makedirs(folder_sampling)

    data.to_csv(sampling_file, sep=";", index=False)
    shutil.copyfile(f"conf/conf_variable/{args.variable}.yml", f"{folder_sampling}/{args.variable}.yml")
    shutil.copyfile(f"conf/conf_size/{args.str_float}%.yml", f"{folder_sampling}/{args.str_float}%.yml")
