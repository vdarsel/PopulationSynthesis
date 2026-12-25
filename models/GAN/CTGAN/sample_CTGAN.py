import os
import pickle
import shutil

import numpy as np
import torch

from models.GAN.CTGAN.model_CTGAN import Generator_CTGAN, apply_activate
from models.GAN.CTGAN.train_CTGAN import get_data_sampler_path
from utils.utils_CTGAN.data_loading import get_transformer_path, postprocess_generated_data
from utils.utils_dir import get_folder_sampling, get_file_path_sampling
from utils.utils_import import get_info_file, import_torch_model


def load_pickle(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found: train the CTGAN again (--force_training)")
    with open(path, "rb") as f:
        return pickle.load(f)


def sample_CTGAN(args, term, k=256):

    print("\n\nSampling CTGAN model on raw data\n\n")

    ##################
    ### Parameters ###
    ##################

    device = args.device
    n_sample = args.n_generation
    n_batch = args.batch_size_generation

    folder_sampling = get_folder_sampling(args, term)
    sampling_file = get_file_path_sampling(args, term)

    ##############################################
    ### Import Data transform and data sampler ###
    ##############################################

    info = get_info_file(args)[["Type", "Variable_name"]]

    transformer_data = load_pickle(get_transformer_path(args, term))
    data_sampler = load_pickle(get_data_sampler_path(args, term))
    output_info = transformer_data.output_info_list

    data_dim = transformer_data.output_dimensions
    cond_dim = data_sampler.dim_cond_vec()

    ####################
    ### Import Model ###
    ####################

    generator_net = Generator_CTGAN(data_dim, cond_dim, k).to(device)
    generator_net.load_state_dict(import_torch_model(args, "generator", term, device))
    generator_net.eval()

    ################
    ### Sampling ###
    ################

    data = []
    tot = 0
    with torch.no_grad():
        while tot < n_sample:
            n_samples = min(n_sample - tot, n_batch)
            fakez = generator_net.sample_latent(n_samples, device)
            # Conditions drawn with the frequencies of the training data
            condvec = data_sampler.sample_original_condvec(n_samples)
            if condvec is not None:
                fakez = torch.cat([fakez, torch.from_numpy(condvec).to(device)], dim=1)
            fakeact = apply_activate(generator_net(fakez), output_info)
            data.append(fakeact.cpu().numpy())
            tot += n_samples

    data = np.concatenate(data, axis=0)
    data = transformer_data.inverse_transform(data)
    data = postprocess_generated_data(data, info)

    #################
    ### Save data ###
    #################

    if (not os.path.isdir(folder_sampling)):
        os.makedirs(folder_sampling)

    data.to_csv(sampling_file, sep=";", index=False)
    shutil.copyfile(os.path.join("conf","conf_variable",args.variable+".yml"), os.path.join(folder_sampling, args.variable + ".yml"))
    shutil.copyfile(os.path.join("conf","conf_size", args.str_float + "%.yml"), os.path.join(folder_sampling, args.str_float + "%.yml"))
