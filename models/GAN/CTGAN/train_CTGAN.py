import os
import pickle
import time
import warnings
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from models.GAN.CTGAN.model_CTGAN import (Generator_CTGAN, Discriminator_CTGAN, DataSampler,
                                          calc_gradient_penalty, apply_activate, cond_loss)
from utils.utils_CTGAN.data_transformer import DataTransformer
from utils.utils_CTGAN.data_loading import get_transformer_path, load_training_data
from utils.utils_dir import get_ckpt_dir, get_model_torch_path
from utils.utils_import import get_info_file
from utils.utils_time import save_time
from utils.utils_train import set_requires_grad

warnings.filterwarnings('ignore')

# Default values of the original CTGAN, used when the configuration has no CTGAN section
DEFAULT_PARAMETERS_CTGAN = {
    "batch_size": 500,
    "n_epochs": 300,
    "discriminator_steps": 1,
    "pac": 10,
    "log_frequency": True,
    "lr_generator": 2e-4,
    "lr_discriminator": 2e-4,
    "weight_decay": 1e-6,
}


def get_parameters_CTGAN(args):
    parameters = dict(DEFAULT_PARAMETERS_CTGAN)
    if hasattr(args, "CTGAN"):
        config = args.CTGAN if isinstance(args.CTGAN, dict) else vars(args.CTGAN)
        parameters.update(config)
    parameters = SimpleNamespace(**parameters)
    # The batch must be divisible by pac (rows are evaluated pac by pac by the discriminator)
    parameters.batch_size = max(parameters.batch_size // parameters.pac, 1) * parameters.pac
    return parameters


def get_data_sampler_path(args, term):
    return os.path.join(get_ckpt_dir(args), f"data_sampler_{term}.pkl")


def get_conditional_batch(data_sampler, batch_size, device):
    """Conditional vectors (None when there is no categorical attribute)."""
    condvec = data_sampler.sample_condvec(batch_size)
    if condvec is None:
        return None, None, None, None
    c1, m1, col, opt = condvec
    return torch.from_numpy(c1).to(device), torch.from_numpy(m1).to(device), col, opt


def train_CTGAN(args, term, k=256):

    print("\n\nTraining CTGAN on raw data\n\n")

    ##################
    ### Parameters ###
    ##################

    device = args.device
    parameters = get_parameters_CTGAN(args)
    batch_size = parameters.batch_size
    pac = parameters.pac

    path_generator_save = get_model_torch_path(args, "generator", term)
    path_discriminator_save = get_model_torch_path(args, "discriminator", term)
    transformer_save_path = get_transformer_path(args, term)

    #################
    ### Load Data ###
    #################

    info = get_info_file(args)[["Type", "Variable_name"]]

    dataset_train, name_cat = load_training_data(args, info)

    # Mode-specific normalization (numerical) and one-hot encoding (categorical)
    transformer_data = DataTransformer()
    transformer_data.fit(dataset_train, name_cat)
    output_info = transformer_data.output_info_list
    train_data = transformer_data.transform(dataset_train).astype('float32')

    with open(transformer_save_path, "wb") as f:
        pickle.dump(transformer_data, f)

    data_sampler = DataSampler(train_data, output_info, parameters.log_frequency)
    with open(get_data_sampler_path(args, term), "wb") as f:
        pickle.dump(data_sampler.for_generation(), f)

    data_dim = transformer_data.output_dimensions
    cond_dim = data_sampler.dim_cond_vec()
    print("Dimension of the transformed data:", data_dim, "Dimension of the conditional vector:", cond_dim)

    ######################
    ### Initiate Model ###
    ######################

    generator_net = Generator_CTGAN(data_dim, cond_dim, k).to(device)
    discriminator_net = Discriminator_CTGAN(data_dim + cond_dim, k, pac).to(device)

    num_params_1 = sum(p.numel() for p in generator_net.parameters())
    num_params_2 = sum(p.numel() for p in discriminator_net.parameters())
    print("Number of parameters", num_params_1+num_params_2)

    optimizer_G = torch.optim.Adam(generator_net.parameters(), lr=parameters.lr_generator,
                                   betas=(0.5, 0.9), weight_decay=parameters.weight_decay)
    optimizer_D = torch.optim.Adam(discriminator_net.parameters(), lr=parameters.lr_discriminator,
                                   betas=(0.5, 0.9), weight_decay=parameters.weight_decay)

    ###################
    ### Train Model ###
    ###################

    generator_net.train()
    discriminator_net.train()

    steps_per_epoch = max(len(train_data) // batch_size, 1)
    start_time = time.time()

    for epoch in range(parameters.n_epochs):
        pbar = tqdm(range(steps_per_epoch), total=steps_per_epoch)
        pbar.set_description(f"Epoch {epoch+1}/{parameters.n_epochs}")

        loss_G_train = []
        loss_D_train = []

        for _ in pbar:

            ### Discriminator ###
            set_requires_grad(discriminator_net, True)
            for _ in range(parameters.discriminator_steps):
                fakez = generator_net.sample_latent(batch_size, device)
                c1, m1, col, opt = get_conditional_batch(data_sampler, batch_size, device)
                if c1 is None:
                    real = data_sampler.sample_data(train_data, batch_size, None, None)
                else:
                    fakez = torch.cat([fakez, c1], dim=1)
                    # Real rows having the same conditions (shuffled, so they are not paired with the fake ones)
                    perm = np.random.permutation(batch_size)
                    real = data_sampler.sample_data(train_data, batch_size, col[perm], opt[perm])
                    c2 = c1[perm]
                real = torch.from_numpy(real).to(device)

                with torch.no_grad():
                    fakeact = apply_activate(generator_net(fakez), output_info)

                if c1 is not None:
                    fake_cat = torch.cat([fakeact, c1], dim=1)
                    real_cat = torch.cat([real, c2], dim=1)
                else:
                    fake_cat = fakeact
                    real_cat = real

                y_fake = discriminator_net(fake_cat)
                y_real = discriminator_net(real_cat)

                GP_loss = calc_gradient_penalty(discriminator_net, real_cat, fake_cat, device, pac)
                loss_D = -(torch.mean(y_real) - torch.mean(y_fake)) + GP_loss

                optimizer_D.zero_grad()
                loss_D.backward()
                optimizer_D.step()

            ### Generator ###
            set_requires_grad(discriminator_net, False)
            fakez = generator_net.sample_latent(batch_size, device)
            c1, m1, col, opt = get_conditional_batch(data_sampler, batch_size, device)
            if c1 is not None:
                fakez = torch.cat([fakez, c1], dim=1)

            fake = generator_net(fakez)
            fakeact = apply_activate(fake, output_info)

            if c1 is not None:
                y_fake = discriminator_net(torch.cat([fakeact, c1], dim=1))
                cross_entropy = cond_loss(fake, c1, m1, output_info)
            else:
                y_fake = discriminator_net(fakeact)
                cross_entropy = 0

            loss_G = -torch.mean(y_fake) + cross_entropy

            optimizer_G.zero_grad()
            loss_G.backward()
            optimizer_G.step()

            loss_G_train.append(loss_G.item())
            loss_D_train.append(loss_D.item())

        print('epoch: {}, Train loss Discriminator: {:.6f}, Train loss Generator: {:.6f}'.format(
            epoch, np.mean(loss_D_train), np.mean(loss_G_train)))

    ##################
    ### Save Model ###
    ##################

    torch.save(generator_net.state_dict(), path_generator_save)
    torch.save(discriminator_net.state_dict(), path_discriminator_save)

    save_time(start_time, args, term)
