import pickle
import time
import warnings

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from models.VAE.TVAE.model_TVAE import Encoder_TVAE, Decoder_TVAE, loss_function_TVAE, reparametrize
from utils.utils_CTGAN.data_transformer import DataTransformer
from utils.utils_CTGAN.data_loading import get_transformer_path, load_training_data
from utils.utils_dir import get_model_torch_path
from utils.utils_import import get_info_file
from utils.utils_time import save_time
from utils.utils_train import generate_train_validation_set

warnings.filterwarnings('ignore')


def compute_loss(encoder, decoder, real, beta, output_info):
    mu, std, logvar = encoder(real)
    emb = reparametrize(mu, std)
    rec, sigmas = decoder(emb)
    loss_reconstruction, loss_kld = loss_function_TVAE(rec, real, sigmas, mu, logvar, output_info)
    return loss_reconstruction + beta * loss_kld


def train_one_epoch(encoder, decoder, loader, optimizer, device, beta, output_info):
    encoder.train()
    decoder.train()
    batch_loss = 0.0
    len_input = 0
    for (real,) in loader:
        real = real.to(device)
        loss = compute_loss(encoder, decoder, real, beta, output_info)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        decoder.sigma.data.clamp_(0.01, 1.0)

        batch_loss += loss.item() * len(real)
        len_input += len(real)
    return batch_loss / len_input


def evaluate(encoder, decoder, data_validation, beta, output_info):
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        val_loss = compute_loss(encoder, decoder, data_validation, beta, output_info)
    return val_loss.item()


def train_TVAE(args, beta, term, k=256):

    print("\n\nTraining TVAE on raw data\n\n")

    ##################
    ### Parameters ###
    ##################

    beta = float(beta)
    device = args.device

    encoder_save_path = get_model_torch_path(args, "encoder", term)
    decoder_save_path = get_model_torch_path(args, "decoder", term)
    transformer_save_path = get_transformer_path(args, term)

    num_epochs = args.TVAE.n_epochs + 1
    batch_size = args.TVAE.batch_size

    #################
    ### Load Data ###
    #################

    info = get_info_file(args)[["Type", "Variable_name"]]

    dataset_train, name_cat = load_training_data(args, info)

    idx_training, idx_validation = generate_train_validation_set(dataset_train[name_cat])
    dataset_train_train = dataset_train.iloc[idx_training]
    dataset_train_validation = dataset_train.iloc[idx_validation]

    # Mode-specific normalization (numerical) and one-hot encoding (categorical), fitted on the training part
    transformer_data = DataTransformer()
    transformer_data.fit(dataset_train_train, name_cat)
    output_info = transformer_data.output_info_list

    X_train = torch.from_numpy(transformer_data.transform(dataset_train_train).astype('float32'))
    X_validation = torch.from_numpy(transformer_data.transform(dataset_train_validation).astype('float32')).to(device)

    train_loader = DataLoader(TensorDataset(X_train), batch_size=batch_size, shuffle=True, drop_last=False)

    transformed_data_dim = transformer_data.output_dimensions
    print("Dimension of the transformed data:", transformed_data_dim)

    with open(transformer_save_path, "wb") as f:
        pickle.dump(transformer_data, f)

    ######################
    ### Initiate Model ###
    ######################

    encoder = Encoder_TVAE(transformed_data_dim, k).to(device)
    decoder = Decoder_TVAE(k, transformed_data_dim).to(device)

    num_params = sum(p.numel() for p in list(encoder.parameters()) + list(decoder.parameters()))
    print("Number of parameters", num_params)

    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-3, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=20)

    ###################
    ### Train Model ###
    ###################

    best_loss = float('inf')
    current_lr = optimizer.param_groups[0]['lr']
    patience = 0
    start_time = time.time()

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(encoder, decoder, train_loader, optimizer, device, beta, output_info)
        val_loss = evaluate(encoder, decoder, X_validation, beta, output_info)
        print(f'Epoch: {epoch}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

        # Step the scheduler once per epoch
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr != current_lr:
            current_lr = new_lr
            print(f"Learning rate updated: {current_lr}")

        # Early stopping, the best model on the validation set is kept
        if val_loss < best_loss:
            best_loss = val_loss
            patience = 0
            torch.save(encoder.state_dict(), encoder_save_path)
            torch.save(decoder.state_dict(), decoder_save_path)
        else:
            patience += 1
            if patience == args.TVAE.patience_max:
                print('Early stopping')
                break

    save_time(start_time, args, term)
