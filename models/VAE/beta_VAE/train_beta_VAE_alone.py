from models.VAE.beta_VAE.model_beta_VAE_alone import Beta_VAE
from utils.utils_train import preprocess, TabularDataset

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

import pandas as pd
import numpy as np

import warnings

from tqdm import tqdm
import time

from utils.utils_dir import get_data_dir, get_model_torch_path
from utils.utils_import import get_info_file
from utils.utils_time import save_time

warnings.filterwarnings('ignore')

CAT_ATTRIBUTE_TYPE = ["binary","boolean","category"]
NUM_ATTRIBUTE_TYPE = ["int","float"]

def compute_loss(X_num, X_cat, Recon_X_num, Recon_X_cat, mu_z, logvar_z):
    ce_loss_fn = nn.CrossEntropyLoss()
    
    mse_loss = (X_num - Recon_X_num).pow(2).mean()
    ce_loss = 0
    acc = 0
    total_num = 0

    for idx, x_cat in enumerate(Recon_X_cat):
        if x_cat is not None:
            ce_loss += ce_loss_fn(x_cat, X_cat[:, idx])
            x_hat = x_cat.argmax(dim = -1)
        acc += (x_hat == X_cat[:,idx]).float().sum()
        total_num += x_hat.shape[0]
    
    ce_loss /= (idx + 1)
    acc /= total_num

    temp = 1 + logvar_z - mu_z.pow(2) - logvar_z.exp()

    loss_kld = -0.5 * torch.mean(temp.mean(-1).mean())
    return mse_loss, ce_loss, loss_kld, acc

def train_one_epoch(model, dataloader, optimizer, device, n_cat):
    model.train() # 1. Guarantee train mode at the start of the function
    batch_loss = 0.0
    len_input = 0
    
    for batch_num, batch_cat in dataloader:
        inputs = torch.concat([batch_num, batch_cat], 1).float().to(device)
        x_num_batch = batch_num.float().to(device) 
        x_cat_batch = batch_cat.float().to(device)
        
        recon_x_cat, recon_x_cont, mu, logvar = model(inputs)
        loss = model.loss(recon_x_cat, recon_x_cont, x_cat_batch, x_num_batch, n_cat, mu, logvar)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        batch_loss += loss.item() * len(inputs)
        len_input += len(inputs)
        
    return batch_loss / len_input

def evaluate(model, validation_data, device, n_cat):
    model.eval() # 2. Guarantee eval mode at the start of the function
    X_val_num, X_val_cat = validation_data
    inputs = torch.concat([X_val_num, X_val_cat], 1).float().to(device)
    
    with torch.no_grad():
        recon_cat, recon_num, mu, logvar = model(inputs)
        val_loss = model.loss(recon_cat, recon_num, X_val_cat, X_val_num, n_cat, mu, logvar)
        
    return val_loss.item()


def train_beta_VAE_alone(args, beta, term, k=0):

    print("\n\nTraining beta-VAE on raw data\n\n")

    ##################
    ### Parameters ###
    ##################

    filename_training = args.filename_training

    data_dir = get_data_dir(args)
    
    device = args.device

    path_model_save = get_model_torch_path(args, "model", term)


    T_dict = {}

    T_dict['normalization'] = args.transform.num_normalization
    T_dict['num_nan_policy'] = args.transform.num_nan_policy
    T_dict['cat_nan_policy'] =  args.transform.cat_nan_policy
    T_dict['cat_min_frequency'] = args.transform.cat_min_frequency
    T_dict['cat_min_count'] = args.transform.cat_min_count
    T_dict['cat_encoding'] = args.transform.cat_encoding

    num_epochs = args.beta_VAE.n_epochs + 1
    batch_size = args.beta_VAE.batch_size
    
    #################
    ### Load Data ###
    #################

    info = get_info_file(args)[["Type", "Variable_name"]]
    
    name_num = info["Variable_name"][info["Type"].isin(NUM_ATTRIBUTE_TYPE)].to_list()
    name_cat = info["Variable_name"][info["Type"].isin(CAT_ATTRIBUTE_TYPE)].to_list()

    X_num, X_cat, categories, d_numerical = preprocess(data_dir, filename_training, name_cat, name_num, T_dict, )
    # If num_normalization= "quantile", the output distribution is a normal distribution based on the quantile distribution 
    
    n_cat = len(categories)    
    
    X_train_num, X_validation_num = X_num
    X_train_cat, X_validation_cat = X_cat
    
    X_train_num, X_validation_num = torch.tensor(X_train_num).float(), torch.tensor(X_validation_num).float()
    X_train_cat, X_validation_cat = torch.tensor(X_train_cat), torch.tensor(X_validation_cat)
    
    

    X_train_cat_tab, X_validation_cat_tab = [],[]
    for i,cat in enumerate(categories):
        X_train_cat_tab.append(F.one_hot(X_train_cat[:,i], num_classes=cat))
        X_validation_cat_tab.append(F.one_hot(X_validation_cat[:,i], num_classes=cat))
    
    X_train_cat_one_hot = torch.concat(X_train_cat_tab,1)
    X_validation_cat_one_hot = torch.concat(X_validation_cat_tab,1)
    
    train_data = TabularDataset(X_train_num.float(), X_train_cat_one_hot.float())

    X_validation = torch.concat([X_validation_num,X_validation_cat_one_hot], 1).float().to(device)
    X_validation_num = X_validation_num.float().to(device)
    X_validation_cat_one_hot = X_validation_cat_one_hot.to(device)

    train_loader = DataLoader(
        train_data,
        batch_size = batch_size,
        shuffle = True,
        num_workers = 4,
    )
    
    ######################
    ### Initiate Model ###
    ######################

    if (k!=0):
        model = Beta_VAE(categories, d_numerical, beta, k).to(device)
    else:
        model = Beta_VAE(categories, d_numerical, beta).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print("Number of parameters", num_params)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=20)
    
    ###################
    ### Train Model ###
    ###################
    

    best_loss = float('inf')
    current_lr = optimizer.param_groups[0]['lr']
    patience = 0
    start_time = time.time()
    
    for epoch in range(num_epochs):
            train_loss = train_one_epoch(model, train_loader, optimizer, device, n_cat)
            val_loss = evaluate(model, (X_validation_num, X_validation_cat_one_hot), device, n_cat)
            print(f'Epoch: {epoch}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
            
            # Step the scheduler EXACTLY ONCE per epoch
            scheduler.step(val_loss)
            
            # Check if learning rate updated
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr != current_lr:
                current_lr = new_lr
                print(f"Learning rate updated: {current_lr}")

            # Track early stopping and save best model
            curr_loss = val_loss

            if curr_loss < best_loss:
                best_loss = curr_loss  # Removed .item() since curr_loss is already a float
                patience = 0
                torch.save(model.state_dict(), path_model_save)
            else:
                patience += 1
                if patience == args.beta_VAE.patience_max:
                    print('Early stopping')
                    break 

            # # Save checkpoint every 100 epochs
            # if epoch % 100 == 0:
            #     path_model_save_epoch = get_model_torch_path(args, "model", f'{term}_{epoch}')
            #     torch.save(model.state_dict(), path_model_save_epoch)
    
    ##################
    ### Save Model ###
    ##################
    
    # torch.save(model.state_dict(), path_model_save)

    save_time(start_time, args, term)
