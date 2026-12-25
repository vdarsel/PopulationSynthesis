from models.GAN.WGAN_GP.model_WGAN_alone import Generator_Tabular
import os

import torch
import numpy as np
from utils.utils_train import preprocess

import shutil
import pandas as pd

from utils.utils_dir import get_data_dir, get_folder_sampling, get_file_path_sampling
from utils.utils_import import get_info_file, import_torch_model

CAT_ATTRIBUTE_TYPE = ["binary","boolean","category"]
NUM_ATTRIBUTE_TYPE = ["int","float"]

def sample_WGAN_alone(args, term, k = 256):
    
    print("\n\nSampling WGAN model on raw data\n\n")

    ##################
    ### Parameters ###
    ##################
    
    n_sample = args.n_generation
    
    filename_training = args.filename_training
    device = args.device
    
    data_dir = get_data_dir(args)
    
    folder_sampling = get_folder_sampling(args, term)
    sampling_file = get_file_path_sampling(args, term)

    T_dict = {}

    T_dict['normalization'] = args.transform.num_normalization
    T_dict['num_nan_policy'] = args.transform.num_nan_policy
    T_dict['cat_nan_policy'] =  args.transform.cat_nan_policy
    T_dict['cat_min_frequency'] = args.transform.cat_min_frequency
    T_dict['cat_min_count'] = args.transform.cat_min_count
    T_dict['cat_encoding'] = args.transform.cat_encoding
        
    training_file = os.path.join(data_dir, filename_training)

    n_batch = args.batch_size_generation
    n = int(np.ceil(n_sample/n_batch))

    if (not os.path.isdir(folder_sampling)):
        os.makedirs(folder_sampling)    
    
    #################
    ### Load Data ###
    #################

    info = get_info_file(args)[["Type", "Variable_name"]]


    info = get_info_file(args)[["Type", "Variable_name"]]


    idx_cat = np.arange(len(info))[info["Type"].isin(CAT_ATTRIBUTE_TYPE)]
    idx_num = np.arange(len(info))[info["Type"].isin(NUM_ATTRIBUTE_TYPE)]
    name_cat = info["Variable_name"][info["Type"].isin(CAT_ATTRIBUTE_TYPE)]
    name_num = info["Variable_name"][info["Type"].isin(NUM_ATTRIBUTE_TYPE)]

    _, _, categories, d_numerical, num_inverse, cat_inverse = preprocess(data_dir, filename_training, name_cat, name_num, T_dict, inverse=True )

    ####################
    ### Import Model ###
    ####################

    import_model = import_torch_model(args, "generator", term, device)

    model = Generator_Tabular(categories, d_numerical,k).to(device)

    model.load_state_dict(import_model)

    model.to(device)
    
    model.eval()

    ################
    ### Sampling ###
    ################

    tot= 0
    syn_num = np.zeros((n_sample, d_numerical), dtype=float)
    syn_cat = np.zeros((n_sample,len(categories)), dtype=int)

    i=0
    with torch.no_grad():
        for i in range(0,n*n_batch,n_batch):
            n_samples = min(n_sample-tot, n_batch)
            x_hat_cat, x_hat_num = model.sample(n_samples, device)
            syn_cat_temp = []
            for pred in x_hat_cat:
                syn_cat_temp.append(torch.multinomial(pred, 1).squeeze(1))
            syn_num_temp = x_hat_num.cpu().detach().numpy()
            syn_cat_temp = torch.stack(syn_cat_temp).t().cpu().numpy()

            syn_cat[i:i+n_batch] = syn_cat_temp.copy()
            syn_num[i:i+n_batch] = syn_num_temp.copy()
            tot+=n_samples

    syn_num = num_inverse(syn_num)
    syn_cat = cat_inverse(syn_cat)

    final_data = np.zeros((n_sample,len(info)), dtype=object)

    for i,id_cat in enumerate(idx_cat):
        final_data[:,id_cat] = syn_cat[:,i]
        
    for i,id_num in enumerate(idx_num):
        if(info["Type"][id_num]=="int"):
            final_data[:,id_num] = np.round(syn_num[:,i].astype(float)).astype(int)
        else:
            final_data[:,id_num] = syn_num[:,i]
    
    #################
    ### Save data ###
    #################

    (pd.DataFrame(final_data, columns=info["Variable_name"]).to_csv(sampling_file,sep=";", index=False))
    shutil.copyfile(os.path.join("conf","conf_variable",args.variable+".yml"), os.path.join(folder_sampling, args.variable + ".yml"))
    shutil.copyfile(os.path.join("conf","conf_size", args.str_float + "%.yml"), os.path.join(folder_sampling, args.str_float + "%.yml"))
