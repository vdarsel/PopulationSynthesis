import os
# Required by torch.use_deterministic_algorithms for cuBLAS (CUDA >= 10.2).
# Must be set before torch is imported / CUDA is initialised.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import yaml


from conf_fctn import odict,dict2namespace

from utils.utils_dir import get_folder_evaluation

dims = [  20,   62,  200,  632, 2000]
betas = [0.1,0.3,1, 3, 10]
alphas = [0.01, 0.1, 1, 10]

size_validation = 0.5

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # harmless if no GPU
    # Deterministic GPU kernels (bit-identical reruns on the same hardware / software stack)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only: operations without a deterministic implementation emit a warning instead of failing
    torch.use_deterministic_algorithms(True, warn_only=True)

def already_evaluated(config, term):
    dir_path_evaluation_generated_data = get_folder_evaluation(config, term)
    overview_score_path = os.path.join(
        dir_path_evaluation_generated_data,
        f"overview_score_seed_{args.seed}.csv",
    )
    return os.path.isfile(overview_score_path)

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Population Synthesis')
    
    parser.add_argument('--variable', type=str, required=False, default=None)
    parser.add_argument('--size_data', type=float, required=False, default=1)
    
    parser.add_argument('--seed', type=int, required=False, default=0)    
    
    parser.add_argument("--no_evaluation", action='store_true')
    parser.add_argument("--no_sampling", action='store_true')
    parser.add_argument("--force_evaluation", action='store_true')
    parser.add_argument("--force_training", action='store_true')
    parser.add_argument("--force_training_embedding", action='store_true')
    
    parser.add_argument('--Diffusion', action='store_true')
    parser.add_argument('--beta_VAE', action='store_true')
    parser.add_argument('--TVAE', action='store_true')
    parser.add_argument('--beta_VAE_embedded', action='store_true')
    parser.add_argument('--CTGAN', action='store_true')
    parser.add_argument('--WGAN', action='store_true')
    parser.add_argument('--WGAN_R_AD_R_BD', action='store_true')
    parser.add_argument('--WGAN_embedded', action='store_true')
    parser.add_argument('--WGAN_embedded_R_AD_R_BD', action='store_true')
    parser.add_argument("--BN_hill", action='store_true')
    parser.add_argument("--BN_tree", action='store_true')
    parser.add_argument("--LCA", action='store_true')
    parser.add_argument("--MCMC_frequence", action='store_true')
    parser.add_argument("--MCMC_Bayesian", action='store_true')
    parser.add_argument("--Direct_Inflating", action='store_true')
    
    
    parser.add_argument("--IPF_Refitting", action='store_true')

    args = odict(vars(parser.parse_args()))
        
    import os
    import torch
    import numpy as np
    
    seed = args.seed
    set_seed(seed)
    
    from model_launcher import *

    from evaluation.evaluation_from_parameters import full_evaluation
    from evaluation.scores_comparison import scores_comparison, get_references_scores_validation, get_best_hyperparameters

    from utils.utils_dir import get_data_dir
    from utils.split_population import generate_training_data_split
    from utils.utils_check import get_status, is_trained, EVALUATED, SAMPLED

    assert size_validation>=0.5
    
    with open(os.path.join("conf","conf_variable", args.variable + ".yml",), "r") as f:
        config_ = yaml.safe_load(f)
    config = dict2namespace(config_)
    
    config.force_training_embedding = args.force_training_embedding
    config.force_training = args.force_training

    if(args.size_data == int(args.size_data)):
        str_float = "_".join(str(args.size_data).split(".0")[0].split("."))
    else:
        str_float = "_".join(str(args.size_data).split("."))
    
    with open(os.path.join("conf","conf_size",str_float +"%.yml"), "r") as f:
        config_ = yaml.safe_load(f)
    config_2 = dict2namespace(config_)

    for key,val in config_2._get_kwargs():
        setattr(config, key, val)
        
    setattr(config,"seed",args.seed)
    setattr(config,"variable",args.variable)
    setattr(config,"str_float", str_float)
    setattr(config,"size_data_str", str_float+"%")

    # check cuda
    if config.gpu != -1 and torch.cuda.is_available():
        config.device = 'cuda:{}'.format(config.gpu)
    else:
        config.device = 'cpu'
    print("device:", config.device)
    
    # config.filename_training = f"_{seed}".join(config.filename_training.split("."))
    # config.filename_test = f"_{seed}".join(config.filename_test.split("."))
    # config.filename_test_WDCR = f"_{seed}".join(config.filename_test_WDCR.split("."))
    
            
    dir_data =  get_data_dir(config)
    file_training = os.path.join(dir_data, config.filename_training)
    if not os.path.isfile(file_training):
        original_file = os.path.join("data",config.dataname,config.reference_dataset_file)
        generate_training_data_split(config, original_file, args.size_data*0.01, dir_data, 
                                     config.filename_training, config.filename_test, config.filename_test_WDCR)
    
    config.filename_training_origin = config.filename_training
    config.filename_test_origin = config.filename_test
    config.filename_test_WDCR_origin = config.filename_test_WDCR
    config.sample_folder_size_origin = config.sample_folder_size
        
    missing = False
    files = [os.path.join("Validation_split",config.filename_training), 
             os.path.join("Validation_split",config.filename_test), 
             os.path.join("Validation_split",config.filename_test_WDCR)]
    
    for file in files:
        file_dir= os.path.join(dir_data,file)
        if not os.path.isfile(file_dir):
            missing = True
    if missing:
        set_seed(seed)
        dir_data_validation = os.path.join(dir_data, "Validation_split")
        generate_training_data_split(config, file_training, 1-size_validation, dir_data_validation,
                                     config.filename_training, config.filename_test, config.filename_test_WDCR)


    config.filename_training= files[0]
    config.filename_test= files[1]
    config.filename_test_WDCR= files[2]
    config.sample_folder_size = f"{config.sample_folder_size_origin}_val_{str(size_validation).replace(".","_")}"

    models_validation = []
    
    term_val = f"_val_{str(size_validation).replace(".","_")}"
    config.term = term_val
    
    
    if (args.Diffusion):
        for dim in dims:
            model = Diffusion_model(dim, term_val)
            models_validation.append(model)

    if (args.TVAE):
        for dim in dims:
            for beta in betas:
                model = TVAE(beta, dim, term_val)
                models_validation.append(model)

    if (args.beta_VAE):
        for dim in dims:
            for beta in betas:
                model = beta_VAE(beta, dim, term_val)
                models_validation.append(model)

    if (args.beta_VAE_embedded):
        for dim in dims:
            for beta in betas:
                model = beta_VAE_embedding(beta, dim, term_val)
                models_validation.append(model)
        
    if (args.CTGAN):
        for dim in dims:
            model = CTGAN(dim, term_val)
            models_validation.append(model)

        
    if (args.WGAN):
        for dim in dims:
            model = WGAN(dim, term_val)
            models_validation.append(model)

    if (args.WGAN_R_AD_R_BD):
        for dim in dims:
            gamma_ad = config.WGAN.gamma_AD
            gamma_bd = config.WGAN.gamma_BD
            model = WGAN_R_AD_R_BD(dim, gamma_ad, gamma_bd, term_val)
            models_validation.append(model)

    if (args.WGAN_embedded):
        for dim in dims:
            model = WGAN_embedding(dim, term_val)
            models_validation.append(model)

    if (args.WGAN_embedded_R_AD_R_BD):
        for dim in dims:
            gamma_ad = config.WGAN_embedded.gamma_AD
            gamma_bd = config.WGAN_embedded.gamma_BD
            model = WGAN_embedding_R_AD_R_BD(dim, gamma_ad, gamma_bd, term_val)
            models_validation.append(model)
            
        
            
        
    if(args.MCMC_Bayesian):
        for alpha in alphas:
            model = MCMC_Bayesian(alpha, term_val)
            models_validation.append(model)
        

    model = Bayesian_Network_hill(term_val)
    models_validation.append(model)
    
    
    print("\n\n\n***************List of models for Validation***************")
    for model in models_validation:
        print(model.termination_saving())
    print("********************************************\n\n\n")


    for model in models_validation:
        print(f"\n\n***Current Model: {model.termination_saving()}**\n\n")
        status = get_status(config, model.termination_saving())
        if (status == EVALUATED)&(not args.force_evaluation)&(not args.force_training):
            print("Already evaluated\n")
            continue
        
        if (status == EVALUATED):
            status = SAMPLED
        
        if ((status != SAMPLED))|(args.force_training):
            set_seed(seed)
            model.train_if_needed(config)
            if (not args.no_sampling):
                set_seed(seed)
                model.sample(config)
        if (not args.no_evaluation):
            set_seed(seed)
            full_evaluation(config, model.termination_saving())

            

    print(f"\n\n***Compute reference scores**\n")
    ref_score_validation = get_references_scores_validation(config, models_validation)

    term = f""
    config.term = term
    
    models = []

    if (args.Diffusion):
        model = Diffusion_model(1)
        
        dim, = get_best_hyperparameters(config,models_validation, ref_score_validation, model)
        
        print(f"\n****Best hyperparameters for Diffusion****\ndim={dim}\n\n\n")
        
        model = Diffusion_model(dim, term)
        
        models.append(model)

    if (args.TVAE):
        model = TVAE(1,1)
        dim, beta = get_best_hyperparameters(config, models_validation, ref_score_validation, model)
        print(f"\n****Best hyperparameters for TVAE****\ndim={dim}\tbeta={beta}\n\n\n")
        model = TVAE(beta, dim, term)
        models.append(model)

    if (args.beta_VAE):
        model = beta_VAE(1, 1)
        dim, beta = get_best_hyperparameters(config, models_validation, ref_score_validation, model)
        print(f"\n****Best hyperparameters for Beta VAE****\ndim={dim}\tbeta={beta}\n\n\n")
        model = beta_VAE(beta, dim, term)
        models.append(model)

    if (args.beta_VAE_embedded):
        model = beta_VAE_embedding(1, 1)
        dim, beta = get_best_hyperparameters(config, models_validation, ref_score_validation, model)
        print(f"\n****Best hyperparameters for Beta VAE (with embedding)****\ndim={dim}\tbeta={beta}\n\n\n")
        model = beta_VAE_embedding(beta, dim, term)
        models.append(model)

    if (args.CTGAN):
        model = CTGAN(1)
        dim,  = get_best_hyperparameters(config, models_validation, ref_score_validation, model)
        print(f"\n****Best hyperparameters for CTGAN****\ndim={dim}\n\n\n")
        model = CTGAN(dim, term)
        models.append(model)
        
    if (args.WGAN):
        model = WGAN(1)
        dim,  = get_best_hyperparameters(config, models_validation, ref_score_validation, model)
        print(f"\n****Best hyperparameters for WGAN****\ndim={dim}\n\n\n")
        model = WGAN(dim, term)
        models.append(model)
        
    if (args.WGAN_R_AD_R_BD):
        gamma_ad = config.WGAN.gamma_AD
        gamma_bd = config.WGAN.gamma_BD
        model = WGAN_R_AD_R_BD(1,gamma_ad,gamma_bd)
        dim,  = get_best_hyperparameters(config, models_validation, ref_score_validation, model)
        print(f"\n****Best hyperparameters for WGAN (with R_AD & R_BD)****\ndim={dim}\n\n\n")
        model = WGAN_R_AD_R_BD(dim, gamma_ad, gamma_bd, term)
        models.append(model)
        
    if (args.WGAN_embedded):
        model = WGAN_embedding(1)
        dim,  = get_best_hyperparameters(config, models_validation, ref_score_validation, model)
        print(f"\n****Best hyperparameters for WGAN (with embedding)****\ndim={dim}\n\n\n")
        model = WGAN_embedding(dim, term)
        models.append(model)
        
    if (args.WGAN_embedded_R_AD_R_BD):
        gamma_ad = config.WGAN_embedded.gamma_AD
        gamma_bd = config.WGAN_embedded.gamma_BD
        model = WGAN_embedding_R_AD_R_BD(1, gamma_ad, gamma_bd)
        dim,  = get_best_hyperparameters(config, models_validation, ref_score_validation, model)
        print(f"\n****Best hyperparameters for WGAN (with embedding & R_AD & R_BD)****\ndim={dim}\n\n\n")
        model = WGAN_embedding_R_AD_R_BD(dim, gamma_ad, gamma_bd, term)
        models.append(model)
        
    if(args.BN_hill):
        model = Bayesian_Network_hill(term)
        models.append(model)
        
    if(args.BN_tree):
        model = Bayesian_Network_tree(term)
        models.append(model)
        
    if(args.LCA):
        model = LCA()
        models.append(model)
        
    if(args.MCMC_frequence):
        model = MCMC_frequentist(term)
        models.append(model)
        
    if(args.MCMC_Bayesian):
        model = MCMC_Bayesian(1)
        alpha,  = get_best_hyperparameters(config, models_validation, ref_score_validation, model)
        print(f"\n****Best hyperparameters for MCMC (Bayesian)****\nalpha={alpha}\n\n\n")
        model = MCMC_Bayesian(alpha,term)
        models.append(model)
        
    if(args.Direct_Inflating):
        model = Direct_Inflating(term)
        models.append(model)

    
    config.filename_training = config.filename_training_origin
    config.filename_test = config.filename_test_origin
    config.filename_test_WDCR = config.filename_test_WDCR_origin
    config.sample_folder_size = config.sample_folder_size_origin

    if args.IPF_Refitting:
        copy_models = models + []
        for model in copy_models:
            model_IPF = IPF_Refitting(model)
            models.append(model_IPF)
    
    
    print("\n\n\n***************List of models for Comparison***************")
    for model in models:
        print(model.termination_saving())
    print("********************************************\n\n\n")


    for model in models:
        print(f"\n\n***Current Model: {model.termination_saving()}**\n\n")
        status = get_status(config, model.termination_saving())
        if (status == EVALUATED)&(not args.force_evaluation)&(not args.force_training):
            print("Already evaluated\n")
            continue
        
        if (status == EVALUATED):
            status = SAMPLED
        
        if ((status != SAMPLED))|(args.force_training):
            set_seed(seed)
            model.train_if_needed(config)
            if (not args.no_sampling):
                set_seed(seed)
                model.sample(config)
        if (not args.no_evaluation):
            set_seed(seed)
            full_evaluation(config, model.termination_saving())

    
            
    if (not args.no_evaluation):
        print(f"\n\n***Score Comparison**\n")
        scores_comparison(config, models)