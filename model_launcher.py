import os

from models.Embedding.Transformer_VAE.train_Transformer_VAE import learn_encoding_Transformer_VAE
from models.Embedding.Transformer_VAE.sample_Transformer_VAE import decode_Transformer_VAE

from models.Diffusion.Diffusion_Embedded_data.train_Diffusion_Embedded_Data import train_Diffusion_from_embedded_data
from models.Diffusion.Diffusion_Embedded_data.sample_Diffusion_Embedded_Data import sample_Diffusion_from_embedded_data

from models.VAE.TVAE.train_TVAE import train_TVAE
from models.VAE.TVAE.sample_TVAE import sample_TVAE


from models.GAN.WGAN_GP.train_WGAN_alone import train_WGAN_alone
from models.GAN.WGAN_GP.sample_WGAN_alone import sample_WGAN_alone

from models.GAN.WGAN_GP_embeded_data.train_WGAN_embedded import train_WGAN_embedding_data
from models.GAN.WGAN_GP_embeded_data.sample_WGAN_embedded import sample_WGAN_embedding_data

from models.GAN.CTGAN.train_CTGAN import train_CTGAN
from models.GAN.CTGAN.sample_CTGAN import sample_CTGAN

from models.VAE.beta_VAE.train_beta_VAE_alone import train_beta_VAE_alone
from models.VAE.beta_VAE.sample_beta_VAE_alone import sample_beta_VAE_alone

from models.VAE.beta_VAE_embeded_data.train_beta_VAE_embedded_data import train_beta_VAE_from_embedded_data
from models.VAE.beta_VAE_embeded_data.sample_beta_VAE_embedded_data import sample_beta_VAE_from_embedded_data

from models.Bayesian_Network.Hill_Climbing.BN_Hill_climb import train_sample_BN_hill_climb

from models.Bayesian_Network.Tree.BN_tree import train_sample_BN_tree

from models.LCA.LCA import train_sample_LCA

from models.Monte_Carlo_Markov_Chain.Frequentist.MCMC_frequentist import MCMC_frequentist_learn_sample

from models.Monte_Carlo_Markov_Chain.Bayesian.MCMC_Bayesian import MCMC_Bayesian_learn_sample

from models.Direct_Inflating.Direct_Inflating import train_sample_Direct_Inflating

from models.Post_Processing.Iterative_Proportional_Fitting import IPF_refiting_on_generated_population

from utils.utils_dir import get_ckpt_dir, get_model_torch_path

def learn_transformer_vae_if_needed(config):
    term=config.term
    ckpt_dir = get_ckpt_dir(config)
    if (config.force_training_embedding) or (not os.path.isfile(os.path.join(ckpt_dir,f"train_z{term}.npy"))):
        learn_encoding_Transformer_VAE(config)


class Model_for_Population_Synthesis:
    def __init__(self):
        pass
    
    def train_if_needed(self, config):
        pass
    
    def sample(self, config):
        pass
            
    def get_hyperparameters(self):
        return None        
        

    def termination_saving(self):    
        pass

class Refitting_for_Population_Synthesis:
    def __init__(self):
        pass
    def train_if_needed(self, config):
        pass
    
    def sample(self, config):
        self.refitting(config)
            
    def get_hyperparameters(self):
        return None        

    def refitting(self, config):
        pass        

    def termination_saving(self):    
        pass

#####################################################
###                   Diffusion                   ###
#####################################################

class Diffusion_model(Model_for_Population_Synthesis):
    
    def __init__(self, projection_dim, term=""):
        self.dim = projection_dim
        self.term=term
        
    def train_if_needed(self, config):
        learn_transformer_vae_if_needed(config)
        
        model_path = get_model_torch_path(config, "model", self.termination_saving())
        
        if (config.force_training) or (not os.path.isfile(model_path)):
            train_Diffusion_from_embedded_data(config, self.termination_saving(),self.dim)
            
    def get_hyperparameters(self):
        return (self.dim,)        
    
    def sample(self, config):
        sample_Diffusion_from_embedded_data(config, self.termination_saving(), self.dim)
        
        decode_Transformer_VAE(config, self.termination_saving())

    def termination_saving(self):    
        return f"_diffusion_{self.dim}{self.term}"
    

#####################################################
###                     VAE                       ###
#####################################################


class beta_VAE_embedding(Model_for_Population_Synthesis):
    def __init__(self, beta, dim, term=""):
        self.beta = beta
        self.dim = dim
        self.term=term

    def train_if_needed(self, config):
        learn_transformer_vae_if_needed(config)
         
        model_path = get_model_torch_path(config, "model", self.termination_saving())
    
        if (config.force_training) or (not os.path.isfile(model_path)):
            train_beta_VAE_from_embedded_data(config, self.beta, self.termination_saving(), self.dim)
            
    def get_hyperparameters(self):
        return (self.dim,self.beta)        
        
    def sample(self, config):
        sample_beta_VAE_from_embedded_data(config, self.beta, self.termination_saving(), self.dim)
        
        decode_Transformer_VAE(config,self.termination_saving())

    def termination_saving(self):    
        beta_str = f"{self.beta}".replace(".","_")
        return f"_beta_VAE_(embedding)_beta_{beta_str}_{self.dim}{self.term}"
        
    
class beta_VAE(Model_for_Population_Synthesis):
    def __init__(self, beta, dim, term=""):
        self.beta = beta
        self.dim = dim
        self.term=term
    
    def train_if_needed(self, config):
         
        model_path = get_model_torch_path(config, "model", self.termination_saving())
    
        if (config.force_training) or (not os.path.isfile(model_path)):
            train_beta_VAE_alone(config, self.beta, self.termination_saving(),  self.dim)
            
    def get_hyperparameters(self):
        return (self.dim,self.beta)        
        
    def sample(self, config):
        sample_beta_VAE_alone(config, self.beta, self.termination_saving(), self.dim)
        
    def termination_saving(self):
        beta_str = f"{self.beta}".replace(".","_")
        return f"_beta_VAE_beta_{beta_str}_dim_{self.dim}{self.term}"

class TVAE(Model_for_Population_Synthesis):
    def __init__(self, beta, dim, term=""):
        self.beta = beta
        self.dim = dim
        self.term = term

    def train_if_needed(self, config):
         
        model_path = get_model_torch_path(config, "decoder", self.termination_saving())
    
        if (config.force_training) or (not os.path.isfile(model_path)):
            train_TVAE(config, self.beta, self.termination_saving(), self.dim)
            
    def get_hyperparameters(self):
        return (self.dim,self.beta)        
        
    def sample(self, config):
        sample_TVAE(config, self.beta, self.termination_saving(), self.dim)
    
    def termination_saving(self):
        beta_str = f"{self.beta}".replace(".","_")
        return f"_TVAE_beta_{beta_str}_{self.dim}{self.term}"

#####################################################
###                     GAN                       ###
#####################################################

class WGAN_embedding(Model_for_Population_Synthesis):
    def __init__(self, dim, term=""):
        self.dim = dim
        self.term=term
    
    def train_if_needed(self, config):
        learn_transformer_vae_if_needed(config)
         
        model_path = get_model_torch_path(config, "generator", self.termination_saving())
    
        if (config.force_training) or (not os.path.isfile(model_path)):
            train_WGAN_embedding_data(config, self.termination_saving(), self.dim)
            
    def get_hyperparameters(self):
        return (self.dim,)        
    
    def sample(self, config):
        sample_WGAN_embedding_data(config, self.termination_saving(), self.dim)
        decode_Transformer_VAE(config,self.termination_saving())
    
    def termination_saving(self):
        return f"_WGAN_(embedding)_{self.dim}{self.term}"

class WGAN_embedding_R_AD_R_BD(Model_for_Population_Synthesis):
    def __init__(self, dim, gamma_ad, gamma_bd, term=""):
        self.dim = dim
        self.gamma_ad = gamma_ad
        self.gamma_bd = gamma_bd
        self.term=term
        
    def train_if_needed(self, config):
        learn_transformer_vae_if_needed(config)

        model_path = get_model_torch_path(config, "generator", self.termination_saving())
    
        if (config.force_training) or (not os.path.isfile(model_path)):
            train_WGAN_embedding_data(config, self.termination_saving(), self.dim, self.gamma_ad, self.gamma_bd)
            
    def get_hyperparameters(self):
        return (self.dim,) 
    
    def sample(self, config):
        sample_WGAN_embedding_data(config, self.termination_saving(), self.dim)
        decode_Transformer_VAE(config, self.termination_saving())

    def termination_saving(self):
        gamma_ad_str = f"{self.gamma_ad}".replace(".","_")
        gamma_bd_str = f"{self.gamma_bd}".replace(".","_")
        return f"_WGAN_(embedding)_{self.dim}_gamma_ad_{gamma_ad_str}_gamma_bd_{gamma_bd_str}{self.term}"

class WGAN(Model_for_Population_Synthesis):
    def __init__(self, dim, term=""):
        self.dim = dim
        self.term=term
        
    def train_if_needed(self, config):
         
        model_path = get_model_torch_path(config, "generator", self.termination_saving())
    
        if (config.force_training) or (not os.path.isfile(model_path)):
            train_WGAN_alone(config, self.termination_saving(), self.dim)
            
    def get_hyperparameters(self):
        return (self.dim,)        
    
    def sample(self, config):
        sample_WGAN_alone(config, self.termination_saving(), self.dim)

    def termination_saving(self):
        return f"_WGAN_{self.dim}{self.term}"

class WGAN_R_AD_R_BD(Model_for_Population_Synthesis):
    def __init__(self, dim, gamma_ad, gamma_bd, term=""):
        self.dim = dim
        self.gamma_ad = gamma_ad
        self.gamma_bd = gamma_bd
        self.term=term
        
    def train_if_needed(self, config):
         
        model_path = get_model_torch_path(config, "generator", self.termination_saving())
    
        if (config.force_training) or (not os.path.isfile(model_path)):
            train_WGAN_alone(config, self.termination_saving(), self.dim, self.gamma_ad, self.gamma_bd)
            
    def get_hyperparameters(self):
        return (self.dim,)        
    
    def sample(self, config):
        sample_WGAN_alone(config, self.termination_saving(), self.dim)

    def termination_saving(self):
        gamma_ad_str = f"{self.gamma_ad}".replace(".","_")
        gamma_bd_str = f"{self.gamma_bd}".replace(".","_")
        return f"_WGAN_{self.dim}_gamma_ad_{gamma_ad_str}_gamma_bd_{gamma_bd_str}{self.term}"

class CTGAN(Model_for_Population_Synthesis):
    def __init__(self, dim, term=""):
        self.dim = dim
        self.term=term

    def train_if_needed(self, config):

        model_path = get_model_torch_path(config, "generator", self.termination_saving())

        if (config.force_training) or (not os.path.isfile(model_path)):
            train_CTGAN(config, self.termination_saving(), self.dim)

    def get_hyperparameters(self):
        return (self.dim,)

    def sample(self, config):
        sample_CTGAN(config, self.termination_saving(), self.dim)

    def termination_saving(self):
        return f"_CTGAN_{self.dim}{self.term}"

#####################################################
###                    MCMC                       ###
#####################################################

class MCMC_frequentist(Model_for_Population_Synthesis):
    def __init__(self, term=""):
        self.term = term
    def sample(self, config):
        MCMC_frequentist_learn_sample(config, self.termination_saving())
    def termination_saving(self):
        return f"_MCMC{self.term}"


class MCMC_Bayesian(Model_for_Population_Synthesis):
    def __init__(self, alpha, term=""):
        self.alpha = alpha
        self.term = term
            
    def get_hyperparameters(self):
        return (self.alpha,)       
     
    def sample(self, config):
        MCMC_Bayesian_learn_sample(config, self.alpha, self.termination_saving())
        
    def termination_saving(self):
        alpha_str = f"{self.alpha}".replace(".","_")
        return f"_MCMC_Bayesian_{alpha_str}{self.term}"

#####################################################
###              LCA                 ###
#####################################################

class LCA(Model_for_Population_Synthesis):
    def __init__(self, term=""):
        self.term = term
        
    def sample(self, config):
        train_sample_LCA(config, self.termination_saving())
        
    def termination_saving(self):
        return f"_LCA{self.term}"

#####################################################
###              Bayesian Network                 ###
#####################################################

class Bayesian_Network_hill(Model_for_Population_Synthesis):
    def __init__(self, term=""):
        self.term = term
        
    def sample(self, config):
        train_sample_BN_hill_climb(config, self.termination_saving())
        
    def termination_saving(self):
        return f"_Bayesian_Network_Hill_Climb{self.term}"


class Bayesian_Network_tree(Model_for_Population_Synthesis):
    def __init__(self, term=""):
        self.term = term
        
    def sample(self, config):
        train_sample_BN_tree(config, self.termination_saving())
    
    def termination_saving(self):
        return f"_Bayesian_Network_Tree{self.term}"
    
    
#####################################################
###              Direct Inflating                 ###
#####################################################

class Direct_Inflating(Model_for_Population_Synthesis):
    def __init__(self, term=""):
        self.term = term
        
    def sample(self, config):
        train_sample_Direct_Inflating(config, self.termination_saving())
        
    def termination_saving(self):
        return f"_Direct_Inflating{self.term}"
    
    
    
    
#####################################################
###            IPF Post-Processing                ###
#####################################################

class IPF_Refitting(Refitting_for_Population_Synthesis):
    def __init__(self, initial_model: Model_for_Population_Synthesis):
        self.first_model = initial_model
        
    def refitting(self, config):
        IPF_refiting_on_generated_population(config, self.first_model.termination_saving(), self.termination_saving())
        
    def termination_saving(self):
        return f"{self.first_model.termination_saving()}_IPF_Post"
    