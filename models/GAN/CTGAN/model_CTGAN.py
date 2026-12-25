"""CTGAN (Xu et al., 2019, "Modeling Tabular data using Conditional GAN").

Conditional WGAN-GP working on data encoded by utils.utils_CTGAN.data_transformer.DataTransformer:
- numerical attributes: mode-specific normalization (scalar in [-1, 1] + one-hot of the mode),
- categorical attributes: one-hot encoding.
The generator is conditioned on one modality of one categorical attribute (conditional vector),
and real rows are drawn with the same condition (training-by-sampling).
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import autograd


def get_CTGAN_dims(k):
    """Latent dimension k//2 and hidden layers (k, k), for the generator and the discriminator.
    k = 256 gives the default CTGAN architecture (embedding 128, layers (256, 256))."""
    k = max(int(k), 8)
    return k // 2, (k, k)


def is_discrete_column(column_info):
    return len(column_info) == 1 and column_info[0].activation_fn == 'softmax'


#####################################################
###            Conditional data sampler           ###
#####################################################

class DataSampler:
    """Conditional vectors and training-by-sampling over the categorical attributes."""

    def __init__(self, data, output_info, log_frequency=True):
        self._data_length = len(data)
        discrete_dims = [column_info[0].dim for column_info in output_info if is_discrete_column(column_info)]
        self._n_discrete_columns = len(discrete_dims)
        self._n_categories = int(np.sum(discrete_dims)) if discrete_dims else 0
        max_category = max(discrete_dims, default=0)

        self._rid_by_cat_cols = []  # rows of every modality of every categorical attribute
        self._discrete_column_cond_st = np.zeros(self._n_discrete_columns, dtype='int32')
        self._discrete_column_n_category = np.zeros(self._n_discrete_columns, dtype='int32')
        # Probabilities used during training (log-frequency) and for sampling (true frequency)
        self._discrete_column_category_prob = np.zeros((self._n_discrete_columns, max_category))
        self._discrete_column_category_prob_original = np.zeros((self._n_discrete_columns, max_category))

        st = 0
        current_id = 0
        current_cond_st = 0
        for column_info in output_info:
            if is_discrete_column(column_info):
                span_info = column_info[0]
                ed = st + span_info.dim
                self._rid_by_cat_cols.append([np.nonzero(data[:, st + j])[0] for j in range(span_info.dim)])

                category_freq = np.sum(data[:, st:ed], axis=0)
                self._discrete_column_category_prob_original[current_id, :span_info.dim] = category_freq / np.sum(category_freq)
                if log_frequency:
                    category_freq = np.log(category_freq + 1)
                self._discrete_column_category_prob[current_id, :span_info.dim] = category_freq / np.sum(category_freq)

                self._discrete_column_cond_st[current_id] = current_cond_st
                self._discrete_column_n_category[current_id] = span_info.dim
                current_cond_st += span_info.dim
                current_id += 1
                st = ed
            else:
                st += sum(span_info.dim for span_info in column_info)

    def dim_cond_vec(self):
        return self._n_categories

    def for_generation(self):
        """Copy without the row indices (only the frequencies are needed to generate)."""
        light = copy.copy(self)
        light._rid_by_cat_cols = None
        return light

    @staticmethod
    def _random_choice_prob_index(probs):
        r = np.expand_dims(np.random.rand(probs.shape[0]), axis=1)
        return (probs.cumsum(axis=1) > r).argmax(axis=1)

    def _condvec(self, batch, probs):
        discrete_column_id = np.random.choice(np.arange(self._n_discrete_columns), batch)
        category_id_in_col = self._random_choice_prob_index(probs[discrete_column_id])
        category_id = self._discrete_column_cond_st[discrete_column_id] + category_id_in_col

        cond = np.zeros((batch, self._n_categories), dtype='float32')
        cond[np.arange(batch), category_id] = 1
        mask = np.zeros((batch, self._n_discrete_columns), dtype='float32')
        mask[np.arange(batch), discrete_column_id] = 1
        return cond, mask, discrete_column_id, category_id_in_col

    def sample_condvec(self, batch):
        """Conditional vectors for training: attribute chosen uniformly, modality by log-frequency."""
        if self._n_discrete_columns == 0:
            return None
        return self._condvec(batch, self._discrete_column_category_prob)

    def sample_original_condvec(self, batch):
        """Conditional vectors for generation: modality drawn with its frequency in the training data."""
        if self._n_discrete_columns == 0:
            return None
        return self._condvec(batch, self._discrete_column_category_prob_original)[0]

    def sample_data(self, data, n, col, opt):
        """Real rows; with a condition, row i has modality opt[i] for attribute col[i]."""
        if col is None:
            return data[np.random.randint(len(data), size=n)]
        idx = [np.random.choice(self._rid_by_cat_cols[c][o]) for c, o in zip(col, opt)]
        return data[idx]


#####################################################
###                   Networks                    ###
#####################################################

class Residual(nn.Module):
    """Linear + BatchNorm + ReLU, concatenated with its input."""

    def __init__(self, i, o):
        super(Residual, self).__init__()
        self.fc = nn.Linear(i, o)
        self.bn = nn.BatchNorm1d(o)
        self.relu = nn.ReLU()

    def forward(self, input_):
        out = self.relu(self.bn(self.fc(input_)))
        return torch.cat([out, input_], dim=1)


class Generator_CTGAN(nn.Module):
    def __init__(self, data_dim, cond_dim, k=256):
        super(Generator_CTGAN, self).__init__()
        self.embedding_dim, generator_dims = get_CTGAN_dims(k)
        self.cond_dim = cond_dim
        dim = self.embedding_dim + cond_dim
        seq = []
        for item in generator_dims:
            seq += [Residual(dim, item)]
            dim += item
        seq.append(nn.Linear(dim, data_dim))
        self.seq = nn.Sequential(*seq)

    def forward(self, input_):
        return self.seq(input_)

    def sample_latent(self, num_samples, device):
        return torch.randn((num_samples, self.embedding_dim), device=device)


class Discriminator_CTGAN(nn.Module):
    """Critic of the WGAN-GP; `pac` rows are evaluated together (PacGAN) against mode collapse."""

    def __init__(self, input_dim, k=256, pac=10):
        super(Discriminator_CTGAN, self).__init__()
        _, discriminator_dims = get_CTGAN_dims(k)
        self.pac = pac
        self.pacdim = input_dim * pac
        dim = self.pacdim
        seq = []
        for item in discriminator_dims:
            seq += [nn.Linear(dim, item), nn.LeakyReLU(0.2), nn.Dropout(0.5)]
            dim = item
        seq += [nn.Linear(dim, 1)]
        self.seq = nn.Sequential(*seq)

    def forward(self, input_):
        assert input_.size()[0] % self.pac == 0
        return self.seq(input_.view(-1, self.pacdim))


def calc_gradient_penalty(netD, real_data, fake_data, device, pac=10, lambda_=10):
    alpha = torch.rand(real_data.size(0) // pac, 1, 1, device=device)
    alpha = alpha.repeat(1, pac, real_data.size(1)).view(-1, real_data.size(1))
    interpolates = alpha * real_data + ((1 - alpha) * fake_data)
    interpolates.requires_grad_(True)

    disc_interpolates = netD(interpolates)
    gradients = autograd.grad(outputs=disc_interpolates, inputs=interpolates,
                              grad_outputs=torch.ones(disc_interpolates.size(), device=device),
                              create_graph=True, retain_graph=True, only_inputs=True)[0]
    gradients_view = gradients.view(-1, pac * real_data.size(1)).norm(2, dim=1) - 1
    return (gradients_view ** 2).mean() * lambda_


#####################################################
###              Output activations               ###
#####################################################

def apply_activate(data, output_info, tau=0.2):
    """tanh for the normalized numerical values, Gumbel-softmax for the one-hot spans."""
    data_t = []
    st = 0
    for column_info in output_info:
        for span_info in column_info:
            ed = st + span_info.dim
            if span_info.activation_fn == 'tanh':
                data_t.append(torch.tanh(data[:, st:ed]))
            elif span_info.activation_fn == 'softmax':
                data_t.append(F.gumbel_softmax(data[:, st:ed], tau=tau))
            else:
                raise ValueError(f'Unexpected activation function {span_info.activation_fn}.')
            st = ed
    return torch.cat(data_t, dim=1)


def cond_loss(data, c, m, output_info):
    """Cross-entropy between the generated modality and the conditional vector, on the conditioned attribute."""
    loss = []
    st = 0
    st_c = 0
    for column_info in output_info:
        for span_info in column_info:
            if not is_discrete_column(column_info):
                st += span_info.dim
            else:
                ed = st + span_info.dim
                ed_c = st_c + span_info.dim
                loss.append(F.cross_entropy(data[:, st:ed], torch.argmax(c[:, st_c:ed_c], dim=1), reduction='none'))
                st = ed
                st_c = ed_c
    loss = torch.stack(loss, dim=1)
    return (loss * m).sum() / data.size()[0]
