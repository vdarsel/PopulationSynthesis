"""TVAE (Xu et al., 2019, "Modeling Tabular data using Conditional GAN").

Tabular VAE working on data encoded by utils.utils_CTGAN.data_transformer.DataTransformer:
- numerical attributes: mode-specific normalization (scalar in [-1, 1] + one-hot of the mode),
- categorical attributes: one-hot encoding.
"""

import torch
from torch.nn import Linear, Module, Parameter, ReLU, Sequential
from torch.nn.functional import cross_entropy, one_hot


def get_TVAE_dims(ref_dim):
    """Hidden layers (ref_dim, ref_dim//2, ref_dim//4) and latent dimension ref_dim//8."""
    ref_dim = max(int(ref_dim), 8)
    hidden_dims = [ref_dim // pow(2, i) for i in range(3)]
    embedding_dim = ref_dim // 8
    return hidden_dims, embedding_dim


class Encoder_TVAE(Module):
    """Encoder of the TVAE.

    Args:
        data_dim (int): dimension of the transformed input data.
        ref_dim (int): size of the first hidden layer. Hidden layers are
            (ref_dim, ref_dim//2, ref_dim//4) and the latent space has ref_dim//8 dimensions.
    """

    def __init__(self, data_dim, ref_dim):
        super(Encoder_TVAE, self).__init__()
        hidden_dims, self.embedding_dim = get_TVAE_dims(ref_dim)
        dim = data_dim
        seq = []
        for target_dim in hidden_dims:
            seq += [Linear(dim, target_dim), ReLU()]
            dim = target_dim

        self.seq = Sequential(*seq)
        self.fc1 = Linear(dim, self.embedding_dim)
        self.fc2 = Linear(dim, self.embedding_dim)

    def forward(self, input_):
        """Encode the passed `input_`."""
        feature = self.seq(input_)
        mu = self.fc1(feature)
        logvar = self.fc2(feature)
        std = torch.exp(0.5 * logvar)
        return mu, std, logvar


class Decoder_TVAE(Module):
    """Decoder of the TVAE (mirror of the encoder).

    Args:
        ref_dim (int): same value as for the encoder.
        data_dim (int): dimension of the transformed data.
    """

    def __init__(self, ref_dim, data_dim):
        super(Decoder_TVAE, self).__init__()
        hidden_dims, self.embedding_dim = get_TVAE_dims(ref_dim)
        dim = self.embedding_dim
        seq = []
        for target_dim in hidden_dims[::-1]:
            seq += [Linear(dim, target_dim), ReLU()]
            dim = target_dim

        seq.append(Linear(dim, data_dim))
        self.seq = Sequential(*seq)
        self.sigma = Parameter(torch.ones(data_dim) * 0.1)

    def forward(self, input_):
        """Decode the passed `input_`."""
        return self.seq(input_), self.sigma

    def sample(self, n, device, output_info):
        """Generate `n` rows in the transformed space.

        Numerical scalars are passed through tanh. For every one-hot span (categorical attribute
        or mode of a numerical attribute), the modality is drawn from the softmax of the logits
        (instead of the argmax of the original TVAE) and returned as a one-hot vector.
        """
        noise = torch.randn((n, self.embedding_dim), device=device)
        fake, sigmas = self.forward(noise)
        return sample_activate(fake, output_info), sigmas


def sample_activate(fake, output_info):
    """tanh on the numerical scalars, one-hot of a modality drawn from softmax(logits) on the one-hot spans."""
    out = []
    st = 0
    for column_info in output_info:
        for span_info in column_info:
            ed = st + span_info.dim
            if span_info.activation_fn == 'softmax':
                probs = torch.softmax(fake[:, st:ed], dim=1)
                drawn = torch.multinomial(probs, 1).squeeze(1)
                out.append(one_hot(drawn, num_classes=span_info.dim).to(fake.dtype))
            else:
                out.append(torch.tanh(fake[:, st:ed]))
            st = ed
    assert st == fake.size()[1]
    return torch.cat(out, dim=1)


def reparametrize(mu, std):
    eps = torch.randn_like(std)
    return eps * std + mu


def loss_function_TVAE(recon_x, x, sigmas, mu, logvar, output_info):
    """
    Reconstruction loss (Gaussian likelihood for the normalized numerical values, cross-entropy
    for the one-hot spans) and KL divergence, both averaged over the batch.
    """
    st = 0
    loss = []
    for column_info in output_info:
        for span_info in column_info:
            ed = st + span_info.dim
            if span_info.activation_fn != 'softmax':
                std = sigmas[st]
                eq = x[:, st] - torch.tanh(recon_x[:, st])
                loss.append((eq**2 / 2 / (std**2)).sum())
                loss.append(torch.log(std) * x.size()[0])
            else:
                loss.append(
                    cross_entropy(recon_x[:, st:ed], torch.argmax(x[:, st:ed], dim=-1), reduction='sum')
                )
            st = ed

    assert st == recon_x.size()[1]
    KLD = -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp())
    return sum(loss) / x.size()[0], KLD / x.size()[0]
