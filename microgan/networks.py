import torch
import torch.nn as nn
import torch.nn.functional as F
import pickle
import os


def _log2_exact(x):
    """n if x == 2**n for a whole number n >= 1, otherwise None."""
    if x < 2 or x != int(x) or int(x) & (int(x) - 1):
        return None
    return int(x).bit_length() - 1


def layer_settings(img_size, lz, nz, nc):
    """
    Layer lists: generator lz^3 noise -> exactly img_size^3; critic img_size^3 -> one score.

    Generator: kernel 4, stride 2, padding 2 (3 on the last layer), so every output voxel
    gets the same number of contributions and a bigger noise grid gives a seamless bigger
    volume. Output for a z^3 grid: 2^n * (z - 2). Critic: {4,2,1} down to 4^3, then {4,1,0}.

    :param lz: noise grid size in training (at least 3)
    :param nz: noise channels
    :param nc: phases
    :return: dk, ds, df, dp, gk, gs, gf, gp
    """
    n = _log2_exact(img_size / (lz - 2)) if lz >= 3 else None
    d = _log2_exact(img_size / 4)
    if n is None or d is None or n < 2:
        raise ValueError(f'img_size {img_size} with lz {lz}: img_size must be 4 x a power of 2 '
                         f'and img_size / (lz - 2) a power of 2 (at least 4). '
                         f'With lz = 4 that means 8, 16, 32, 64, 128, ...')
    gk, gs, gp = [4] * n, [2] * n, [2] * (n - 1) + [3]
    gf = [nz] + [64 * 2 ** (n - 2 - i) for i in range(n - 1)] + [nc]
    dk, ds, dp = [4] * (d + 1), [2] * d + [1], [1] * d + [0]
    df = [nc] + [64 * 2 ** i for i in range(d)] + [1]
    return dk, ds, df, dp, gk, gs, gf, gp


def generator_output_size(gk, gs, gp, z_size):
    """Generator output size per side for a z_size^3 noise grid (arithmetic only)."""
    size = z_size
    for k, s, p in zip(gk, gs, gp):
        size = (size - 1) * s - 2 * p + k
    return size

def build_networks(checkpoints_dir, training, dk,ds,df,dp,gk,gs,gf,gp):
    """
    Build the 3D generator and critic classes.
    :param training: save the layer lists to params.data; otherwise load them from it,
        so older runs keep their own architecture
    """
    params = [dk, ds, df, dp, gk, gs, gf, gp]
    params_file = os.path.join(checkpoints_dir, 'params.data')
    if training:
        with open(params_file, 'wb') as filehandle:
            pickle.dump(params, filehandle)
    else:
        with open(params_file, 'rb') as filehandle:
            dk, ds, df, dp, gk, gs, gf, gp  = pickle.load(filehandle)


    class Generator(nn.Module):
        def __init__(self):
            super(Generator, self).__init__()
            self.convs = nn.ModuleList()
            self.bns = nn.ModuleList()

            for lay, (k, s, p) in enumerate(zip(gk, gs, gp)):
                self.convs.append(nn.ConvTranspose3d(gf[lay], gf[lay+1], k, s, p, bias=False))
                if lay < len(gk) - 1:
                    self.bns.append(nn.BatchNorm3d(gf[lay+1]))

        def forward(self, x):
            for conv, bn in zip(self.convs[:-1], self.bns):
                x = F.relu_(bn(conv(x)))
            x = self.convs[-1](x)
            out = torch.softmax(x, dim=1)
            return out

    class Discriminator(nn.Module):
        # No normalisation: the gradient penalty needs per-sample scores
        def __init__(self):
            super(Discriminator, self).__init__()
            self.convs = nn.ModuleList()

            for lay, (k, s, p) in enumerate(zip(dk, ds, dp)):
                self.convs.append(nn.Conv3d(df[lay], df[lay+1], k, s, p, bias=False))

        def forward(self, x):
            for conv in self.convs[:-1]:
                x = F.leaky_relu_(conv(x))
            x = self.convs[-1](x)
            return x

    return Discriminator, Generator
    