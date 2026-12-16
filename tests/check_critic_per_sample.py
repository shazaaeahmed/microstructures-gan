'''
Check: one sample's critic score doesn't depend on the other samples in its batch.

    python tests/check_critic_per_sample.py [--keep]

WGAN-GP's penalty is per sample, so batch-dependent layers (e.g. batch norm) break it.
Critic built as in model.py from the current run_gan.py settings, in train mode:
  a. sample 0's score is the same when the other samples in the batch are replaced
  b. sample 0's score is the same alone (batch of 1) as in the batch
  c. the gradient of sample 0's score with respect to the other samples is exactly 0
Two controls:
  d. the same critic with BatchNorm3d added: a-c must FIND the dependence
  e. the same critic in eval mode: a-c must pass
~3 s on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Critic score per sample (independent of the batch)', device='cpu', keep=args.keep) as c:
    import copy
    import os
    import torch
    import torch.nn as nn
    import run_gan
    from microgan import networks, util

    size, nc, batch = run_gan.img_size, run_gan.img_channels, run_gan.batch_size
    RTOL = 1e-5

    torch.manual_seed(0)
    lists = networks.layer_settings(size, run_gan.lz, run_gan.z_channels, nc)
    Disc, _ = networks.build_networks(c.scratch, 1, *lists)
    critic = Disc()
    critic.apply(util.weights_init)  # as in model.train()
    critic.train()                   # as in training

    def one_hot(n, seed):
        g = torch.Generator().manual_seed(seed)
        labels = torch.randint(nc, (n, size, size, size), generator=g)
        return nn.functional.one_hot(labels, nc).permute(0, 4, 1, 2, 3).float()

    x = one_hot(batch, seed=1)  # batch [x0, x1, ...]
    y = one_hot(batch, seed=2)
    y[0] = x[0]                 # batch [x0, y1, ...]: same sample 0, other samples replaced

    n_bn = sum(isinstance(m, nn.BatchNorm3d) for m in critic.modules())
    print(f'Critic: {len(lists[0])} conv layers, {n_bn} BatchNorm3d, patch {size}^3, {nc} phases, batch {batch}')

    def score0(net, data):
        with torch.no_grad():
            return net(data).view(-1)[0].item()

    def same(s1, s2):
        return abs(s1 - s2) <= RTOL * max(abs(s1), abs(s2), 1e-3)

    def run(net, label, expect_dependence=False):
        # With expect_dependence, each line passes only if the dependence is found
        def report(name, independent, detail):
            if expect_dependence:
                name = name.replace('the same', 'differently').replace('alone as in', 'alone than in').replace('is 0', 'is not 0')
            c.result(f'{label}: {name}', independent != expect_dependence, detail)
        # a
        s_x, s_y = score0(net, x), score0(net, y)
        report('a. sample 0 scores the same with other samples beside it', same(s_x, s_y),
               f'{s_x:.6g} vs {s_y:.6g}, difference {abs(s_x - s_y):.2e}')
        # b
        s_alone = score0(net, x[:1])
        report('b. sample 0 scores the same alone as in the batch', same(s_x, s_alone),
               f'{s_alone:.6g} alone vs {s_x:.6g}, difference {abs(s_x - s_alone):.2e}')
        # c
        inp = x.clone().requires_grad_(True)
        grad = torch.autograd.grad(net(inp).view(-1)[0], inp)[0]
        own = grad[0].norm().item()
        others = grad[1:].norm().item()
        report('c. gradient of sample 0\'s score on the other samples is 0', others == 0.0,
               f'norm on the others {others:.2e}, on sample 0 itself {own:.2e}')

    # The real critic
    run(critic, 'critic (train mode)')

    # d. control: batch norm put back, so the check must find the dependence
    class WithBatchNorm(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.convs = copy.deepcopy(net.convs)
            self.bns = nn.ModuleList(nn.BatchNorm3d(conv.out_channels) for conv in self.convs[:-1])

        def forward(self, data):
            for conv, bn in zip(self.convs[:-1], self.bns):
                data = nn.functional.leaky_relu(bn(conv(data)))
            return self.convs[-1](data)

    run(WithBatchNorm(critic).train(), 'control, batch norm added', expect_dependence=True)

    # e. control: eval mode
    eval_critic = copy.deepcopy(critic).eval()
    run(eval_critic, 'control, eval mode')
