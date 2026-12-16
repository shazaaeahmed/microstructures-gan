'''
Check: util.calc_gradient_penalty gives the exact answer on a linear critic.

    python tests/check_gradient_penalty.py [--keep]

A linear critic f(x) = sum(w * x) has gradient w everywhere, so the exact penalty is
lambda * (|w| - 1)^2:
  a. |w| = 1: penalty 0
  b. |w| = 3, lambda 10: penalty 40, returned mean norm 3
  c. |w| = 0.5, lambda 1 and 20: penalty 0.25 and 5
  d. same w, other real/fake patches and other alpha: same penalty
  e. batch sizes 1, 3 and 8: same penalty
  f. d(penalty)/dw from backward() equals 2 * lambda * (|w| - 1) * w / |w|
~2 s on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Gradient penalty on a linear critic', device='cpu', keep=args.keep) as c:
    import torch
    import torch.nn as nn
    import run_gan
    from microgan import util

    size, nc = run_gan.img_size, run_gan.img_channels
    device = torch.device('cpu')
    RTOL = 1e-5

    def linear_critic(norm, seed=0):
        """Conv3d covering the whole patch, weights scaled so that |w| = norm."""
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(1, nc, size, size, size, generator=g)
        critic = nn.Conv3d(nc, 1, size, bias=False)
        with torch.no_grad():
            critic.weight.copy_(w / w.norm() * norm)
        return critic

    def patches(batch, seed):
        """Random one-hot 'real' patches and random softmax 'fake' patches."""
        g = torch.Generator().manual_seed(seed)
        labels = torch.randint(nc, (batch, size, size, size), generator=g)
        real = nn.functional.one_hot(labels, nc).permute(0, 4, 1, 2, 3).float()
        fake = torch.softmax(torch.randn(batch, nc, size, size, size, generator=g), dim=1)
        return real, fake

    def penalty(critic, lam, batch=8, seed=1):
        real, fake = patches(batch, seed)
        torch.manual_seed(seed)  # alpha comes from torch's global random numbers
        return util.calc_gradient_penalty(critic, real, fake, device, lam)

    def close(got, want, atol=0.0):
        return abs(got - want) <= atol + RTOL * abs(want)

    # a
    gp, norm = penalty(linear_critic(1.0), 10)
    c.result('a. |w| = 1 gives penalty 0', close(gp.item(), 0.0, atol=1e-8) and close(norm.item(), 1.0),
             f'penalty {gp.item():.2e}, mean norm {norm.item():.7f}')

    # b
    gp, norm = penalty(linear_critic(3.0), 10)
    c.result('b. |w| = 3, lambda 10 gives 40 and mean norm 3',
             close(gp.item(), 40.0) and close(norm.item(), 3.0),
             f'penalty {gp.item():.6f}, mean norm {norm.item():.6f}')

    # c
    for lam, want in ((1, 0.25), (20, 5.0)):
        gp, _ = penalty(linear_critic(0.5), lam)
        c.result(f'c. |w| = 0.5, lambda {lam} gives {want}', close(gp.item(), want), f'penalty {gp.item():.6f}')

    # d
    critic = linear_critic(3.0)
    values = [penalty(critic, 10, seed=s)[0].item() for s in (1, 2, 3)]
    c.result('d. other patches and alpha give the same penalty', all(close(v, 40.0) for v in values),
             ', '.join(f'{v:.6f}' for v in values))

    # e
    values = {b: penalty(critic, 10, batch=b)[0].item() for b in (1, 3, 8)}
    c.result('e. batch sizes 1, 3, 8 give the same penalty', all(close(v, 40.0) for v in values.values()),
             ', '.join(f'batch {b}: {v:.6f}' for b, v in values.items()))

    # f
    norm_w, lam = 3.0, 10
    critic = linear_critic(norm_w)
    gp, _ = penalty(critic, lam)
    gp.backward()
    w = critic.weight.detach()
    want = 2 * lam * (norm_w - 1) * w / w.norm()
    got = critic.weight.grad
    err = ((got - want).norm() / want.norm()).item()
    c.result('f. d(penalty)/dw equals the exact 2*lambda*(|w|-1)*w/|w|', got is not None and err <= RTOL,
             f'relative difference {err:.1e}')
