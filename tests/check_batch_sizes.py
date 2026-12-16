'''
Check: a patch count that isn't a multiple of batch_size is handled.

    python tests/check_batch_sizes.py [--keep]

  1. one epoch on the first 43 NMC patches (batch_size 8, baseline settings): training
     runs, and drop_last skips the partial last batch, so there are 43 // 8 = 5 steps
  2. the gradient penalty on a batch of 6 real and 6 fake patches (smaller than
     batch_size) gives one finite number, so its sizes come from the batch itself
~15 s on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Batch sizes', device='cpu', keep=args.keep) as c:
    import csv
    import math
    import os
    import torch
    from microgan import networks, util

    check = harness.load_reference()['training_check']
    settings = check['architectures']['baseline']['settings']
    n_patches = 43
    harness.use_first_patches(n_patches)

    try:
        _, records, _ = harness.train(settings, check['seed'], 1, 'batch_sizes')
        with open(os.path.join(records, 'log.csv')) as f:
            rows = list(csv.DictReader(f))
        expected = n_patches // settings['batch_size']
        c.result(f'{n_patches} patches, batch_size {settings["batch_size"]}: training runs, '
                 'partial last batch skipped', len(rows) == expected,
                 f'{len(rows)} critic steps, expected {expected}')
    except Exception as e:
        c.result(f'{n_patches} patches, batch_size {settings["batch_size"]}: training runs', False,
                 f'{type(e).__name__}: {str(e)[:150]}')

    # Gradient penalty directly, on a batch smaller than batch_size
    s = settings
    netD_class, _ = networks.build_networks(c.scratch, 1, s['dk'], s['ds'], s['df'], s['dp'],
                                       s['gk'], s['gs'], s['gf'], s['gp'])
    netD = netD_class()
    n, l = s['img_channels'], s['img_size']
    real = torch.nn.functional.one_hot(torch.randint(n, (6, l, l, l)), n).permute(0, 4, 1, 2, 3).float().contiguous()
    fake = torch.softmax(torch.randn(6, n, l, l, l), dim=1)
    try:
        gp, _ = util.calc_gradient_penalty(netD, real, fake, torch.device('cpu'), s['Lambda'])
        c.result('gradient penalty on a batch of 6', gp.dim() == 0 and math.isfinite(gp.item()),
                 f'{gp.item():.4g}')
    except Exception as e:
        c.result('gradient penalty on a batch of 6', False, f'{type(e).__name__}: {str(e)[:150]}')
