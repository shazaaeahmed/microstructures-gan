'''
Check: the generator step runs every critic_iters critic steps over the whole run.

    python tests/check_generator_schedule.py [--keep]

Records every optimiser step ('G' or 'D') by wrapping torch.optim.Adam. First 40 NMC
patches (5 batches per epoch), baseline settings:
  1. critic_iters 3, 2 epochs (10 critic steps): generator after [3, 6, 9]
  2. critic_iters 7, 3 epochs (15 critic steps): generator after [7, 14]
  3. in both, log.csv's gen_loss is filled in exactly the rows of those iterations
~1 min on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Generator step schedule', device='cpu', keep=args.keep) as c:
    import csv
    import os
    import torch

    check = harness.load_reference()['training_check']
    baseline = check['architectures']['baseline']['settings']
    n_patches = 40
    harness.use_first_patches(n_patches)
    batches_per_epoch = n_patches // baseline['batch_size']  # drop_last: whole batches only

    # Generator's first layer: ConvTranspose3d(gf[0], gf[1], gk[0]), weight (in, out, k, k, k)
    k = baseline['gk'][0]
    gen_first_shape = (baseline['gf'][0], baseline['gf'][1], k, k, k)

    steps = []       # 'G' or 'D', in the order the optimisers stepped
    optimisers = []  # 'G' or 'D', one per optimiser made
    real_adam = torch.optim.Adam

    class RecordingAdam(real_adam):
        def __init__(self, params, *a, **kw):
            super().__init__(params, *a, **kw)
            first = self.param_groups[0]['params'][0]
            self.tag = 'G' if tuple(first.shape) == gen_first_shape else 'D'
            optimisers.append(self.tag)

        def step(self, *a, **kw):
            steps.append(self.tag)
            return super().step(*a, **kw)

    torch.optim.Adam = RecordingAdam  # model.py looks up optim.Adam when train() runs
    try:
        for critic_iters, epochs in ((3, 2), (7, 3)):
            steps.clear()
            optimisers.clear()
            label = f'critic_iters {critic_iters}, {epochs} epochs of {batches_per_epoch} batches'
            settings = {**baseline, 'critic_iters': critic_iters}
            _, records, _ = harness.train(settings, check['seed'], epochs, f'schedule_{critic_iters}')

            c.result(f'{label}: one generator and one critic optimiser', sorted(optimisers) == ['D', 'G'],
                     f'made {optimisers}')
            total = epochs * batches_per_epoch
            critic_steps = steps.count('D')
            c.result(f'{label}: {total} critic steps', critic_steps == total, f'{critic_steps}')
            # Iterations (critic steps so far) after which the generator stepped
            after, done = [], 0
            for tag in steps:
                if tag == 'D':
                    done += 1
                else:
                    after.append(done)
            expected = list(range(critic_iters, total + 1, critic_iters))
            c.result(f'{label}: generator steps after critic steps {expected}', after == expected,
                     f'got {after}')
            with open(os.path.join(records, 'log.csv')) as f:
                filled = [int(r['iteration']) for r in csv.DictReader(f) if r.get('gen_loss', '') != '']
            c.result(f'{label}: log.csv gen_loss filled in the rows of the generator steps',
                     filled == after, f'filled in {filled}, generator after {after}')
    finally:
        torch.optim.Adam = real_adam
