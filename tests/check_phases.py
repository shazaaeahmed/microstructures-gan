'''
Check: phase count and phase order agree from the data to the one-hot patches to generated volumes.

    python tests/check_phases.py [--keep]

For each dataset in run_gan.Datasets:
  1. the number of grey values in the TIFF (np.unique) equals img_channels in the table
  2. encoding, with the real code: the patch cache (load_or_build_patches) records the
     data's phase values in order, and for patches spread over the file, read through
     PatchDataset (what the DataLoader gets), every voxel's channels sum to 1 and
     channel k is exactly the voxels with grey value phase_values[k]
  3. decoding, with the real code: a stub generator that outputs the one-hot of a known
     TIFF block, passed through util.generate_volume, gives back exactly that block
  4. the check can catch a swap: with phase_values reversed, the decoded block differs
  5. preview (util.decode_phases): same rank order as the data
  6. current run_gan.py settings: gf[-1], df[0], img_channels and the data's phase count agree
~40 s on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Phase count and order', device='cpu', keep=args.keep) as c:
    import json
    import os
    import numpy as np
    import tifffile
    import torch
    import run_gan
    from microgan import model, preprocessing, runs, util

    root = os.environ['MICROGAN_RUNS_DIR']
    l, sf = run_gan.img_size, run_gan.patch_stride

    class StubGenerator(torch.nn.Module):
        """Outputs a fixed tensor (a plain attribute, so the state_dict is empty)."""
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, noise):
            return self.out.to(noise.device)

    def decode(name, label, onehot, phase_values):
        """Run util.generate_volume on a stub generator; return the volume it writes."""
        records = os.path.join(root, 'records', f'{name}_{label}')
        checkpoints = os.path.join(root, 'checkpoints', f'{name}_{label}')
        os.makedirs(records)
        os.makedirs(checkpoints)
        with open(os.path.join(records, 'config.json'), 'w') as f:
            json.dump({'data': {'phase_values': phase_values}}, f)
        stub = StubGenerator(onehot)
        torch.save(stub.state_dict(), os.path.join(checkpoints, 'Gen.pt'))
        tif, _, _ = util.generate_volume(checkpoints, records, run_gan.image_type, stub, nz=4, lf=1,
                                  periodic=False, seed=0)
        gen_dir = os.path.join(records, 'generated')
        with open(os.path.join(gen_dir, os.listdir(gen_dir)[0], 'generation.json')) as f:
            info = json.load(f)
        return tif, info

    for name, entry in run_gan.Datasets.items():
        if harness.missing_optional_data(entry['data_path']):
            c.skip(f'{name}: phase order', f"{entry['data_path']} not found (optional dataset)")
            continue
        img = tifffile.imread(entry['data_path'])
        values = [int(v) for v in np.unique(img)]

        # 1. Phase count
        c.result(f'{name}: img_channels matches the data', len(values) == entry['img_channels'],
                 f'img_channels {entry["img_channels"]}, data has {len(values)} values {values}')

        # 2. Encoding, with the real patch code
        h5_path, info = preprocessing.load_or_build_patches(
            [entry['data_path']], patch_stride=sf, cache_file=runs.cache_path(root, entry['data_path'], l, sf), patch_size=l)
        phase_values = info['phase_values']
        c.result(f'{name}: cache records the phase values in np.unique order', phase_values == values,
                 f'cache {phase_values}, np.unique {values}')
        dataset = model.PatchDataset(h5_path)
        n_y = len(range(0, img.shape[1] - l + 1, sf))  # same loops as extract_patches
        n_x = len(range(0, img.shape[2] - l + 1, sf))
        sample = sorted(set(np.linspace(0, len(dataset) - 1, 20).astype(int).tolist()))
        bad_channels, bad_sum, seen = [], [], set()
        block_all = None  # a block holding every phase, for the decoding steps
        for idx in sample:
            patch = dataset[idx].numpy()
            iz, rest = divmod(idx, n_y * n_x)
            iy, ix = divmod(rest, n_x)
            block = img[iz*sf:iz*sf+l, iy*sf:iy*sf+l, ix*sf:ix*sf+l]
            if patch.shape[0] != len(values):
                bad_channels.append(idx)
                continue
            if not np.all(patch.sum(0) == 1):
                bad_sum.append(idx)
            if not all(np.array_equal(patch[k] == 1, block == v) for k, v in enumerate(phase_values)):
                bad_channels.append(idx)
            present = set(int(v) for v in np.unique(block))
            seen |= present
            if block_all is None and present == set(values):
                block_all = block
        c.result(f'{name}: one-hot channels sum to 1 ({len(sample)} patches)', not bad_sum,
                 f'failed at patch indices {bad_sum}' if bad_sum else f'of {len(dataset)}')
        c.result(f'{name}: channel k = grey value phase_values[k] ({len(sample)} patches)', not bad_channels,
                 f'failed at patch indices {bad_channels}' if bad_channels else f'channels {phase_values}')
        c.result(f'{name}: sampled patches cover every phase', seen == set(values),
                 f'seen {sorted(seen)}')
        if block_all is None:
            c.result(f'{name}: found a block with every phase for decoding', False, '')
            continue

        # 3. Decoding, with the real generation code
        onehot = torch.from_numpy(np.stack([(block_all == v) for v in phase_values]).astype(np.float32))[None]
        tif, gen_info = decode(name, 'decode', onehot, phase_values)
        c.result(f'{name}: generate_volume decodes the one-hot back to the same grey values',
                 tif.shape == block_all.shape and np.array_equal(tif, block_all),
                 f'{tif.shape}, values {sorted(int(v) for v in np.unique(tif))}')
        expected = {str(v): float((block_all == v).mean()) for v in phase_values}
        c.result(f'{name}: generation.json phase fractions match the block',
                 all(abs(gen_info['phase_fractions'][k] - expected[k]) < 1e-12 for k in expected),
                 ', '.join(f'{k}: {expected[k]:.4f}' for k in expected))

        # 4. The decoding check would notice a swap
        swapped, _ = decode(name, 'swapped', onehot, phase_values[::-1])
        c.result(f'{name}: reversed phase values are detected (decoded block differs)',
                 not np.array_equal(swapped, block_all), 'deliberate swap')

        # 5. Preview: rank order only (values are spread evenly over 0-255)
        preview = util.decode_phases(onehot, run_gan.image_type)[0].numpy()
        rank_preview = np.unique(preview, return_inverse=True)[1].reshape(preview.shape)
        rank_data = np.unique(block_all, return_inverse=True)[1].reshape(block_all.shape)
        shown = [round(float(v), 1) for v in np.unique(preview)]
        c.result(f'{name}: preview (decode_phases) keeps the phase order', np.array_equal(rank_preview, rank_data),
                 f'preview values {shown} for data {phase_values}'
                 + ('' if shown == phase_values else ' (display only)'))

    # Current run_gan.py settings: the networks' channel counts match the chosen data
    data_values = np.unique(tifffile.imread(run_gan.data_path[0]))
    counts = {'gf[-1]': run_gan.gf[-1], 'df[0]': run_gan.df[0], 'img_channels': run_gan.img_channels,
              'data phases': len(data_values)}
    c.result(f'current settings ({run_gan.dataset}): channel counts agree', len(set(counts.values())) == 1,
             ', '.join(f'{k} {v}' for k, v in counts.items()))
