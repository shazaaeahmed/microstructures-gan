'''
Check: the layer lists built from img_size give the right shapes, with no crop.

    python tests/check_shapes.py [--keep]

  a. for img_size 8, 16, 32, 64, 128 (lz = 4): the generator turns lz^3 noise into exactly
     img_size^3, its channels sum to 1, and networks.generator_output_size agrees
  b. the critic gives one score per patch (output 1^3)
  c. at 32^3 the lists are the expected ones, and run_gan.py uses layer_settings
  d. sizes that can't be built (24, 48, 33, 4) stop with a ValueError
  e. generating from 8^3 noise at img_size 32 gives 96^3
  f. padding 2 and 3 give every output voxel the same number of contributions (1 doesn't)
  g. a 4^3 piece of an 8^3 noise grid gives the same voxels as the full grid, wherever
     they depend only on noise inside the piece
~15 s on CPU.
'''
import harness

args = harness.parser(__doc__.strip().splitlines()[0]).parse_args()

with harness.Checker('Layer shapes from img_size (no crop)', device='cpu', keep=args.keep) as c:
    import os
    import torch
    import run_gan
    from microgan import networks

    torch.manual_seed(0)
    nz, nc, lz = 8, 3, 4  # small noise depth keeps the big sizes fast; shapes don't depend on it

    def build(img_size, label):
        lists = networks.layer_settings(img_size, lz, nz, nc)
        folder = os.path.join(c.scratch, label)
        os.makedirs(folder)
        Disc, Gen = networks.build_networks(folder, 1, *lists)
        return lists, Gen().eval(), Disc().eval()

    # a, b
    for size in (8, 16, 32, 64, 128):
        (dk, ds, df, dp, gk, gs, gf, gp), netG, netD = build(size, f'size{size}')
        batch = 2 if size <= 32 else 1
        with torch.no_grad():
            fake = netG(torch.randn(batch, nz, lz, lz, lz))
            score = netD(fake)
        sums_ok = torch.allclose(fake.sum(1), torch.ones(1), atol=1e-5)
        c.result(f'{size}^3: generator output from {lz}^3 noise',
                 tuple(fake.shape) == (batch, nc, size, size, size) and sums_ok
                 and networks.generator_output_size(gk, gs, gp, lz) == size,
                 f'{tuple(fake.shape)}, channels sum to 1: {sums_ok}, {len(gk)} layers')
        c.result(f'{size}^3: critic gives one score per patch', tuple(score.shape) == (batch, 1, 1, 1, 1),
                 f'{tuple(score.shape)}, {len(dk)} layers')

    # c
    dk, ds, df, dp, gk, gs, gf, gp = networks.layer_settings(32, 4, 32, nc)
    expected = {'gk': [4, 4, 4, 4], 'gs': [2, 2, 2, 2], 'gp': [2, 2, 2, 3], 'gf': [32, 256, 128, 64, nc],
                'dk': [4, 4, 4, 4], 'ds': [2, 2, 2, 1], 'dp': [1, 1, 1, 0], 'df': [nc, 64, 128, 256, 1]}
    got = {'gk': gk, 'gs': gs, 'gp': gp, 'gf': gf, 'dk': dk, 'ds': ds, 'dp': dp, 'df': df}
    wrong = [k for k in expected if got[k] != expected[k]]
    c.result('32^3: lists as expected', not wrong, f'differ: {wrong}' if wrong else 'gf/df widths as before')
    current = networks.layer_settings(run_gan.img_size, run_gan.lz, run_gan.z_channels, run_gan.img_channels)
    in_run_gan = (run_gan.dk, run_gan.ds, run_gan.df, run_gan.dp, run_gan.gk, run_gan.gs, run_gan.gf, run_gan.gp)
    c.result('run_gan.py uses layer_settings', tuple(current) == in_run_gan,
             f'img_size {run_gan.img_size}, lz {run_gan.lz}')

    # d
    for size in (24, 48, 33, 4):
        try:
            networks.layer_settings(size, lz, nz, nc)
            c.result(f'img_size {size} is refused', False, 'no error')
        except ValueError as e:
            c.result(f'img_size {size} is refused', True, str(e)[:60] + '...')

    # e
    (_, _, _, _, gk, gs, gf, gp), netG, _ = build(32, 'gen8')
    with torch.no_grad():
        big = netG(torch.randn(1, nz, 8, 8, 8))
    c.result('generating from 8^3 noise at 32^3 gives 96^3',
             tuple(big.shape[2:]) == (96, 96, 96) and networks.generator_output_size(gk, gs, gp, 8) == 96,
             f'{tuple(big.shape[2:])}')

    # f
    def contributions(p):
        layer = torch.nn.ConvTranspose3d(1, 1, 4, 2, p, bias=False)
        layer.weight.data.fill_(1)
        with torch.no_grad():
            return layer(torch.ones(1, 1, 6, 6, 6))
    for p in (2, 3):
        out = contributions(p)
        c.result(f'padding {p}: every output voxel gets the same contributions',
                 bool((out == out.flatten()[0]).all()), f'all {int(out.flatten()[0])}')
    out = contributions(1)
    c.result('padding 1 (the old setting): edge voxels get fewer (shows f can fail)',
             bool((out != out.max()).any()), f'values {sorted(set(int(v) for v in out.unique()))}')

    # g: output voxels of the piece that depend only on noise inside it, per axis (out = s*i + kk - p)
    def clean_window(gk, gs, gp, full, start, piece):
        sizes_full, sizes_piece = [full], [piece]
        for k, s, p in zip(gk, gs, gp):
            sizes_full.append((sizes_full[-1] - 1) * s - 2 * p + k)
            sizes_piece.append((sizes_piece[-1] - 1) * s - 2 * p + k)
        offsets = [start * 2 ** t for t in range(len(gk) + 1)]  # each layer doubles the offset

        def clean(o, level):
            # voxel o exists in the piece, and so do all the voxels it is built from
            if not 0 <= o < sizes_piece[level]:
                return False
            if level == 0:
                return True
            k, s, p = gk[level - 1], gs[level - 1], gp[level - 1]
            o_full = o + offsets[level]
            for kk in range(k):
                if (o_full + p - kk) % s == 0:
                    i_full = (o_full + p - kk) // s
                    if 0 <= i_full < sizes_full[level - 1] and not clean(i_full - offsets[level - 1], level - 1):
                        return False
            return True
        idx = [o for o in range(sizes_piece[-1]) if clean(o, len(gk))]
        return idx, offsets[-1]

    torch.manual_seed(1)
    with torch.no_grad():
        z = torch.randn(1, nz, 8, 8, 8)
        full_out = netG(z)
        start = 2
        piece_out = netG(z[:, :, start:start + 4, start:start + 4, start:start + 4])
    idx, offset = clean_window(gk, gs, gp, 8, start, 4)
    if not idx:
        c.result('piece of the noise grid matches the full grid', False, 'no voxel depends only on the piece')
    else:
        lo, hi = idx[0], idx[-1] + 1
        contiguous = idx == list(range(lo, hi))
        a = piece_out[:, :, lo:hi, lo:hi, lo:hi]
        b = full_out[:, :, lo + offset:hi + offset, lo + offset:hi + offset, lo + offset:hi + offset]
        diff = (a - b).abs().max().item()
        edge = (piece_out - full_out[:, :, offset:offset + 32, offset:offset + 32, offset:offset + 32]).abs().max().item()
        c.result('piece of the noise grid matches the full grid inside the window',
                 contiguous and diff < 1e-5,
                 f'window {lo}..{hi - 1} of 0..31 per axis, max difference {diff:.1e} '
                 f'(whole piece incl. edges: {edge:.1e})')
        shifted = full_out[:, :, lo + offset + 1:hi + offset + 1, lo + offset:hi + offset, lo + offset:hi + offset]
        c.result('compared one voxel off, they differ (shows g can fail)',
                 shifted.shape == a.shape and (a - shifted).abs().max().item() > 1e-4,  # 10x the match tolerance
                 f'max difference {(a - shifted).abs().max().item():.1e}' if shifted.shape == a.shape
                 else f'shapes {tuple(a.shape)} vs {tuple(shifted.shape)}')
