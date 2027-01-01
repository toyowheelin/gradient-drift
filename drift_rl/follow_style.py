"""
follow_style.py - how real drivers follow the car ahead, as a reward for train_ppo_gpu.py --follow.

    python follow_style.py ai_car_monitor_<date>_<time>.csv.gz [more ...] [--out follow_reference.npz]

AMP (amp_reference.py) teaches how one car moves. This is the same method on how two cars move
together: a discriminator learns to tell recorded followers from the training cars' following, and
the cars are paid for following it takes for a person's. Adversarial imitation has modelled people
driving among others before (Bhattacharyya et al., https://arxiv.org/abs/2006.06412), and a
discriminator that sees only part of the state is enough to teach a skill (Li et al., WASABI,
https://arxiv.org/abs/2206.11693).

What it reads is drift_env.FOLLOW_NAMES, relative to the lead only: the gap between the two bodies, how
far inside the lead's path the car is, its angle less the lead's at the same spot, and its brake. No
speed, place or track, so nothing it learns is tied to the track the drivers were on, and nothing the
lead alone decides can give a car away. Each is averaged over AVERAGE_TICKS, which takes out network jitter and
training noise, and read at FRAMES moments FRAME_TICKS apart, so it also sees the gap open and close.
"""
import argparse
import os

import numpy as np

import drift_env as de
import telemetry_ghosts as tg

TICK_S = 0.05          # the recordings' clock here, about the simulator's tick
AVERAGE_TICKS = 5
FRAME_TICKS = 10
FRAMES = 3
SPAN = (FRAMES - 1) * FRAME_TICKS + AVERAGE_TICKS      # ticks of following one reading needs
N_FEATURES = de.N_FOLLOW - 1
MIN_STRETCH_S = 5.0
MAX_DRIVER_SHARE = 0.1     # no one driver is more than this share of the reference


def reading_offsets():
    """Ticks back from now that each of a reading's frames averages over, (FRAMES, AVERAGE_TICKS),
    newest frame first."""
    return np.arange(FRAMES)[:, None] * FRAME_TICKS + np.arange(AVERAGE_TICKS)[None, :]


def readings(f):
    """(n, FRAMES * N_FEATURES) discriminator inputs from one car's (ticks, N_FOLLOW) run, one for every
    tick with SPAN ticks of unbroken following behind it."""
    if len(f) < SPAN:
        return np.zeros((0, FRAMES * N_FEATURES))
    held = np.convolve(f[:, 0], np.ones(SPAN), 'valid') > SPAN - 0.5
    now = np.flatnonzero(held) + SPAN - 1
    return f[now[:, None, None] - reading_offsets()[None], 1:].mean(axis=2).reshape(len(now), -1)


def lead_run(p, t0, n):
    """telemetry_ghosts' path dict on the shared clock, as one (1, n, GH_COLS) run from tick t0 on."""
    t = (t0 + np.arange(n)) * TICK_S - p['start']
    g = np.zeros((1, n, de.GH_COLS))
    g[0, :, de.GH_T] = t
    for col, key in ((de.GH_X, 'x'), (de.GH_Z, 'z'), (de.GH_HEADING, 'heading'), (de.GH_SLIP, 'slip'), (de.GH_SPEED, 'speed'),
                     (de.GH_BRAKE, 'brake')):
        v = np.unwrap(p[key]) if key in ('heading', 'slip') else p[key]
        g[0, :, col] = np.interp(t, p['t'], v)
    return g


@de.njit(cache=True)
def _follow_run(f, lead, out):
    for i in range(f.shape[1]):
        de.follow_state(f[0, i, de.GH_X], f[0, i, de.GH_Z], f[0, i, de.GH_HEADING], f[0, i, de.GH_SLIP], f[0, i, de.GH_SPEED],
                        f[0, i, de.GH_BRAKE], lead[0, i, de.GH_X], lead[0, i, de.GH_Z], lead[0, i, de.GH_HEADING],
                        lead, 0, i, lead[0, i, de.GH_T], out[i])


def unbroken(follow, min_s=MIN_STRETCH_S):
    """(start, end) of each stretch of following min_s or longer."""
    on = np.r_[0, (follow[:, 0] > 0.5).astype(int), 0]
    edges = np.flatnonzero(np.diff(on))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * TICK_S >= min_s]


def recorded_follows(path, max_kmh=250.0):
    """Every stretch of following in an AI Car Monitor recording: [(follower CarId, lead CarId, (ticks,
    N_FOLLOW))]."""
    cars = []
    for car, _, p in tg.crowd_paths(path, 0.13, max_kmh):
        t0 = int(np.ceil(p['start'] / TICK_S))
        n = int((p['start'] + p['t'][-1]) / TICK_S) - t0
        if n >= SPAN:
            cars.append((car, t0, n, lead_run(p, t0, n)))
    out = []
    for fc, f0, fn, f in cars:
        for lc, l0, ln, lead in cars:
            a, b = max(f0, l0), min(f0 + fn, l0 + ln)
            if fc == lc or (b - a) * TICK_S < MIN_STRETCH_S:
                continue
            ff, ll = f[:, a - f0:b - f0], lead[:, a - l0:b - l0]
            apart = np.hypot(ff[0, :, de.GH_X] - ll[0, :, de.GH_X], ff[0, :, de.GH_Z] - ll[0, :, de.GH_Z])
            if apart.min() > de.FOLLOW_MAX_GAP_M:
                continue
            fol = np.zeros((b - a, de.N_FOLLOW))
            _follow_run(np.ascontiguousarray(ff), np.ascontiguousarray(ll), fol)
            out += [(fc, lc, fol[u:v]) for u, v in unbroken(fol)]
    return out


def summary(runs):
    """One line of numbers on following, from a list of (ticks, N_FOLLOW) stretches."""
    f = np.concatenate(runs)
    gap, inside, angle, brake = f[:, 1:].T
    q = np.percentile
    near, far = gap < 2.0, gap > 5.0
    share = lambda m: 100 * np.mean(brake[m] > 0.1) if m.any() else float('nan')
    return (f"{len(f) * TICK_S / 60:5.1f} min | gap {q(gap, 50):4.1f} m ({q(gap, 10):.1f} - {q(gap, 90):.1f}), under 1 m {100 * np.mean(gap < 1):2.0f}%, "
            f"runs' medians {q([np.median(r[:, 1]) for r in runs], 25):.1f} - {q([np.median(r[:, 1]) for r in runs], 75):.1f}, "
            f"within a run +-{np.median([np.std(r[:, 1]) for r in runs]):.1f} | inside {np.median(inside):+.2f} m | angle {np.median(angle):+5.1f} deg | "
            f"brake {share(gap >= 0):2.0f}% (under 2 m {share(near):2.0f}%, over 5 m {share(far):2.0f}%)")


def even_out(groups, rng):
    """Row numbers that leave no group with more than MAX_DRIVER_SHARE of the rows kept."""
    ids, counts = np.unique(groups, return_counts=True)
    cap = counts.max()
    while cap > 1 and cap > MAX_DRIVER_SHARE * np.minimum(counts, cap).sum() and len(ids) * MAX_DRIVER_SHARE > 1:
        cap = int(cap * 0.95)
    return np.sort(np.concatenate([rng.permutation(np.flatnonzero(groups == g))[:cap] for g in ids]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('recordings', nargs='+')
    ap.add_argument('--out', default='follow_reference.npz')
    args = ap.parse_args()
    rows, groups, recs, every = [], [], [], []
    for n, path in enumerate(args.recordings):
        runs = recorded_follows(path)
        if not runs:
            print(f'{os.path.basename(path)}: nobody following anybody')
            continue
        print(f'{os.path.basename(path)}: {summary([r for _, _, r in runs])}')
        for fc, _, r in runs:
            x = readings(r)
            rows.append(x)
            groups.append(np.full(len(x), 1000 * n + fc))
            recs.append(np.full(len(x), n))
            every.append(r)
    if not rows:
        raise SystemExit('nobody following anybody in those recordings')
    rows, groups, recs = np.concatenate(rows).astype(np.float32), np.concatenate(groups), np.concatenate(recs)
    keep = even_out(groups, np.random.default_rng(0))
    print(f'all: {summary(every)}')
    # the drivers only as numbers: nothing here says who they are
    np.savez_compressed(args.out, readings=rows[keep], driver=np.unique(groups[keep], return_inverse=True)[1],
                        recording=recs[keep], names=np.array(de.FOLLOW_NAMES[1:]), frames=FRAMES, frame_ticks=FRAME_TICKS,
                        average_ticks=AVERAGE_TICKS)
    print(f'{len(keep):,} of {len(rows):,} readings from {len(np.unique(groups))} drivers -> {args.out}')


if __name__ == '__main__':
    main()
