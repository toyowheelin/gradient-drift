"""
follow_report.py - does a policy follow the car ahead as recorded drivers do?

    python follow_report.py policy.json[@angle,swing,commit,smooth] [more ...] --track <track>
                            --people follow_reference.npz

Each policy drives --cars cars behind the track's ghost leads (<track>_ghosts.npz) under the plugin's own
gap law (ChaseGapMeters 1, ChaseTimeGapSeconds 0.1, ChasePaceMaxPercent 130), nothing resetting a car.
One row each, and the people of --people (follow_style.py) first:

  follow     share of the time a lead was there spent following it (drift_env.FOLLOW_NAMES)
  gap        between the two bodies, m: median, and the 10th - 90th percentile
  runs       the 25th - 75th percentile of each stretch's own median gap: do different pairs run
             different gaps
  inside     how far inside the lead's path, m
  angle      slip angle less the lead's where it passed the same spot, deg (- = less angle)
  brake      share of the time braking: all, under 2 m behind, over 5 m behind
  slide      share of the time with a lead there that the car slid 20 deg or more
  touches    a minute of following
  like       how like a person's the following is, 0 - 1: what a discriminator trained on all the
             rows' following against the people's pays it (--follow's reward). Comparable within one
             report only, and a person's own following scores about the people row
"""
import argparse
from dataclasses import replace

import numpy as np

import drift_env as de
import fast_sim as fs
import follow_style as fo
import track_files as tf
from policy import Policy

GAP_M, TIME_GAP_S, PACE_MAX = 1.0, 0.1, 1.3


def ask(m):
    return float(np.clip((m - de.CHASE_GAP_M[0]) / (de.CHASE_GAP_M[1] - de.CHASE_GAP_M[0]), 0.0, 1.0))


def drive(world, pol, style, cars, ticks, seed, gaps=(GAP_M, GAP_M), pace=1.0):
    """(following stretches, share of lead time following, slide share, touches)"""
    cfg, rw = de.server_run_configs(pol.meta, ticks=ticks + 1, pace=pace, skill=1.0, style=style)
    cfg = replace(cfg, chase_share=1.0, chase_gap_low=ask(gaps[0]), chase_gap_high=ask(gaps[1]), chase_time_gap_s=TIME_GAP_S,
                  chase_time_gap_blind_s=TIME_GAP_S, chase_response_s=0.6, chase_pace_max=PACE_MAX / pace, follow=True,
                  recovery_start_fraction=0.0, drift_start_fraction=0.0)
    env = de.DriftVecEnv(world, n_envs=cars, env_config=cfg, reward_config=replace(rw, chase_contact_ends=0.0), seed=seed)
    obs = env.reset()
    f = np.zeros((ticks, cars, de.N_FOLLOW))
    lead, slide = np.zeros((ticks, cars), dtype=bool), np.zeros((ticks, cars), dtype=bool)
    for k in range(ticks):
        obs, *_ = env.step(np.asarray(pol(obs)))
        f[k] = env.follow
        lead[k] = obs[:, de.CHASE_OBS_SLOT] > 0.5
        slide[k] = np.abs(env.diags[:, fs.D_RealSlipAngleRad]) > np.radians(20.0)
    runs = [f[a:b, i] for i in range(cars) for a, b in fo.unbroken(f[:, i])]
    return runs, f[:, :, 0].sum() / max(lead.sum(), 1), slide[lead].mean() if lead.any() else 0.0, env.ep[:, de.E_CONTACTS].sum()


def row(label, x, medians, like, extra=''):
    gap, inside, angle, brake = x[:, :fo.N_FEATURES].T
    b = lambda m: f'{100 * np.mean(brake[m] > 0.1):.0f}' if m.any() else '-'
    q = np.percentile
    runs = f'{q(medians, 25):.1f}-{q(medians, 75):.1f}' if medians is not None and len(medians) else '-'
    return (f'{label:34s} {q(gap, 50):5.1f} {q(gap, 10):4.1f}-{q(gap, 90):<4.1f} {runs:>8s} {np.median(inside):+6.2f} {np.median(angle):+6.1f} '
            f'{b(gap >= 0):>4s} {b(gap < 2):>3s} {b(gap > 5):>3s}  {like:4.2f} {extra}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('policies', nargs='+')
    ap.add_argument('--track', required=True)
    ap.add_argument('--tracks', default=tf.TRACKS_DIR)
    ap.add_argument('--people', required=True)
    ap.add_argument('--cars', type=int, default=96)
    ap.add_argument('--ticks', type=int, default=1200)
    ap.add_argument('--seed', type=int, default=5)
    ap.add_argument('--leads', default='', help='only the leads whose label contains this (public = recorded drivers, bot)')
    ap.add_argument('--gaps', type=float, nargs=2, default=(GAP_M, GAP_M), metavar=('LOW', 'HIGH'),
                    help='the gap asked, drawn per car, m (bots with BotStyles ask different gaps)')
    args = ap.parse_args()
    w = fs.load_world(args.tracks, track=args.track)
    w.pace_ref = de.course_pace_reference(args.tracks, args.track, w)
    ghosts = np.load(f'{tf.folder(args.tracks, args.track)}/{args.track}_ghosts.npz')
    w.ghosts = ghosts['ghosts']
    if args.leads:
        w.ghosts = w.ghosts[np.char.find(ghosts['kinds'].astype(str), args.leads) >= 0]
        if not len(w.ghosts):
            raise SystemExit(f'no lead labelled {args.leads}')
    people = np.load(args.people)
    done = []
    for spec in args.policies:
        path, _, dials = spec.partition('@')
        pol = Policy.load_json(path)
        style = tuple(float(v) for v in dials.split(',')) if dials else None
        runs, share, slide, touches = drive(w, pol, style, args.cars, args.ticks, args.seed, args.gaps)
        x = np.concatenate([fo.readings(r) for r in runs]).astype(np.float32) if runs else np.zeros((0, people['readings'].shape[1]), np.float32)
        done.append((spec[-34:], x, [np.median(r[:, 1]) for r in runs], share, slide, touches))
    drove = [x for _, x, *_ in done if len(x)]
    if not drove:
        raise SystemExit('nobody followed a lead for long enough')
    import torch                    # after the driving: its threads and the simulator's fight over the cores
    from style_discriminator import StyleDiscriminator
    torch.manual_seed(0)
    d = StyleDiscriminator(people['readings'], lr=5e-4)
    n = min(len(x) for x in drove)
    rng = np.random.default_rng(0)
    d.update(torch.as_tensor(np.concatenate([x[rng.permutation(len(x))[:n]] for x in drove])), 1000, 1024)
    like = lambda x: float(d.reward(torch.as_tensor(x)).mean())
    print(f'{args.track}, {len(w.ghosts)} leads, asked {args.gaps[0]:g} - {args.gaps[1]:g} m')
    print(f"{'':34s} {'gap':>5s} {'10-90%':>9s} {'runs':>8s} {'inside':>6s} {'angle':>6s} {'brake':>4s} {'<2m':>3s} {'>5m':>3s}  like follow slide touches/min")
    print(row('people (every track)', people['readings'], None, like(people['readings'])))
    for label, x, medians, share, slide, touches in done:
        mins = share and len(x) * fo.TICK_S / 60
        if len(x):
            print(row(label, x, medians, like(x), f'{share:5.0%} {slide:5.0%} {touches / max(mins, 1e-9):8.2f}'))
        else:
            print(f'{label:34s} never followed for {fo.MIN_STRETCH_S:g} s')


if __name__ == '__main__':
    main()
