"""
player_lines.py - where players drift across the course, from their recordings, for the zones and
the drift line.

The course edge build_course.py finds is where the paving ends or the first wall stands. Where a
corner opens onto paving nobody drives (Klutch Kickers' hairpin exit onto the drag strip and the
start grid) that edge bulges metres out, and the zone painted along it and the drift line moved
into it follow the bulge out and back. No rule on the track's shape alone told that apron from a
real wide place on another track. The players do: of 17 drivers on Klutch Kickers' public server,
95% of the drifting samples there stay within 2.9 m of the AI line on the outside, where the paving
runs out to 10 m.

From recordings in the AI Car Monitor's columns (tools/players_to_monitor.py turns the plugin's
RecordPlayers files into those), each sample of a car sliding (body slip over MIN_SLIP_DEG) above
MIN_KMH is put on the AI-line point nearest it, across the course between that point's two edges.
Per point: how many such samples and drivers, and where the outer DRIFT_SHARE of them reach either
side (their EDGE_PERCENTILE and 100 - EDGE_PERCENTILE positions across).

Out: <track>_player_drift.csv in the track's folder, one row per AI-line point:
  PointId, Samples, Drivers, PositiveX, PositiveZ (how far towards the positive edge drifting players
  reach), NegativeX, NegativeZ (towards the negative edge), MedianX, MedianZ.
Points with too few samples are left empty. build_zones.py makes the zone edges from it
(zone_edges: the course edge brought in to PLAYER_MARGIN_M past where players drift, where enough
of them were recorded); the course edges themselves (what the bots' sensors read) stay as built.

    python player_lines.py --track adc_klutch_kickers_drifters_paradise ai_car_monitor_*.csv.gz
    python player_lines.py --track <name> <folder of recordings>

A recording made on another track (few samples near this AI line) is left out, said so.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import track_files as tf

MIN_KMH = 25.0              # slower than this is parking, pitting or a spin, not a drift
MIN_SLIP_DEG = 15.0         # body slip (heading against the direction of travel) of a car sliding
MAX_SLIP_DEG = 100.0        # past this the car is spinning or reversing
MAX_OFF_LINE_M = 25.0       # samples further than this from every AI-line point are elsewhere
MAX_HEIGHT_M = 6.0          # nor more than this above or below it (tracks share a map's X/Z in places)
MIN_NEAR_SHARE = 0.3        # a recording with fewer of its moving samples near the line is another track's
EDGE_PERCENTILE = 95.0      # where the outer 5% of drifting samples start, either side
MIN_SAMPLES = 40            # per point, for its row to count
MIN_DRIVERS = 3             # different drivers per point, so one player's habit is not the course
MAX_GAP_S = 0.5             # a car's samples further apart than this start a new stretch
# AssettoServer names an AI car "<NamePrefix> <slot>" ("Traffic 16"): the bots, not players (a server
# with another prefix, or the plugin's BotNames, gives its own with --bots)
BOT_NAMES = r'^Traffic \d+$'
COLUMNS = ['PointId', 'Samples', 'Drivers', 'PositiveX', 'PositiveZ', 'NegativeX', 'NegativeZ', 'MedianX', 'MedianZ']


def recordings(paths):
    """The recording files named, folders searched for ai_car_monitor_* / monitor_* CSVs."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            for pat in ('*.csv', '*.csv.gz'):
                out += sorted(glob.glob(os.path.join(p, pat)))
        else:
            out.append(p)
    return out


def drifting_samples(d, bots=BOT_NAMES):
    """(x, y, z, driver) of a recording's samples of cars drifting (MIN_KMH, MIN_SLIP_DEG), bots' cars
    (DriverName matching the bots pattern) left out."""
    d = d[np.isfinite(d.X) & np.isfinite(d.Z) & (d.X.abs() < 1e5) & (d.Z.abs() < 1e5)]
    if bots and 'DriverName' in d:
        d = d[~d.DriverName.astype(str).str.match(bots)]
    if 'Y' not in d:
        d = d.assign(Y=np.nan)
    xs, ys, zs, who = [], [], [], []
    for car, c in d.groupby('CarId', sort=False):
        c = c.sort_values('ClientTimeMs')
        t = c.ClientTimeMs.to_numpy(float) / 1000.0
        x, z = c.X.to_numpy(float), c.Z.to_numpy(float)
        if len(t) < 3:
            continue
        # direction of travel from the positions (some clients send no velocity), across each sample
        dt = np.r_[t[1] - t[0], t[2:] - t[:-2], t[-1] - t[-2]]
        dx = np.r_[x[1] - x[0], x[2:] - x[:-2], x[-1] - x[-2]]
        dz = np.r_[z[1] - z[0], z[2:] - z[:-2], z[-1] - z[-2]]
        gap = np.r_[np.diff(t), 0.0]
        ok = (dt > 0) & (dt < 2 * MAX_GAP_S) & (gap < MAX_GAP_S)
        speed = np.where(ok, np.hypot(dx, dz) / np.where(dt > 0, dt, 1.0), 0.0) * 3.6
        hx = (c.WheelFL_X + c.WheelFR_X - c.WheelRL_X - c.WheelRR_X).to_numpy(float)
        hz = (c.WheelFL_Z + c.WheelFR_Z - c.WheelRL_Z - c.WheelRR_Z).to_numpy(float)
        slip = np.degrees(np.abs(np.arctan2(hx * dz - hz * dx, hx * dx + hz * dz)))
        keep = ok & (speed > MIN_KMH) & (slip > MIN_SLIP_DEG) & (slip < MAX_SLIP_DEG) & (np.hypot(hx, hz) > 0.5)
        xs.append(x[keep])
        ys.append(c.Y.to_numpy(float)[keep])
        zs.append(z[keep])
        name = str(c.DriverName.iloc[0]) if 'DriverName' in c else str(car)
        who.append(np.full(keep.sum(), name, dtype=object))
    if not xs:
        return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=object)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(who)


def across(edges, x, z):
    """Each sample's nearest AI-line point and its place across the course there: 0 at the negative
    edge, 1 at the positive one (outside 0-1 past them). Returns (point, share, distance to the line)."""
    from scipy.spatial import cKDTree
    pos = edges[['PositiveEdgeX', 'PositiveEdgeZ']].to_numpy(float)
    neg = edges[['NegativeEdgeX', 'NegativeEdgeZ']].to_numpy(float)
    p_m, n_m = edges.PositiveSideM.to_numpy(float), edges.NegativeSideM.to_numpy(float)
    line = (neg * p_m[:, None] + pos * n_m[:, None]) / np.maximum(p_m + n_m, 1e-6)[:, None]
    dist, i = cKDTree(line).query(np.c_[x, z])
    seg = pos[i] - neg[i]
    share = ((np.c_[x, z] - neg[i]) * seg).sum(axis=1) / np.maximum((seg * seg).sum(axis=1), 1e-9)
    return i, share, dist


def build(edges, files, line_y=None, log=print, bots=BOT_NAMES):
    """The per-point table (COLUMNS) from the recordings. line_y: the AI line's height per point, so
    a sample over or under it (another track on the same map) is not counted."""
    n = len(edges)
    pts, shares, who = [], [], []
    for f in files:
        try:
            d = pd.read_csv(f)
        except (OSError, ValueError, pd.errors.ParserError) as e:
            log(f'  {os.path.basename(f)}: not read ({e})')
            continue
        need = {'ClientTimeMs', 'CarId', 'X', 'Z', 'WheelFL_X', 'WheelFR_X', 'WheelRL_X', 'WheelRR_X'}
        if not need <= set(d.columns):
            log(f'  {os.path.basename(f)}: not a recording in the AI Car Monitor\'s columns, left out')
            continue
        x, y, z, w = drifting_samples(d, bots)
        if not len(x):
            log(f'  {os.path.basename(f)}: no drifting samples')
            continue
        i, s, dist = across(edges, x, z)
        near = dist < MAX_OFF_LINE_M
        if line_y is not None:
            near &= ~(np.abs(y - np.asarray(line_y, float)[i]) > MAX_HEIGHT_M)      # no height: not held against it
        if near.mean() < MIN_NEAR_SHARE:
            log(f'  {os.path.basename(f)}: only {near.mean():.0%} of its drifting samples near this AI line '
                '(another track?), left out')
            continue
        log(f'  {os.path.basename(f)}: {near.sum()} drifting samples from {len(set(w[near]))} drivers')
        pts.append(i[near])
        shares.append(s[near])
        who.append(w[near])
    out = pd.DataFrame({'PointId': np.arange(n)})
    for c in COLUMNS[1:]:
        out[c] = np.nan
    out['Samples'] = 0
    out['Drivers'] = 0
    if not pts:
        return out
    pts, shares, who = np.concatenate(pts), np.concatenate(shares), np.concatenate(who)
    pos = edges[['PositiveEdgeX', 'PositiveEdgeZ']].to_numpy(float)
    neg = edges[['NegativeEdgeX', 'NegativeEdgeZ']].to_numpy(float)
    order = np.argsort(pts, kind='stable')
    pts, shares, who = pts[order], shares[order], who[order]
    starts = np.searchsorted(pts, np.arange(n + 1))
    for p in range(n):
        s = shares[starts[p]:starts[p + 1]]
        out.loc[p, 'Samples'] = len(s)
        out.loc[p, 'Drivers'] = len(set(who[starts[p]:starts[p + 1]]))
        if len(s) < MIN_SAMPLES or out.loc[p, 'Drivers'] < MIN_DRIVERS:
            continue
        for col, q in (('Positive', EDGE_PERCENTILE), ('Negative', 100.0 - EDGE_PERCENTILE), ('Median', 50.0)):
            at = neg[p] + (pos[p] - neg[p]) * np.percentile(s, q)
            out.loc[p, col + 'X'], out.loc[p, col + 'Z'] = at
    return out


def player_drift_path(tracks, track):
    return tf.path(tracks, 'player_drift', track)


def read(tracks, track, n):
    """The track's player drift table, or None (no file, or not on this many points)."""
    path = player_drift_path(tracks, track)
    if not os.path.exists(path):
        return None
    t = pd.read_csv(path)
    return t if len(t) == n and set(COLUMNS) <= set(t.columns) else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tf.tracks_arg(ap)
    ap.add_argument('--track', required=True)
    ap.add_argument('recordings', nargs='+', help='AI Car Monitor CSVs (or folders of them)')
    ap.add_argument('--bots', default=BOT_NAMES, help=f'driver names that are bots, left out (regex; default {BOT_NAMES!r})')
    args = ap.parse_args(argv)
    edges_path = tf.path(args.tracks, 'course_edges', args.track)
    if os.path.exists(edges_path + '.before_zone_line'):
        edges_path += '.before_zone_line'          # the edges on the line as built (point ids are the same)
    if not os.path.exists(edges_path):
        sys.exit(f'{edges_path} not found: build the course first (build_course.py)')
    edges = pd.read_csv(edges_path)
    line_y = None
    line = tf.path(args.tracks, 'fast_lane', args.track)
    line = line + '.before_zone_line' if os.path.exists(line + '.before_zone_line') else line
    if os.path.exists(line):
        from zone_line import read_line
        xyz = read_line(open(line, 'rb').read())
        line_y = xyz[:, 1] if len(xyz) == len(edges) else None
    files = recordings(args.recordings)
    if not files:
        sys.exit('no recordings found')
    print(f'{args.track}: {len(files)} recording(s)')
    table = build(edges, files, line_y, bots=args.bots)
    out = player_drift_path(args.tracks, args.track)
    if os.path.islink(out):
        os.remove(out)
    table.to_csv(out, index=False, float_format='%.3f')
    known = np.isfinite(table.PositiveX.to_numpy(float))
    print(f'{known.sum()} of {len(table)} points with {MIN_SAMPLES}+ drifting samples from {MIN_DRIVERS}+ drivers; '
          f'written: {out}')


if __name__ == '__main__':
    main()
