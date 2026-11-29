"""
build_zones.py - places Formula Drift-style OUTSIDE ZONES on the course and writes them as a CSV.

Why this exists: everything the trainer paid for was per metre along the racing
line, so the policy drove the racing line - apex on the inside third of every corner, never on
the outside third. A drift course is judged the other way round: the rear of the car is to be
kept in zones marked along the OUTSIDE edge (Formula Drift: "place the rear of their vehicle in
between the cones for the length of the zone while in drift"; 40 of a run's 100 points are how
completely the zones are filled, and anything past a zone's outer boundary is "No-Go").

Where the zones go is worked out from the course's own shape (the course edges build_course.py
wrote), nothing track-specific:
  1. The course centreline (midway between the two edges, their spikes smoothed out: SPIKE_M) is cut into corners: stretches that
     turn one way with a radius under CORNER_RADIUS_M.
  2. Each corner gets one zone on its outside edge, by how far the corner turns:
       150 deg or more   outside zone over 30% - 90% of the corner (a long sweeper: on it early)
       90 - 150 deg      outside zone over 45% - 95% (mid-corner to exit, where the car is carried)
       45 - 90 deg       touch and go over the last 30% (a short zone: the rear only has to reach it)
       under 45 deg      nothing (a kink)
  3. A zone is ZONE_DEPTH_M deep, measured in from the course edge.

Output (in drift_rl/tracks/<track>/): <track>_course_zones.csv, one row per
zone, in spline point ids. fast_sim.load_world() reads it; without it there are no zones.
Zones can also be drawn by hand (setup's zone editor): such a file says Source=edited, and this
script keeps it rather than placing zones again (--replace places them again). Each row also
carries where its ends are (FirstX/Z, LastX/Z on its edge), so hand-drawn zones follow a course
that was built again with other point ids.

    python build_zones.py                 # writes the file, prints the zones
    python build_zones.py --plot          # also writes course_zones.png
    python build_zones.py --track <name>    # another track (see build_course.py)
    python build_zones.py --replace       # place zones again over hand-drawn ones
    python build_zones.py --score A.csv   # how well recorded laps fill the zones (plugin telemetry or
                                          # the in-game recorder's CSV; repeatable)
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import track_files as tf

_HERE = os.path.dirname(os.path.abspath(__file__))

CORNER_RADIUS_M = 80.0          # the centreline turning tighter than this is a corner
CURVATURE_WINDOW_M = 12.0       # curvature is measured across this much centreline
MIN_TURN_DEG = 45.0             # a corner turning less than this gets no zone
# (corner turns at least this many degrees, zone kind, zone from / to as fractions of the corner)
ZONE_RULES = [(150.0, 'outside zone', 0.30, 0.90),
              (90.0, 'outside zone', 0.45, 0.95),
              (MIN_TURN_DEG, 'touch and go', 0.70, 1.00)]
ZONE_DEPTH_M = 3.0              # also drift_env.RewardConfig.zone_depth_m
REAR_AXLE_BEHIND_CENTRE_M = 1.3
# Where nothing marks the course (no cones or stacks) its edge is the paving up to the first wall,
# so on a corner with open run-off the edge jumps out 10-25 m for a few points, and the mesh makes
# it zigzag by a metre or two from point to point. Zones are placed, drawn, painted and scored on
# an edge whose width each side is first held within SPIKE_M of its median over SPIKE_WINDOW points
# around it, then averaged over SMOOTH_POINTS points (GradientDriftPlugin/DriftZones.cs does the
# same). Only widths that come in by more than SMOOTH_KEEP_M change: the edge never moves out. The trainer's own
# course inputs are unchanged.
SPIKE_WINDOW = 15
SPIKE_M = 1.0
SMOOTH_POINTS = 5
SMOOTH_KEEP_M = 0.01


def smooth_widths(half):
    """One side's widths (m from the line, per point round the lap): held within SPIKE_M of their
    running median over SPIKE_WINDOW points, then a running mean over SMOOTH_POINTS, kept only where
    it pulls the edge in (a zone's paint must not reach past the road where the edge dips in)."""
    half = np.asarray(half, dtype=float)
    n = len(half)
    k = min(SPIKE_WINDOW // 2, (n - 1) // 2)
    if k < 1:
        return half.copy()
    idx = (np.arange(n)[:, None] + np.arange(-k, k + 1)[None, :]) % n
    med = np.median(half[idx], axis=1)
    held = np.clip(half, med - SPIKE_M, med + SPIKE_M)
    a = min(SMOOTH_POINTS // 2, (n - 1) // 2)
    idx = (np.arange(n)[:, None] + np.arange(-a, a + 1)[None, :]) % n
    mean = held[idx].mean(axis=1)
    return np.where(half - mean > SMOOTH_KEEP_M, mean, half)        # only ever pulled in, never out


def smooth_edges(edges):
    """The course-edges table with its spikes taken out (see SPIKE_M): a point whose width is
    clipped has that edge moved along the same cross-track line. Other rows are left exactly as they
    are. A table without the width columns, or one already smoothed, comes back unchanged."""
    if edges.attrs.get('smoothed') or not {'PositiveSideM', 'NegativeSideM'} <= set(edges.columns):
        return edges
    out = edges.copy()
    out.attrs['smoothed'] = True
    p_m, n_m = edges.PositiveSideM.to_numpy(float), edges.NegativeSideM.to_numpy(float)
    new_p, new_n = smooth_widths(p_m), smooth_widths(n_m)
    changed = (new_p != p_m) | (new_n != n_m)
    if not changed.any():
        return out
    pos = edges[['PositiveEdgeX', 'PositiveEdgeZ']].to_numpy(float)
    neg = edges[['NegativeEdgeX', 'NegativeEdgeZ']].to_numpy(float)
    across = pos - neg
    width = np.linalg.norm(across, axis=1)
    ok = changed & (width > 1e-6) & (p_m + n_m > 1e-6)
    unit = across / np.maximum(width, 1e-6)[:, None]
    line = pos - across * (p_m / np.maximum(p_m + n_m, 1e-6))[:, None]
    pos_new = line + unit * new_p[:, None]
    neg_new = line - unit * new_n[:, None]
    out.loc[ok, 'PositiveSideM'] = new_p[ok]
    out.loc[ok, 'NegativeSideM'] = new_n[ok]
    out.loc[ok, ['PositiveEdgeX', 'PositiveEdgeZ']] = pos_new[ok]
    out.loc[ok, ['NegativeEdgeX', 'NegativeEdgeZ']] = neg_new[ok]
    return out


# Where players' recordings say how far out they drift (player_lines.py: <track>_player_drift.csv),
# the zones' edge is the course edge brought in to PLAYER_MARGIN_M past the outer 5% of their drifting:
# a corner that opens onto paving nobody drives (Klutch Kickers' hairpin exit onto the drag strip and
# start grid) bulges the course edge metres out, and the zone painted along it and the drift line
# followed the bulge out and back. Never nearer the AI line than PLAYER_MIN_SIDE_M, and never out past
# the course edge. The cut is held to its running median over PLAYER_MEDIAN_POINTS (one point's few
# samples are not the course; a point counts where half of those round it were recorded), eased in and out at PLAYER_SLOPE per metre and smoothed over
# SMOOTH_POINTS. Points without enough recorded drifting keep the course edge. Written as
# <track>_zone_edges.csv (the course edges' columns): the plugin paints and scores zones on it and
# zone_line.py moves the drift line to it; the course edges (what the bots' sensors read) stay.
PLAYER_MARGIN_M = 1.0
PLAYER_MIN_SIDE_M = ZONE_DEPTH_M
PLAYER_MEDIAN_POINTS = 7
PLAYER_SLOPE = 0.25
MIN_CUT_M = 0.05                # a zone edge file is written only if some point comes in more than this


def _running(a, half, fn):
    n = len(a)
    half = min(half, (n - 1) // 2)
    if half < 1:
        return a.copy()
    idx = (np.arange(n)[:, None] + np.arange(-half, half + 1)[None, :]) % n
    return fn(a[idx], axis=1)


def zone_edges(edges, drift):
    """The zones' edges: the (smoothed) course edges brought in to where players drift (drift: the
    player_lines table on the same points, or None). Returns (table, metres cut per point (n, 2):
    positive, negative side)."""
    edges = smooth_edges(edges)
    n = len(edges)
    cut = np.zeros((n, 2))
    if drift is None or len(drift) != n:
        return edges, cut
    pos = edges[['PositiveEdgeX', 'PositiveEdgeZ']].to_numpy(float)
    neg = edges[['NegativeEdgeX', 'NegativeEdgeZ']].to_numpy(float)
    p_m, n_m = edges.PositiveSideM.to_numpy(float), edges.NegativeSideM.to_numpy(float)
    across = pos - neg
    width = np.linalg.norm(across, axis=1)
    unit = across / np.maximum(width, 1e-6)[:, None]
    line = pos - across * (p_m / np.maximum(p_m + n_m, 1e-6))[:, None]
    step = np.linalg.norm(np.roll(line, -1, 0) - line, axis=1)
    for k, (side, have) in enumerate(((1.0, p_m), (-1.0, n_m))):
        name = 'Positive' if side > 0 else 'Negative'
        reach_xz = drift[[name + 'X', name + 'Z']].to_numpy(float)
        reach = side * ((reach_xz - line) * unit).sum(axis=1)               # metres out from the line
        want = np.maximum(reach + PLAYER_MARGIN_M, PLAYER_MIN_SIDE_M)
        c = np.where(np.isfinite(reach), np.maximum(have - want, 0.0), np.nan)
        # the median of the known points round each point, where at least half of them are known
        known = _running(np.isfinite(c).astype(float), PLAYER_MEDIAN_POINTS // 2, np.mean) >= 0.5
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)          # windows with nothing known
            c = np.where(known, _running(c, PLAYER_MEDIAN_POINTS // 2, np.nanmedian), 0.0)
        c = np.nan_to_num(c)
        for _ in range(3):                  # eased in and out (a closed loop: three passes settle it)
            for i in range(n):
                c[i] = min(c[i], c[i - 1] + PLAYER_SLOPE * step[i - 1])
            for i in range(n - 1, -1, -1):
                c[i] = min(c[i], c[(i + 1) % n] + PLAYER_SLOPE * step[i])
        c = _running(c, SMOOTH_POINTS // 2, np.mean)
        cut[:, k] = np.clip(c, 0.0, np.maximum(have - PLAYER_MIN_SIDE_M, 0.0))
    if not (cut > MIN_CUT_M).any():
        return edges, np.zeros((n, 2))
    out = edges.copy()
    new_p, new_n = p_m - cut[:, 0], n_m - cut[:, 1]
    out['PositiveSideM'], out['NegativeSideM'] = new_p.round(3), new_n.round(3)
    out[['PositiveEdgeX', 'PositiveEdgeZ']] = (line + unit * new_p[:, None]).round(3)
    out[['NegativeEdgeX', 'NegativeEdgeZ']] = (line - unit * new_n[:, None]).round(3)
    return out, cut


def find_corners(mid):
    """Corners of a closed centreline (n, 2): list of (first point, last point, +1 left / -1 right,
    degrees turned, tightest radius m)."""
    n = len(mid)
    seg = np.linalg.norm(np.roll(mid, -1, 0) - mid, axis=1)
    k = max(2, int(round(0.5 * CURVATURE_WINDOW_M / seg.mean())))
    pad = np.r_[mid[-2 * k:], mid, mid[:2 * k]]
    kernel = np.ones(2 * k + 1) / (2 * k + 1)
    smooth = np.stack([np.convolve(pad[:, j], kernel, mode='valid') for j in range(2)], 1)[k:k + n]
    step = np.roll(smooth, -1, 0) - np.roll(smooth, 1, 0)
    heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    turn = np.roll(heading, -k) - np.roll(heading, k)
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    span = np.array([seg[np.arange(i - k, i + k) % n].sum() for i in range(n)])
    curvature = turn / span
    side = np.where(np.abs(curvature) > 1.0 / CORNER_RADIUS_M, np.sign(curvature), 0.0)
    start = int(np.argmax(side == 0))                      # begin the walk on a straight
    order = (np.arange(n) + start) % n
    corners, j = [], 0
    while j < n:
        if side[order[j]] == 0:
            j += 1
            continue
        e = j
        while e + 1 < n and side[order[e + 1]] == side[order[j]]:
            e += 1
        pts = order[j:e + 1]
        corners.append((int(pts[0]), int(pts[-1]), int(side[pts[0]]),
                        float(np.degrees(abs(np.sum(curvature[pts] * seg[pts])))),
                        float(1.0 / np.abs(curvature[pts]).max())))
        j = e + 1
    return sorted(corners), seg


def place_zones(edges):
    """edges: the course-edges table (its spikes taken out first). Returns a list of zone dicts."""
    edges = smooth_edges(edges)
    pos = edges[['PositiveEdgeX', 'PositiveEdgeZ']].to_numpy()
    neg = edges[['NegativeEdgeX', 'NegativeEdgeZ']].to_numpy()
    n = len(pos)
    corners, seg = find_corners(0.5 * (pos + neg))
    zones = []
    for number, (first, last, direction, turned, radius) in enumerate(corners, 1):
        rule = next((r for r in ZONE_RULES if turned >= r[0]), None)
        if rule is None:
            continue
        pts = np.arange(first, first + ((last - first) % n) + 1) % n
        along = np.cumsum(seg[pts]) / seg[pts].sum()
        inside = pts[(along >= rule[2]) & (along <= rule[3] + 1e-9)]
        edge = neg if direction > 0 else pos               # a left turn's outside is the right-hand edge
        zones.append({'corner': number, 'kind': rule[1], 'side': -direction, 'first': int(inside[0]),
                      'last': int(inside[-1]), 'turned': turned, 'radius': radius,
                      'length': float(np.linalg.norm(np.diff(edge[inside], axis=0), axis=1).sum()),
                      'points': inside})
    return zones


HELD_MIN_TURN_DEG = 90.0        # corners at least this long are drifted in one direction...
HELD_FROM, HELD_TO = 0.15, 0.90 # ...from this far into the corner to this far (entry and exit flips are free)
HELD_JOIN_GAP_M = 10.0          # two corners the same way with less than this between them count as one here


def held_side_per_point(pos, neg):
    """Per centreline point: the outside edge (+1 positive, -1 negative, as zone sides) where the
    tail has to stay out, 0 where a change of direction is fine. pos, neg: (n, 2) edge points."""
    n = len(pos)
    corners, seg = find_corners(0.5 * (np.asarray(pos) + np.asarray(neg)))
    corners = join_corners(corners, seg)
    side = np.zeros(n)
    for first, last, direction, turned, _ in corners:
        if turned < HELD_MIN_TURN_DEG:
            continue
        pts = np.arange(first, first + ((last - first) % n) + 1) % n
        along = np.cumsum(seg[pts]) / seg[pts].sum()
        side[pts[(along >= HELD_FROM) & (along <= HELD_TO)]] = -direction
    return side


def join_corners(corners, seg):
    """Corners in order round the lap with same-direction neighbours less than HELD_JOIN_GAP_M apart
    merged (a long corner whose radius opens out for a few metres in the middle is still one
    corner to hold the tail out through). Degrees add; the radius is the tighter one."""
    n = len(seg)
    out = []
    for c in corners:
        if out:
            first, last, direction, turned, radius = out[-1]
            gap = np.arange(last + 1, c[0]) % n
            if c[2] == direction and seg[gap].sum() < HELD_JOIN_GAP_M:
                out[-1] = (first, c[1], direction, turned + c[3], min(radius, c[4]))
                continue
        out.append(c)
    if len(out) > 1:
        first, last, direction, turned, radius = out[-1]
        c = out[0]
        gap = np.arange(last + 1, c[0] + n) % n
        if c[2] == direction and seg[gap].sum() < HELD_JOIN_GAP_M:
            out[0] = (first, c[1], direction, turned + c[3], min(radius, c[4]))
            out.pop()
    return out


ZONE_COLUMNS = ['Zone', 'Kind', 'Side', 'FirstPointId', 'LastPointId', 'LengthM', 'Corner', 'CornerTurnsDeg',
                'CornerRadiusM', 'Source', 'FirstX', 'FirstZ', 'LastX', 'LastZ']
ZONE_KINDS = ('outside zone', 'touch and go')


def edge_arrays(edges):
    """The course's positive (left) and negative (right) edges, (n, 2) each, as zones are drawn on
    them (spikes taken out)."""
    edges = smooth_edges(edges)
    return (edges[['PositiveEdgeX', 'PositiveEdgeZ']].to_numpy(dtype=float),
            edges[['NegativeEdgeX', 'NegativeEdgeZ']].to_numpy(dtype=float))


def zone_points(first, last, n):
    """The point ids from first to last going round the lap (first > last wraps past the start)."""
    return np.arange(int(first), int(first) + (int(last) - int(first)) % n + 1) % n


def finish_zone(zone, pos, neg):
    """Fills a zone's points and length (m along its edge) from first, last and side."""
    zone['points'] = zone_points(zone['first'], zone['last'], len(pos))
    edge = pos if zone['side'] > 0 else neg
    zone['length'] = float(np.linalg.norm(np.diff(edge[zone['points']], axis=0), axis=1).sum())
    return zone


def write_zones(path, zones, edges, source='auto'):
    """Writes zones (dicts as place_zones makes them; corner facts may be None) as a course_zones
    file. source 'edited' marks zones drawn by hand, which a later run of this script keeps."""
    pos, neg = edge_arrays(edges)

    def num(v, fmt):
        return '' if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)
    with open(path, 'w', newline='') as f:
        f.write(','.join(ZONE_COLUMNS) + '\n')
        for i, z in enumerate(zones, 1):
            finish_zone(z, pos, neg)
            edge = pos if z['side'] > 0 else neg
            a, b = edge[z['first']], edge[z['last']]
            f.write(f"{i},{z['kind']},{int(z['side'])},{int(z['first'])},{int(z['last'])},{z['length']:.1f},"
                    f"{num(z.get('corner'), 'd')},{num(z.get('turned'), '.0f')},{num(z.get('radius'), '.0f')},{source},"
                    f"{a[0]:.2f},{a[1]:.2f},{b[0]:.2f},{b[1]:.2f}\n")
    return path


def read_zones(path, edges):
    """A course_zones file as (zones, edited): zones as place_zones makes them. A hand-edited file
    whose ends no longer sit on the course's points (the course was built again) has its ends moved
    to the nearest points of the same edge."""
    pos, neg = edge_arrays(edges)
    n = len(pos)
    table = pd.read_csv(path)
    edited = 'Source' in table and (table.Source.astype(str) == 'edited').any()
    zones = []
    for _, r in table.iterrows():
        side = 1 if r.Side > 0 else -1
        first, last = int(r.FirstPointId), int(r.LastPointId)
        if edited and 'FirstX' in table and not pd.isna(r.FirstX):
            edge = pos if side > 0 else neg
            first = int(np.argmin(np.hypot(edge[:, 0] - r.FirstX, edge[:, 1] - r.FirstZ)))
            last = int(np.argmin(np.hypot(edge[:, 0] - r.LastX, edge[:, 1] - r.LastZ)))
        first, last = first % n, last % n

        def opt(name, kind):
            return kind(r[name]) if name in table and not pd.isna(r[name]) else None
        kind = str(r.Kind) if 'Kind' in table and str(r.Kind) in ZONE_KINDS else ZONE_KINDS[0]
        zones.append(finish_zone({'kind': kind, 'side': side, 'first': first, 'last': last,
                                  'corner': opt('Corner', int), 'turned': opt('CornerTurnsDeg', float),
                                  'radius': opt('CornerRadiusM', float)}, pos, neg))
    return zones, bool(edited)


def zone_side_per_point(zones, n):
    side = np.zeros(n)
    for z in zones:
        side[z['points']] = z['side']
    return side


def rear_depth(x, z, heading, edges, side):
    """For car positions and headings: nearest spline point, and how far inside that point's zone
    edge the rear axle is (m; negative = past the edge). NaN where the point has no zone."""
    from scipy.spatial import cKDTree
    edges = smooth_edges(edges)
    pos = edges[['PositiveEdgeX', 'PositiveEdgeZ']].to_numpy()
    neg = edges[['NegativeEdgeX', 'NegativeEdgeZ']].to_numpy()
    line = np.stack([pos[:, 0] - (pos[:, 0] - neg[:, 0]) * edges.PositiveSideM / (edges.PositiveSideM + edges.NegativeSideM),
                     pos[:, 1] - (pos[:, 1] - neg[:, 1]) * edges.PositiveSideM / (edges.PositiveSideM + edges.NegativeSideM)], 1)
    rx = x - REAR_AXLE_BEHIND_CENTRE_M * np.cos(heading)
    rz = z - REAR_AXLE_BEHIND_CENTRE_M * np.sin(heading)
    _, point = cKDTree(line).query(np.c_[x, z])
    edge = np.where((side[point] > 0)[:, None], pos[point], neg[point])
    inward = line[point] - edge
    inward /= np.linalg.norm(inward, axis=1)[:, None]
    depth = (rx - edge[:, 0]) * inward[:, 0] + (rz - edge[:, 1]) * inward[:, 1]
    return point, np.where(side[point] != 0, depth, np.nan)


def load_laps(path):
    """x, z, heading (radians, x toward z) and slip angle (deg) of a recorded run; plugin telemetry
    or the in-game recorder's CSV (whose heading is worked out from the path and the rear tires)."""
    head = pd.read_csv(path, nrows=1).columns
    if 'RealHeadingDeg' in head:
        d = pd.read_csv(path, usecols=['PosX', 'PosZ', 'RealHeadingDeg', 'RealSlipAngleDeg', 'SpeedKmh'])
        d = d[d.SpeedKmh > 25]
        return d.PosX.to_numpy(), d.PosZ.to_numpy(), np.radians(d.RealHeadingDeg.to_numpy()), d.RealSlipAngleDeg.abs().to_numpy()
    d = pd.read_csv(path, usecols=['X', 'Z', 'SpeedKMH', 'SlipAngle_RL', 'SlipAngle_RR']).iloc[::8]
    x, z = d.X.to_numpy(), d.Z.to_numpy()
    path_angle = np.arctan2(np.gradient(z), np.gradient(x))
    rear_slip = np.radians(0.5 * (d.SlipAngle_RL + d.SlipAngle_RR).to_numpy())
    # the rear tires' slip angle is the car's slip angle less a yaw-rate term: close enough to
    # point the body with. Sign: tried both ways below, the one that puts the rear outside wins.
    keep = (d.SpeedKMH > 25).to_numpy()
    return x[keep], z[keep], (path_angle[keep], rear_slip[keep]), np.abs(np.degrees(rear_slip[keep]))


def score(path, edges, zones):
    side = zone_side_per_point(zones, len(edges))
    x, z, heading, slip = load_laps(path)
    if isinstance(heading, tuple):
        tries = [rear_depth(x, z, heading[0] + s * heading[1], edges, side) for s in (1.0, -1.0)]
        point, depth = max(tries, key=lambda t: -np.nanmean(t[1]))
    else:
        point, depth = rear_depth(x, z, heading, edges, side)
    rows = []
    for zone in zones:
        here = np.isin(point, zone['points'])
        if here.sum() < 5:
            rows.append((np.nan, np.nan, np.nan))
            continue
        d = depth[here]
        filled = (d >= 0.0) & (d <= ZONE_DEPTH_M) & (slip[here] >= 20.0)
        rows.append((float(filled.mean()), float(np.median(d)), float((d < 0.0).mean())))
    return rows


def write_zone_edges(data, track, edges):
    """<track>_zone_edges.csv from the course edges and the players' drifting (player_lines.py), or no
    such file where there is none or it changes nothing (an older one is taken away: it would not fit a
    course built again)."""
    import player_lines
    path = tf.path(data, 'zone_edges', track)
    drift = player_lines.read(data, track, len(edges))
    table, cut = zone_edges(edges, drift)
    if os.path.islink(path) or os.path.exists(path):
        os.remove(path)
    if drift is None:
        return None
    if not (cut > MIN_CUT_M).any():
        print('players drift out to the course edges everywhere they were recorded: no zone edges written')
        return None
    table.to_csv(path, index=False)
    known = np.isfinite(drift.PositiveX.to_numpy(float))
    for k, name in enumerate(('left (positive)', 'right (negative)')):
        c = cut[:, k] > MIN_CUT_M
        if c.any():
            print(f'zone edge {name}: brought in at {c.sum()} points, most {cut[:, k].max():.1f} m '
                  f'(players recorded at {known.sum()} of {len(edges)} points)')
    print(f'written: {path}')
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tf.tracks_arg(ap)
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--score', action='append', default=[], metavar='CSV')
    ap.add_argument('--track', default=None, help='the track folder name (default: track_files.TRACK)')
    ap.add_argument('--replace', action='store_true', help='place zones again even over hand-drawn ones')
    args = ap.parse_args(argv)
    data = args.tracks
    track = args.track or tf.TRACK
    edges = smooth_edges(pd.read_csv(tf.path(data, 'course_edges', track)))
    out = tf.writable_path(data, 'course_zones', track)
    write_zone_edges(data, track, edges)
    zones, edited = read_zones(out, edges) if os.path.exists(out) else ([], False)
    if edited and not args.replace:
        write_zones(out, zones, edges, source='edited')      # ends follow a course built again
        print(f"kept the hand-drawn zones in {os.path.basename(out)} (--replace places them again)")
    else:
        zones = place_zones(edges)
        write_zones(out, zones, edges)
    lap = float(np.linalg.norm(np.diff(edges[['PositiveEdgeX', 'PositiveEdgeZ']].to_numpy(), axis=0), axis=1).sum())
    print(f"{len(zones)} zones, {sum(z['length'] for z in zones):.0f} m of a {lap:.0f} m outside edge; {ZONE_DEPTH_M:g} m deep")
    print("zone  kind           corner            edge                 points     length")
    for i, z in enumerate(zones, 1):
        corner = (f"{'left' if z['side'] < 0 else 'right'} {z['turned']:3.0f} deg, R {z['radius']:2.0f} m" if z.get('turned') is not None
                  else 'drawn by hand    ')
        print(f"{i:3d}   {z['kind']:13s}  {corner}   "
              f"{'right (negative)' if z['side'] < 0 else 'left (positive) '}   {z['first']:3d} - {z['last']:3d}   {z['length']:4.0f} m")
    print(f"written: {out}")
    scores = {os.path.splitext(os.path.basename(p))[0].replace('_', ' '): score(p, edges, zones) for p in args.score}
    for name, rows in scores.items():
        print(f"\n{name}: share of each zone's length with the rear axle in it, sliding; median distance of the rear "
              "axle inside the edge; share past the edge")
        for i, (fill, depth, past) in enumerate(rows, 1):
            print(f"  zone {i:2d}  filled {fill:5.0%}   rear {depth:5.1f} m inside the edge   past it {past:4.0%}")
        print(f"  line score, Formula Drift style (mean fill x 40): {40 * np.nanmean([r[0] for r in rows]):.1f} / 40")
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        pos = edges[['PositiveEdgeX', 'PositiveEdgeZ']].to_numpy()
        neg = edges[['NegativeEdgeX', 'NegativeEdgeZ']].to_numpy()
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.fill(np.r_[pos[:, 0], pos[0, 0], neg[0, 0], neg[::-1, 0]], np.r_[pos[:, 1], pos[0, 1], neg[0, 1], neg[::-1, 1]],
                color='#ecebe6', lw=0)
        for e in (pos, neg):
            ax.plot(np.r_[e[:, 0], e[0, 0]], np.r_[e[:, 1], e[0, 1]], color='#8a8983', lw=0.8)
        for i, z in enumerate(zones, 1):
            outer = (neg if z['side'] < 0 else pos)[z['points']]
            other = (pos if z['side'] < 0 else neg)[z['points']]
            inward = (other - outer) / np.linalg.norm(other - outer, axis=1)[:, None]
            inner = outer + ZONE_DEPTH_M * inward
            ax.fill(np.r_[outer[:, 0], inner[::-1, 0]], np.r_[outer[:, 1], inner[::-1, 1]], color='#eb6834',
                    alpha=0.85 if z['kind'] == 'outside zone' else 0.45, lw=0)
            label = outer[len(outer) // 2] - 5.0 * inward[len(outer) // 2]
            ax.text(label[0], label[1], f"{'OZ' if z['kind'] == 'outside zone' else 'TG'}{i}", ha='center', va='center',
                    fontsize=10, color='#3d3d3a')
        for path, colour, name in zip(args.score, ('#2a78d6', '#1baf7a', '#4a3aa7'), scores):
            x, z_, _, _ = load_laps(path)
            jump = np.r_[False, np.hypot(np.diff(x), np.diff(z_)) > 5.0]
            ax.plot(np.where(jump, np.nan, x), np.where(jump, np.nan, z_), color=colour, lw=1.0, alpha=0.8, label=name)
        mid = 0.5 * (pos + neg)
        for i in range(0, len(mid) - 10, 36):               # direction of travel, about every 60 m
            ax.annotate('', xy=mid[i + 9], xytext=mid[i], zorder=6,
                        arrowprops=dict(arrowstyle='-|>', color='#3d3d3a', lw=2.0, mutation_scale=22))
        ax.set_aspect('equal')
        if args.score:
            for handle in ax.legend(frameon=False, loc='upper left').get_lines():
                handle.set_linewidth(2.5)
        ax.set_title('Outside zones (solid) and touch-and-go areas (light), placed from the course shape; arrows = direction of travel',
                     loc='left')
        png = os.path.join(_HERE, 'course_zones.png' if track == tf.TRACK else f'course_zones_{track}.png')
        fig.savefig(png, dpi=110, bbox_inches='tight')
        print(f"written: {png}")


if __name__ == '__main__':
    main()
