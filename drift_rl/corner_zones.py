"""
corner_zones.py - zones along the outside of every corner, for training only.

build_zones.py places Formula Drift-style zones over part of each corner (where along it depends on how
far the corner turns). A bot paid for those learns where our rules put them. For a test of where a
drifter goes on its own (train_ppo_gpu.py --blind-input cross_track_error/15, with the zone pay on:
--reward zone_bonus_per_m=...), this pays for the rear near the outside edge of the whole of every
corner (build_zones.find_corners: the centreline turning tighter than CORNER_RADIUS_M one way, at least
MIN_TURN_DEG of it), so the pay says "use the outside" without saying where along the corner.

Writes <track>_course_zones.csv in place (the zones there kept beside it as .before_corner_zones, put
back with --undo). Run it on a copy of the track files: setup and the servers must not get these.

    python corner_zones.py --tracks <copy of tracks> --track spiritpeaksraceway --track house_of_rwd
    python corner_zones.py --tracks <copy of tracks> --all          # every track folder there
    python corner_zones.py --tracks <copy of tracks> --all --undo
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import build_zones as bz  # noqa: E402
import track_files as tf  # noqa: E402

BACKUP = '.before_corner_zones'
MIN_TURN_DEG = 20.0


def corner_zones(edges, min_turn_deg=MIN_TURN_DEG):
    """One outside zone over the whole of every corner turning min_turn_deg or more (zone dicts, as
    build_zones.write_zones takes them)."""
    edges = bz.smooth_edges(edges)
    pos, neg = bz.edge_arrays(edges)
    n = len(pos)
    corners, _ = bz.find_corners(0.5 * (pos + neg))
    zones = []
    for number, (first, last, direction, turned, radius) in enumerate(corners, 1):
        if turned < min_turn_deg:
            continue
        pts = np.arange(first, first + ((last - first) % n) + 1) % n
        edge = neg if direction > 0 else pos
        zones.append({'corner': number, 'kind': 'outside zone', 'side': -direction, 'first': int(pts[0]),
                      'last': int(pts[-1]), 'turned': turned, 'radius': radius, 'points': pts,
                      'length': float(np.linalg.norm(np.diff(edge[pts], axis=0), axis=1).sum())})
    return zones


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tf.tracks_arg(ap)
    ap.add_argument('--track', action='append', default=[])
    ap.add_argument('--all', action='store_true', help='every track folder in --tracks')
    ap.add_argument('--min-turn', type=float, default=MIN_TURN_DEG, help='degrees a corner must turn to get a zone')
    ap.add_argument('--undo', action='store_true', help='put the zones there before back')
    args = ap.parse_args(argv)
    tracks = list(args.track)
    if args.all:
        tracks += sorted(t for t in os.listdir(args.tracks)
                         if os.path.exists(tf.path(args.tracks, 'course_edges', t)) and t not in tracks)
    if not tracks:
        sys.exit('name a --track or give --all')
    for track in tracks:
        path = tf.path(args.tracks, 'course_zones', track)
        if args.undo:
            if os.path.exists(path + BACKUP):
                os.replace(path + BACKUP, path)
                print(f'{track}: zones put back')
            elif os.path.exists(path + '.none' + BACKUP):
                os.remove(path)
                os.remove(path + '.none' + BACKUP)
                print(f'{track}: no zones again')
            continue
        if not os.path.exists(path + BACKUP) and not os.path.exists(path + '.none' + BACKUP):
            if os.path.exists(path):
                os.replace(path, path + BACKUP)
            else:
                open(path + '.none' + BACKUP, 'w').close()
        edges = pd.read_csv(tf.path(args.tracks, 'course_edges', track))
        zones = corner_zones(edges, args.min_turn)
        if os.path.islink(path):
            os.remove(path)
        bz.write_zones(path, zones, bz.smooth_edges(edges), source='training')
        n = len(edges)
        covered = sum(len(z['points']) for z in zones)
        print(f'{track}: {len(zones)} corner zones over {covered} of {n} points ({covered / n:.0%})')


if __name__ == '__main__':
    main()
