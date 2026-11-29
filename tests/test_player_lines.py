"""player_lines.py: where players drift across the course, and build_zones.zone_edges / zone_line
bringing the zones' edges and the drift line in to it."""
import os
import sys

import numpy as np
import pandas as pd

import build_zones as bz
import player_lines as pl
import zone_line as zl

R = 40.0          # a round course: the AI line a circle of this radius, 1 m a point


def ring(inner=6.0, outer=10.0):
    """The course: the line on the circle, the positive edge `outer` m outside it, the negative one
    `inner` m inside."""
    n = int(round(2 * np.pi * R))
    a = np.arange(n) * 2 * np.pi / n
    c = np.c_[np.cos(a), np.sin(a)]
    pos, neg = c * (R + outer), c * (R - inner)
    edges = pd.DataFrame({'PointId': np.arange(n), 'PositiveSideM': outer, 'NegativeSideM': inner,
                          'PositiveEdgeX': pos[:, 0], 'PositiveEdgeZ': pos[:, 1],
                          'NegativeEdgeX': neg[:, 0], 'NegativeEdgeZ': neg[:, 1]})
    return c * R, edges


def recording(offsets, drivers, slip_deg=30.0, kmh=50.0, laps=8, hz=20, y=0.0):
    """An AI Car Monitor recording: each driver round the ring at their offset from the line (m, + =
    outwards), sliding at slip_deg (or gripping at 0)."""
    rows = []
    for car, (off, who) in enumerate(zip(offsets, drivers)):
        r = R + off
        w = kmh / 3.6 / r
        t = np.arange(0, laps * 2 * np.pi / w, 1 / hz)
        a = w * t
        p = np.c_[np.cos(a), np.sin(a)] * r
        travel = np.c_[-np.sin(a), np.cos(a)]
        s = np.radians(slip_deg)
        head = np.c_[travel[:, 0] * np.cos(s) - travel[:, 1] * np.sin(s), travel[:, 0] * np.sin(s) + travel[:, 1] * np.cos(s)]
        side = np.c_[-head[:, 1], head[:, 0]]
        d = {'ClientTimeMs': (t * 1000).round(), 'CarId': car, 'DriverName': who, 'X': p[:, 0], 'Y': y, 'Z': p[:, 1]}
        for name, f, l in (('FL', 1.3, 0.8), ('FR', 1.3, -0.8), ('RL', -1.3, 0.8), ('RR', -1.3, -0.8)):
            q = p + head * f + side * l
            d[f'Wheel{name}_X'], d[f'Wheel{name}_Z'] = q[:, 0], q[:, 1]
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def test_drifting_samples_only(tmp_path):
    rec = recording([2.0, 2.0], ['a', 'b'], slip_deg=30.0)
    x, y, z, who = pl.drifting_samples(rec)
    assert len(x) > 0.9 * len(rec) and set(who) == {'a', 'b'}
    grip = recording([2.0], ['a'], slip_deg=3.0)
    assert len(pl.drifting_samples(grip)[0]) == 0                 # not sliding: not a drift


def test_table_says_how_far_out_players_drift(tmp_path):
    xz, edges = ring()
    f = tmp_path / 'rec.csv'
    recording([-1.0, 0.0, 1.0, 2.0, 2.5], ['a', 'b', 'c', 'd', 'e']).to_csv(f, index=False)
    t = pl.build(edges, [str(f)], log=lambda *_: None)
    assert (t.Drivers == 5).all() and np.isfinite(t.PositiveX).all()
    out = np.hypot(t.PositiveX, t.PositiveZ) - R
    inn = np.hypot(t.NegativeX, t.NegativeZ) - R
    assert np.allclose(out, 2.5, atol=0.2) and np.allclose(inn, -1.0, atol=0.2)


def test_too_few_drivers_or_another_track_counts_for_nothing(tmp_path):
    xz, edges = ring()
    few = tmp_path / 'few.csv'
    recording([1.0, 2.0], ['a', 'b']).to_csv(few, index=False)
    assert not np.isfinite(pl.build(edges, [str(few)], log=lambda *_: None).PositiveX).any()
    high = tmp_path / 'high.csv'                     # same X/Z, 20 m higher: another track on the map
    recording([0.0, 1.0, 2.0], ['a', 'b', 'c'], y=20.0).to_csv(high, index=False)
    t = pl.build(edges, [str(high)], line_y=np.zeros(len(edges)), log=lambda *_: None)
    assert t.Samples.sum() == 0


def test_zone_edges_come_in_to_where_players_drift(tmp_path):
    xz, edges = ring(inner=6.0, outer=10.0)
    f = tmp_path / 'rec.csv'
    recording([-1.0, 0.0, 1.0, 2.0, 2.5], ['a', 'b', 'c', 'd', 'e']).to_csv(f, index=False)
    drift = pl.build(edges, [str(f)], log=lambda *_: None)
    table, cut = bz.zone_edges(edges, drift)
    # outside: p95 2.5 m + PLAYER_MARGIN_M 1 m; inside: p5 1 m + 1 m, held at PLAYER_MIN_SIDE_M (3 m)
    assert np.allclose(table.PositiveSideM, 2.5 + bz.PLAYER_MARGIN_M, atol=0.25)
    assert np.allclose(table.NegativeSideM, bz.PLAYER_MIN_SIDE_M, atol=0.05)
    r = np.hypot(table.PositiveEdgeX, table.PositiveEdgeZ)
    assert np.allclose(r, R + table.PositiveSideM, atol=0.05)     # moved across, on the same cross line


def test_zone_edges_never_go_out_and_ease_in_where_data_starts():
    xz, edges = ring(inner=6.0, outer=10.0)
    n = len(edges)
    drift = pd.DataFrame({c: np.nan for c in pl.COLUMNS}, index=range(n))
    drift['PointId'] = np.arange(n)
    have = np.arange(100, 180)
    a = have * 2 * np.pi / n
    drift.loc[have, 'PositiveX'], drift.loc[have, 'PositiveZ'] = np.cos(a) * (R + 3), np.sin(a) * (R + 3)
    drift.loc[have, 'NegativeX'], drift.loc[have, 'NegativeZ'] = np.cos(a) * (R - 20), np.sin(a) * (R - 20)
    table, cut = bz.zone_edges(edges, drift)
    assert np.allclose(table.PositiveSideM[140], 4.0, atol=0.05)
    assert np.allclose(table.PositiveSideM[:60], 10.0) and np.allclose(table.PositiveSideM[220:], 10.0)
    assert (table.PositiveSideM <= 10.0 + 1e-9).all() and np.allclose(table.NegativeSideM, 6.0)   # never out
    step = np.abs(np.diff(table.PositiveSideM))
    assert step.max() < bz.PLAYER_SLOPE * 1.2                    # eased in and out
    none, cut = bz.zone_edges(edges, None)
    assert np.allclose(none.PositiveSideM, 10.0) and not cut.any()


def test_drift_line_goes_to_the_zone_edge_and_keeps_off_the_course_edge():
    xz, edges = ring(inner=6.0, outer=10.0)
    zone = edges.copy()
    zone['PositiveSideM'] = 4.0
    c = xz / R
    zone['PositiveEdgeX'], zone['PositiveEdgeZ'] = c[:, 0] * (R + 4), c[:, 1] * (R + 4)
    zones = pd.DataFrame({'Side': [1], 'FirstPointId': [60], 'LastPointId': [120]})
    kw = dict(inside_m=3.0, ramp=4, smooth=2, max_slope=0, new_bend_m=0, bend_tight=0)
    to_course = zl.move_line(xz, edges, zones, **kw)
    to_zone = zl.move_line(xz, edges, zones, zone_edges=zone, **kw)
    r_course, r_zone = np.hypot(*to_course.T) - R, np.hypot(*to_zone.T) - R
    assert np.allclose(r_course[80:100], 7.0, atol=0.05)          # 3 m in from the course edge
    assert np.allclose(r_zone[80:100], 1.0, atol=0.05)            # 3 m in from the zone edge


def test_build_zones_writes_zone_edges_only_from_recordings(tmp_path, capsys):
    import track_files as tf
    xz, edges = ring(inner=6.0, outer=10.0)
    track = 'ring'
    os.makedirs(tf.folder(str(tmp_path), track))
    edges.to_csv(tf.path(str(tmp_path), 'course_edges', track), index=False)
    zone_path = tf.path(str(tmp_path), 'zone_edges', track)
    bz.main(['--tracks', str(tmp_path), '--track', track])
    assert not os.path.exists(zone_path)                          # no recordings: course edges
    rec = tmp_path / 'rec.csv'
    recording([-1.0, 0.0, 1.0, 2.0, 2.5], ['a', 'b', 'c', 'd', 'e']).to_csv(rec, index=False)
    pl.main(['--tracks', str(tmp_path), '--track', track, str(rec)])
    bz.main(['--tracks', str(tmp_path), '--track', track])
    zone = pd.read_csv(zone_path)
    assert np.allclose(zone.PositiveSideM, 3.5, atol=0.25)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'setup'))
    from gradientdrift_setup import zones as Z
    course = Z.load_course(str(tmp_path), track)               # setup paints and scores on the zone edges
    assert np.allclose(np.hypot(*course.pos.T), R + zone.PositiveSideM, atol=0.05)
    os.remove(tf.path(str(tmp_path), 'player_drift', track))
    bz.main(['--tracks', str(tmp_path), '--track', track])
    assert not os.path.exists(zone_path)                          # recordings gone: the old file goes


def test_bots_are_not_players():
    rec = recording([2.0, 2.0, 6.0], ['a', 'b', 'Traffic 16'])
    x, y, z, who = pl.drifting_samples(rec)
    assert set(who) == {'a', 'b'}


def test_corner_zones_cover_the_outside_of_every_corner(tmp_path):
    import corner_zones as cz
    import track_files as tf
    xz, edges = ring()                       # one long corner, driven clockwise so the + edge is on the left
    edges[['PositiveEdgeZ', 'NegativeEdgeZ']] *= -1
    zones = cz.corner_zones(edges)
    assert len(zones) == 1 and len(zones[0]['points']) > 0.9 * len(edges)
    side = 'Positive' if zones[0]['side'] > 0 else 'Negative'
    assert (np.hypot(edges[side + 'EdgeX'], edges[side + 'EdgeZ']) > R).all()     # on the corner's outside
    track = 'ring'
    os.makedirs(tf.folder(str(tmp_path), track))
    edges.to_csv(tf.path(str(tmp_path), 'course_edges', track), index=False)
    cz.main(['--tracks', str(tmp_path), '--track', track])
    z = pd.read_csv(tf.path(str(tmp_path), 'course_zones', track))
    assert list(z.Source) == ['training']
    cz.main(['--tracks', str(tmp_path), '--track', track, '--undo'])
    assert not os.path.exists(tf.path(str(tmp_path), 'course_zones', track))
