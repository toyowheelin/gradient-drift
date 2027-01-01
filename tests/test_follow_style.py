"""The follow reward's readings (drift_env.follow_state, follow_style.py) on made-up driving: the
numbers a person would measure, the same for the simulator's cars and a recording's, either way round a
bend, and none across a break in the following."""
import math

import numpy as np
import pytest

import drift_env as de
import follow_style as fo

RADIUS, SPEED = 30.0, 14.0


def circle(n, behind_s=0.0, inside=0.0, slip=0.5, left=True, brake=0.0):
    """One car sliding round a circle, as a (1, n, GH_COLS) run: behind_s seconds after the lead,
    inside metres in from its path, nose slip rad into the turn."""
    t = np.arange(n) * fo.TICK_S
    way = 1.0 if left else -1.0
    a = way * (t - behind_s) * SPEED / RADIUS
    r = RADIUS - inside
    g = np.zeros((1, n, de.GH_COLS))
    g[0, :, de.GH_T], g[0, :, de.GH_X], g[0, :, de.GH_Z] = t, r * np.cos(a), r * np.sin(a)
    g[0, :, de.GH_SLIP] = way * slip
    g[0, :, de.GH_HEADING] = a + way * (math.pi / 2 + slip)
    g[0, :, de.GH_SPEED], g[0, :, de.GH_BRAKE] = SPEED, brake
    return g


def follow(f, lead):
    out = np.zeros((f.shape[1], de.N_FOLLOW))
    fo._follow_run(f, lead, out)
    return out


@pytest.mark.parametrize('left', [True, False])
def test_numbers_are_what_was_driven(left):
    lead = circle(200, left=left)
    f = follow(circle(200, behind_s=0.5, inside=0.6, slip=0.5 - math.radians(5.0), left=left, brake=0.3), lead)[100]
    assert f[0] == 1.0
    assert f[2] == pytest.approx(0.6, abs=0.1)
    assert f[3] == pytest.approx(-5.0, abs=0.2)
    assert f[4] == pytest.approx(0.3)
    # about 6.9 m between centres; a corner reaches 2.37 m from its own, a side 0.875 m
    assert 6.9 - 2 * 2.37 < f[1] < 6.9 - 2 * 0.875


def test_gap_is_between_bodies():
    nose_to_tail = de._box_gap(0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 2.2, 0.875)
    door_to_door = de._box_gap(0.0, 0.0, 0.0, 0.0, 2.0, math.pi, 2.2, 0.875)
    assert nose_to_tail == pytest.approx(1.6) and door_to_door == pytest.approx(0.25)
    assert de._box_gap(0.0, 0.0, 0.0, 4.0, 0.5, 0.4, 2.2, 0.875) == 0.0
    # two bodies crossed like an X touch though neither has a corner inside the other
    assert de._box_gap(0.0, 0.0, 0.0, 0.0, 0.0, math.pi / 2, 2.2, 0.875) == 0.0


def test_not_following():
    lead = circle(200)
    assert not follow(circle(200, behind_s=-0.5), lead)[100:, 0].any(), 'ahead of the lead'
    assert not follow(circle(200, behind_s=0.5, inside=4.0), lead)[100:, 0].any(), 'on another line'
    assert not follow(circle(200, behind_s=1.5), lead)[100:, 0].any(), 'too far back'


def test_readings_need_unbroken_following():
    f = np.ones((60, de.N_FOLLOW))
    f[:, 1] = np.arange(60)
    f[30, 0] = 0.0
    x = fo.readings(f)
    assert len(x) == 30 - fo.SPAN + 1 + 29 - fo.SPAN + 1
    # the first reading ends at tick SPAN - 1; each frame is the mean of its AVERAGE_TICKS
    newest = fo.SPAN - 1 - (fo.AVERAGE_TICKS - 1) / 2
    assert list(x[0, ::fo.N_FEATURES]) == [newest - k * fo.FRAME_TICKS for k in range(fo.FRAMES)]


def test_simulator_reads_its_cars(tracks_dir, course_names):
    """A lead that drives the chaser's own recorded run half a second ahead: the gap is real, and the
    car is on its line at its angle."""
    from dataclasses import replace
    import conftest
    import fast_sim as fs
    import record_ghosts as rg
    from policy import Policy
    pol = Policy.load_json(conftest.SHIPPED_POLICY)
    w = fs.load_world(tracks_dir, track=course_names[0])
    w.pace_ref = de.course_pace_reference(tracks_dir, course_names[0], w)
    w.ghosts = rg.record(w, pol, 16, 900, 100, 0.9, 1.0, seed=1)
    cfg, rw = de.server_run_configs(pol.meta, ticks=801, pace=1.0, skill=1.0)
    env = de.DriftVecEnv(w, n_envs=8, env_config=replace(cfg, chase_share=1.0, follow=True), reward_config=rw, seed=2)
    obs = env.reset()
    on = []
    for _ in range(800):
        obs, *_ = env.step(np.asarray(pol(obs)))
        f = env.follow
        assert np.isfinite(f).all()
        assert not (f[:, 0] * (env.counters[:, de.C_GHOST] < 0.5)).any(), 'following a lead that is not there'
        on.append(f[f[:, 0] > 0.5])
    on = np.concatenate(on)
    assert len(on) > 200
    assert on[:, 1].max() <= de.FOLLOW_MAX_GAP_M and np.abs(on[:, 2]).max() <= de.FOLLOW_MAX_SIDE_M + 0.1
