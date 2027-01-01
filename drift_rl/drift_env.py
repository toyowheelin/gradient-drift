"""
drift_env.py - the reinforcement-learning environment around fast_sim.py.

WHAT THE POLICY CONTROLS (three numbers, evaluated once per server tick):
    action[0]  the steering angle, as a fraction of full lock (the policy file's MaxSteerAngleDeg)
    action[1]  the target speed, as a fraction of the car's MaxSpeed (-1 stop, +1 MaxSpeed), or,
               with EnableRearFrictionCircle, a pedal: thrust above zero, brakes below
    action[2]  the brake WITH the throttle, [0, 1]: left-foot braking on the front
               axle (fast_sim.step_post); EnableRearFrictionCircle only. Older policies have two.
    The wrong-way recovery, wall push-out and the corrections to the nearest spline point keep
    running underneath, as in the plugin.

WHAT IT SEES (54 numbers; older policies read the first 46 or 52 - see OBS_NAMES and build_obs; each is a value the plugin has in hand
where its policy hook sits).

WHAT IT IS REWARDED FOR: see RewardConfig - progress along the spline paid more while the car
is sideways, the drift line (outside zones), linked drifts, and costs for walls, leaving the
course, the recovery net, a sawing wheel, front tires off the car's path and a tail on the wrong
side of a long corner.

DriftVecEnv steps N cars together in one compiled loop; train_ppo_gpu.py uses it (or gpu_env.py,
the same code compiled for the GPU).
"""
import math
import os
from dataclasses import dataclass, asdict, replace, field

import numpy as np
from numba import prange

import sim_target

# CPU normally. When this file is loaded as the GPU variant (sim_target.load_variant), `njit`
# compiles CUDA device functions and `fs` is the GPU variant of fast_sim - same source, see
# sim_target.py.
_TARGET, njit = sim_target.get_njit(globals())
fs = sim_target.load_variant('fast_sim', _TARGET)
if _TARGET == 'cpu':
    # numba's on-disk cache only notices edits to THIS file; the compiled loops below also
    # contain fast_sim's code, so throw the cache away whenever fast_sim.py is newer than it.
    sim_target.drop_stale_cache(__file__, [fs.__file__, sim_target.__file__])
from fast_sim import (S_X, S_Y, S_Z, S_HEADING, S_YAW, S_LATV, S_OWN_SPEED, S_MAX_SPEED, S_RAY0,
                      S_FAN_CENTER, S_PIN0, S_SPIN_RECOVERING, S_LAST_STEER, S_LAST_FSAT,
                      S_LAST_RSAT, S_CORR_ANGLE, S_PREV_NEAREST, S_ARC, S_PINSURF0,
                      M_NEAREST, M_CORR_ANGLE, M_CTE, M_FIRST, M_DT, M_RADIUS, N_RAYS, N_PINS, STATE_SIZE, MID_SIZE, DIAG_SIZE,
                      D_ProgressM, D_RealSlipAngleRad, D_CollisionPushOutM, D_MinWallDistanceM,
                      D_SurfaceUnderCar, D_UncontrolledSpinRecovering, D_SpeedKmh,
                      D_CrossTrackErrorM, D_SteerSaturated, SURF_ROAD, SURF_NONE, SURF_WALL)

LOOKAHEAD_M = (5.0, 15.0, 30.0, 50.0, 80.0)
# Room to the course's edges (build_course.py: tire stacks, walls or the paving's edge), either side,
# at the car and at two of the look-ahead points: where the road ends, which no sensor sees on a
# grass-edged road (the fan rays are level and pass over grass). The car's own offset from the
# line is carried ahead unchanged. 0 m is the car's nearest point; the others are LOOKAHEAD_M[1:3].
EDGE_AHEAD_M = (0.0, 15.0, 30.0)
EDGE_ROOM_MAX_M = 20.0
N_LOOK = len(LOOKAHEAD_M)
MIN_RADIUS_WINDOW_M = 40.0

OBS_NAMES = (
    ['own_speed/25', 'lateral_velocity/10', 'yaw_rate/2', 'body_slip/(pi/2)', 'angle_diff/pi',
     'cross_track_error/15', '20/radius']
    + [f'spline_turn_ahead_{int(d)}m/pi' for d in LOOKAHEAD_M]
    + ['max_speed/25']
    + [f'fan_ray_{i}/60' for i in range(N_RAYS)]
    + ['fan_center_minus_heading/pi']
    + [f'pin_{i}/12' for i in range(N_PINS)]
    + ['gap_correction/0.5', 'pin_correction/0.35', 'prev_action_steer', 'prev_action_speed',
       'dt/0.1', 'spin_recovering', 'last_steer/max_steer', 'last_front_saturation',
       'last_rear_saturation', '20/min_radius_next_40m', 'first_tick']
    + [f'course_room_{side}_{int(d)}m/10' for d in EDGE_AHEAD_M for side in ('pos', 'neg')]
    + ['pace_fraction', 'prev_action_brake', 'pace_over']
    + ['car_mass', 'car_inertia', 'car_wheelbase', 'car_front_weight', 'car_steer_lock', 'car_rear_grip',
       'car_grip_balance', 'car_rear_peak_slip', 'car_power_50kmh', 'car_power_90kmh', 'car_cg_height']
    + ['skill']
    + ['lead_present', 'lead_gap/20', 'lead_gap_s', 'lead_fwd/20', 'lead_left/20', 'lead_closing/10',
       'lead_rel_heading/pi', 'lead_slip/(pi/2)', 'lead_yaw/2', 'lead_line/5', 'lead_line_here/5',
       'lead_slip_here/(pi/2)', 'chase_gap']
    + ['lead_plan'] + [f'lead_{n}_{h:g}s' for h in (0.5, 1.0, 2.0) for n in ('gap/20', 'line/5', 'slip/(pi/2)')]
    + ['lead_steer/(pi/4)', 'lead_pedal', 'lead_brake', 'lead_accel/5']
    + ['style_angle', 'style_swing', 'style_commit', 'style_smooth']
)
def mirror_obs_map():
    """(perm, sign) with obs_mirrored = obs[perm] * sign: the same moment seen left-right mirrored (the
    course, the car and the lead reflected across the car's own axis). Steering, slip, yaw rate, line
    offsets and turn angles change sign; the fan rays, the side pins and the course room left and
    right swap. Used by train_ppo_gpu.py --mirror (Yu, Turk and Liu 2018; Mittal et al. 2024)."""
    n = len(OBS_NAMES)
    perm = np.arange(n)
    sign = np.ones(n)
    idx = {name: i for i, name in enumerate(OBS_NAMES)}
    flip = ['lateral_velocity/10', 'yaw_rate/2', 'body_slip/(pi/2)', 'angle_diff/pi', 'cross_track_error/15',
            'fan_center_minus_heading/pi', 'prev_action_steer', 'last_steer/max_steer',
            'lead_left/20', 'lead_rel_heading/pi', 'lead_slip/(pi/2)', 'lead_yaw/2', 'lead_line/5',
            'lead_line_here/5', 'lead_slip_here/(pi/2)', 'lead_steer/(pi/4)']
    flip += [f'spline_turn_ahead_{int(d)}m/pi' for d in LOOKAHEAD_M]
    flip += [f'lead_{nm}_{h:g}s' for h in (0.5, 1.0, 2.0) for nm in ('line/5', 'slip/(pi/2)')]
    for name in flip:
        sign[idx[name]] = -1.0
    swaps = [(f'fan_ray_{i}/60', f'fan_ray_{N_RAYS - 1 - i}/60') for i in range(N_RAYS // 2)]
    swaps += [(f'pin_{i}/12', f'pin_{N_PINS - 1 - i}/12') for i in range(N_PINS // 2)]
    swaps += [(f'course_room_pos_{int(d)}m/10', f'course_room_neg_{int(d)}m/10') for d in EDGE_AHEAD_M]
    for a, b in swaps:
        perm[idx[a]], perm[idx[b]] = idx[b], idx[a]
    return perm, sign


OBS_SIZE_V1 = 46                 # policies from before the course-room inputs read only the first 46
OBS_SIZE_V2 = 52                 # ... and from before the pace and brake inputs, the first 52
OBS_SIZE_V3 = 54                 # ... and from before the pace error input, the first 54
OBS_SIZE_V4 = 55                 # ... and from before the car inputs, the first 55
OBS_SIZE_V5 = 67                 # ... and from before the chase inputs, the first 67
OBS_SIZE_V6 = 80                 # ... and from before the lead's path ahead, the first 80
OBS_SIZE_V7 = 90                 # ... and from before the lead's controls, the first 90
OBS_SIZE_V8 = 94                 # ... and from before the style dials, the first 94
OBS_SIZE = len(OBS_NAMES)
# The car (car_inputs()): what tells one car from another, each scaled to sit near 0 for a typical
# drift car, from the same numbers the vehicle model drives with - so the plugin works them out
# the same way from the car's files.
CAR_OBS_SLOT = OBS_SIZE_V4
N_CAR_OBS = 11
SKILL_OBS_SLOT = CAR_OBS_SLOT + N_CAR_OBS
# The car ahead in a tandem (chase episodes, EnvConfig.chase_share): a ghost leader, a recorded run
# (record_ghosts.py) replayed ahead of the car, seen as the plugin would see a player's car - only
# its position, heading and speed, a little late (CHASE_DELAY_S) - and all zero with no lead. The gap
# is along the line, the lead's tail to this car's nose; "line" is the lead's offset from the AI
# line less this car's, now and where the lead passed the spot this car is at ("here"), with its
# slip angle there. chase_gap (0 - 1) is how close it is asked to run (CHASE_GAP_M).
CHASE_OBS_SLOT = OBS_SIZE_V5
N_CHASE_OBS = 13
# The lead's path ahead (after GT Sophy's look-ahead in time, Wurman et al. 2022, and the TRI / Stanford
# tandem cars sharing planned paths, 2024): lead_plan is 1 when the lead is a bot that hands over its
# plan (CHASE_PLAN_SHARE), and for each of CHASE_PATH_AHEAD_S the lead's gap, line offset less this
# car's and slip angle that far ahead. With a plan they are the lead's own; without (a player) they
# are predicted the standard simple way: it keeps its speed along the line, its offset and its slip,
# from the late state the plugin has.
PLAN_OBS_SLOT = CHASE_OBS_SLOT + N_CHASE_OBS
CHASE_PATH_AHEAD_S = (0.5, 1.0, 2.0)
N_PLAN_OBS = 1 + 3 * len(CHASE_PATH_AHEAD_S)
# The lead's controls and acceleration, as late as the rest of it (all 0 with no lead): its steering
# angle, pedal and brake (a player's car status carries them to the server) and its acceleration
# along the line. Cooperative adaptive cruise control holds short gaps safely because the follower is
# told the lead's acceleration, not only where it is (Ploeg et al., "Design and experimental
# evaluation of cooperative adaptive cruise control", ITSC 2011; Milanes and Shladover, Transportation
# Research C 2014), and GT Sophy's opponent inputs carried their steering (Sony AI, "Don't Cross
# That Line"): a lead's lift or steer is the first sign it will slow or change direction.
LEAD_CTRL_OBS_SLOT = PLAN_OBS_SLOT + N_PLAN_OBS
N_LEAD_CTRL_OBS = 4
# THE STYLE DIALS (fast_sim S_STYLE0.., -1 .. 1 each, 0 = the policy's own style): how this bot
# drives, drawn per episode in training (EnvConfig.style_share) and set per bot by the plugin
# (BotStyles). Picked from the players' style catalogue (2026-11-12): the habits that are stable per
# driver and where the shipped bots sit outside every recorded player. Each moves what the reward
# asks for, not the car:
#  * angle: the drift angle that counts as full drift is scaled by 1 + STYLE_ANGLE_SHARE x dial
#    (the 25 - 45 deg band becomes 35 - 63 deg at +1, 15 - 27 deg at -1; 0.2 in styles1 moved the bots 3 - 4 deg, 0.4 in styles2 about 7);
#  * swing: a tilt on the drift pay by how tight the line is here (c = +1 at a 20 m radius or
#    tighter, 0 at 40 m, -1 on a straight): while sliding, STYLE_SWING_PAY x dial x c x the drift
#    angle's distance from STYLE_SWING_MID (in STYLE_SWING_SPAN steps, capped at 1) of the drift pay
#    per metre. + = deeper at the apex and shallower between corners, the way players let the angle
#    swing through a corner; - = one angle throughout. (styles1/2 scaled the full-drift band by the
#    dial instead, and nothing changed: the bots sit mid-band at 30 - 37 deg, where a band moved by
#    under 20% still pays them in full, so there was no slope to follow.)
#  * commit: the asked speed is raised by STYLE_COMMIT_SHARE x dial where the line tightens ahead
#    (entering a corner): + = carries more speed in, - = settles the car early;
#  * smooth: not a reward but a filter on the steering, as the plugin applies it: at dial d > 0 the
#    steering applied is last tick's + (1 - STYLE_SMOOTH_FILTER x d) of the way to the one asked
#    (dial 0 and below: as asked). combo_all2's steering change reverses on 73 - 77% of ticks, a
#    zigzag that does nothing for the drive: filtered at 0.65 its jitter (style report) falls from
#    3.1 to 2.0 deg on Drift Playground and 3.4 to 2.1 on Klutch with the same slide, slip,
#    off-course and wall contacts (2026-11-19). Three rewards for calm steering (styles1 - 4) moved
#    it by 0.1 deg at most: the zigzag costs the policy almost nothing either way.
STYLE_OBS_SLOT = LEAD_CTRL_OBS_SLOT + N_LEAD_CTRL_OBS
N_STYLE_OBS = 4
STYLE_ANGLE_SHARE = 0.4
STYLE_SWING_PAY = 1.0
STYLE_SWING_MID = 35.0
STYLE_SWING_SPAN = 15.0
STYLE_COMMIT_SHARE = 0.16
STYLE_SMOOTH_FILTER = 0.65
LEAD_ACCEL_TICKS = 5            # samples the lead's acceleration is measured over
IDM_LEAD_ACCEL_GAIN = 1.0       # the lead's acceleration added to the IDM's (CACC feedforward)
CHASE_GAP_M = (0.5, 6.0)         # the asked gap, bumper to bumper, at chase_gap 0 and 1
CHASE_DELAY_S = (0.04, 0.2)      # how old the lead's state is, drawn per episode (18 Hz updates, ping)
CHASE_START_M = (2.0, 15.0)      # where the lead pulls in, ahead of the car's nose
CHASE_JOIN_S = (1.0, 4.0)        # when it does, into the episode: the car is already driving, as a
                                 # bot is when a player pulls in front of it
CHASE_LOST_M = -5.0              # a lead this far behind has been passed: dropped for the episode
CHASE_CONTACT_LOST_S = 1.0       # chase_contact_ends 0: a touch this long is a crash and loses the lead
CHASE_HISTORY = 400              # ticks of the lead's past searched for where it passed a spot
# While chasing, the pace asked (the pace input and the pay for driving it) comes from the
# Intelligent Driver Model (Treiber, Hennecke, Helbing 2000; https://traffic-simulation.de/info/info_IDM.html),
# the standard car-following law of traffic simulation, in its cooperative form (CACC): the lead's
# speed is the one it will have over the next CHASE_PREVIEW_S, known when the lead is a bot that hands
# over its plan (as the TRI / Stanford autonomous tandem cars shared planned paths, 2024) and taken as
# its present speed otherwise (a player). IDM's acceleration
#   a = IDM_ACCEL * (1 - (v / v0)^4 - (s* / s)^2),  s* = ask + v * chase_time_gap_s + v * dv / (2 sqrt(IDM_ACCEL * IDM_BRAKE))
# (s the gap, v this car's speed along the line, v0 its top pace's speed, dv the closing speed) is
# turned into a speed chase_response_s ahead - about how long the policy takes to answer its pace - and
# that into the pace, held inside the pace range (its top raised by chase_pace_max), so a lead too slow to drift at the bottom of it is
# caught and passed. The plugin is to ask the same.
# The time gaps, the response time and the top of the chase pace are EnvConfig settings
# (chase_time_gap_s, ...; the plugin's ChaseTimeGapSeconds, ChaseResponseSeconds, ChasePaceMaxPercent).
IDM_ACCEL = 4.0            # m/s^2
IDM_BRAKE = 3.0            # m/s^2, a drift car scrubs speed with angle and the front brake
IDM_FREE_SPEED = 1.5        # v0 as a share of the top pace's speed: the pace range caps the speed, so IDM's
                           # free-road easing must not hold the car back while it catches up
CHASE_PREVIEW_S = 1.0
CHASE_PLAN_SHARE = 0.5     # chase episodes whose lead hands over its plan (a bot), the rest a player
CHASE_LEAD_SPEED_TICKS = 10
# The gap is between the two cars' outlines (CAR_FRONT_M, CAR_REAR_M, CAR_HALF_WIDTH_M; the owner,
# 2026-10-23: gaps and contact between outlines, not centres), signed by which car is further along
# the line: door to door, a chaser alongside the lead's rear half and half a metre off its door is
# 0.5 m behind it. The lead's path ahead (PLAN_OBS_SLOT) stays a gap along the line.
# Breathing gap (the TRI / Stanford autonomous tandem, 2024: the chase car drops back through the
# lead's transitions and closes up again mid-drift): the gap paid for opens by CHASE_BREATHE_M from
# CHASE_BREATHE_BEFORE_S before the lead changes direction until CHASE_BREATHE_AFTER_S after it,
# easing in and out over CHASE_BREATHE_EASE_S. The pace (IDM) aims at it when the lead hands over
# its plan; with a player ahead only the reward knows, and the course shows where transitions come.
CHASE_BREATHE_M = 2.5
CHASE_BREATHE_BEFORE_S = 0.7
CHASE_BREATHE_AFTER_S = 0.3
CHASE_BREATHE_EASE_S = 0.5
CHASE_TRANSITION_DEG = 10.0      # the lead's slip angle that counts as sliding one way or the other
# The chaser sits a little inside the lead's line (the owner, 2026-10-24: or it may go off track in
# the turns): the line pay is measured from CHASE_INSIDE_M inside the lead's offset where the course
# turns tighter than CHASE_INSIDE_RADIUS_M.
CHASE_INSIDE_M = 0.5
CHASE_SLOT_FADE_M = 3.0          # RewardConfig.chase_slot_m: the asked gap over which the slot moves onto the lead's line
CHASE_SLOT_SIGMA_M = 2.0         # ... and the slot's pay, exp(-(distance / this)^2)
CHASE_INSIDE_RADIUS_M = 150.0
# Scenario starts (GT Sophy, Wurman et al., Nature 2022, trained on races started in the situations
# that were rare and hard): of the chase episodes, by CHASE_SCENARIOS, a plain start (CHASE_START_M
# ahead), a catch-up (CHASE_CATCHUP_M ahead), alongside into a transition (the lead's centre
# CHASE_ALONGSIDE_M ahead of this car's, door to door, its next direction change
# CHASE_ALONGSIDE_TRANSITION_S away; a plain start when the bodies would touch) and a lead mistake
# (a plain start, then CHASE_MISTAKE_AFTER_S after the lead pulls in its clock runs at
# CHASE_MISTAKE_RATE for CHASE_MISTAKE_S: it bogs down along its path, unannounced in its plan).
CHASE_SCENARIOS = (0.55, 0.15, 0.15, 0.15)
CHASE_CATCHUP_M = (30.0, 70.0)
CHASE_ALONGSIDE_M = (0.5, 2.5)
CHASE_ALONGSIDE_TRANSITION_S = (0.5, 1.5)
CHASE_MISTAKE_AFTER_S = (2.0, 10.0)
CHASE_MISTAKE_S = (1.0, 2.0)
CHASE_MISTAKE_RATE = 0.6
# The privileged critic (asymmetric actor-critic: Pinto et al., "Asymmetric Actor Critic for
# Image-Based Robot Learning", RSS 2018; GT Sophy's critic saw more than its policy too): with
# EnvConfig.privileged the environment also returns, per car, what the simulator knows and the
# policy does not - the lead now with no delay, the gap paid for (breathing), and the lead's true
# path ahead including a mistake to come. Only the value network reads it, so the policy and the
# plugin are unchanged.
PRIV_NAMES = (['lead_present', 'gap/20', 'gap_minus_target/5', 'breathe', 'lead_speed/25', 'lead_slip/(pi/2)',
               'lead_line/5']
              + [f'lead_{n}_{h:g}s' for h in (0.5, 1.0, 2.0) for n in ('gap/20', 'line/5', 'slip/(pi/2)')]
              + ['mistake'])
N_PRIV = len(PRIV_NAMES)
# How a car follows the one ahead (EnvConfig.follow; follow_style.py, the trainer's --follow), worked
# out by the same code for the simulator's cars and for recorded drivers: following (1 / 0), the gap
# between the bodies (m), how far this car is to the inside of where the lead drove (m), its slip angle
# less the lead's at that spot (deg; - = less angle) and its brake. Following = within FOLLOW_MAX_GAP_M
# of a lead ahead, within FOLLOW_MAX_SIDE_M of its path of the last FOLLOW_LOOK_S, both moving at
# FOLLOW_MIN_MS or more. Bodies are FOLLOW_HALF_LENGTH_M x FOLLOW_HALF_WIDTH_M about each car's position:
# a usual drift car's, on both sides of the comparison (the contact test's outline is a little shorter).
FOLLOW_NAMES = ['following', 'gap_m', 'inside_m', 'angle_less_lead_deg', 'brake']
N_FOLLOW = len(FOLLOW_NAMES)
FOLLOW_MAX_GAP_M = 10.0
FOLLOW_MAX_SIDE_M = 3.0
FOLLOW_LOOK_S = 3.0
FOLLOW_MIN_MS = 7.0
FOLLOW_HALF_LENGTH_M = 2.2
FOLLOW_HALF_WIDTH_M = 0.875
# ghost columns (record_ghosts.py)
GH_T, GH_X, GH_Z, GH_HEADING, GH_SLIP, GH_YAW, GH_SPEED, GH_ARC, GH_CTE, GH_STEER, GH_PEDAL, GH_BRAKE = range(12)
GH_COLS = 12        # ghosts recorded before the controls (9 columns) read them as 0
# The skill input (fast_sim P_SKILL, 0 - 1, drawn per episode like the pace): how good a driver to
# be. From what decides drift-day run groups and what coaches and judges pick out (README, "A
# skill setting"), the range runs from a driver who is allowed out with others - holds a drift,
# rarely spins - up to the best this policy can do. Below 1, by the share d = 1 - skill:
#  * its hands are worse: smooth noise on the steering and pedal (SKILL_STEER_NOISE and
#    SKILL_PEDAL_NOISE x d) and a slower reaction (the action applied is the one asked
#    SKILL_DELAY_TICKS x d ticks earlier), so it is late into slides and over-corrects;
#  * it is asked for less: the angle that counts as full drift falls by SKILL_ANGLE x d, linking
#    pays SKILL_CHAIN x d less (straightening up between corners is fine), the outside zones pay
#    nothing at skill 0 (a mid-track line), and busy steering costs SKILL_STEER x d less.
#  * not relaxed: leaving the course, walls, markers, spins and weaving cost the same at every
#    level - a bot that loses it among people would not be let out with them.
SKILL_STEER_NOISE = 0.10
SKILL_PEDAL_NOISE = 0.20
SKILL_NOISE_KEEP = 0.9          # per tick: the noise wanders, it does not jitter
SKILL_DELAY_TICKS = 1.5         # x d, rounded: 1 tick (about 55 ms) below skill 0.67, 2 at skill 0
SKILL_ANGLE = 0.3
SKILL_CHAIN = 0.7
SKILL_STEER = 0.6
# The pace this car is asked to drive (fast_sim.S_PACE), as a fraction of what the course allows:
# of its reference speed profile (course_pace_reference(): pace_model's speed at each point, a
# little faster than a quick human), so "0.9" means the same on a tight course as on a fast one and the plugin needs
# no number per track. gen4 read km/h / 50 here instead ("pace_kmh_range").
PACE_OBS_SLOT = OBS_SIZE_V2
# How much faster than asked the car has been driving lately: its speed along the line over the
# speed asked of it (pace x the reference speed at each point it passed), both averaged over about
# RewardConfig.pace_average_s, minus 1; 0 with no pace. The reward's measure, shown to the policy:
# without it the network sees "0.85" and its own speed but not what 0.85 is here.
PACE_OVER_SLOT = OBS_SIZE_V3
PACE_OVER_CLIP = 1.0
# Where a new input's normalisation starts when a policy without it is widened to read it
# (train_ppo_gpu.py; frozen for the run). Others start at mean 0.6, std 0.5.
NEW_INPUT_NORM = {'pace_fraction': (0.88, 0.1), 'pace/50': (1.0, 0.12), 'prev_action_brake': (0.0, 0.3),
                  'pace_over': (0.0, 0.15),
                  **{name: (0.0, 0.3) for name in OBS_NAMES[OBS_SIZE_V4:SKILL_OBS_SLOT]},
                  'skill': (0.6, 0.3),
                  **{name: (0.0, 0.5) for name in OBS_NAMES[CHASE_OBS_SLOT:CHASE_OBS_SLOT + N_CHASE_OBS - 1]},
                  'chase_gap': (0.5, 0.3),
                  **{name: (0.0, 0.5) for name in OBS_NAMES[PLAN_OBS_SLOT:PLAN_OBS_SLOT + N_PLAN_OBS]},
                  **{name: (0.0, 0.5) for name in OBS_NAMES[LEAD_CTRL_OBS_SLOT:LEAD_CTRL_OBS_SLOT + N_LEAD_CTRL_OBS]},
                  **{name: (0.0, 0.5) for name in OBS_NAMES[STYLE_OBS_SLOT:STYLE_OBS_SLOT + N_STYLE_OBS]}}
# steer, speed (pedal), and brake WITH the throttle (fast_sim.step_post): the third is used as
# max(0, output), so an output at or below zero is no brake at all
ACT_SIZE = 3

# per-episode statistics columns
(E_RETURN, E_LENGTH, E_PROGRESS, E_ABS_SLIP_DEG, E_DRIFT_TICKS, E_PUSHOUT_TICKS, E_PUSHOUT_M,
 E_OFFROAD_TICKS, E_SPIN_TICKS, E_SPEED_KMH, E_ABS_CTE, E_NEARWALL_TICKS, E_STEER_SAT_TICKS,
 E_TIME_S, E_TERMINATED, E_REASON, E_OFFCOURSE_TICKS, E_MARKER_HITS, E_STRAIGHT_TICKS,
 E_STRAIGHT_DRIFT_TICKS, E_STRAIGHT_TRANSITIONS, E_STRAIGHT_M, E_CHAIN_S, E_SLIDE_TICKS,
 E_HIGH_ANGLE_TICKS, E_ZONE_TICKS, E_ZONE_FILLED_TICKS, E_STEER_REVERSALS, E_FRONT_SLIDING_TICKS,
 E_HELD_TICKS, E_WRONG_SIDE_TICKS, E_PACE_TARGET, E_PACE_ERROR, E_BRAKE_TICKS, E_BRAKE_SUM,
 E_PACE_ABS_ERROR, E_WEAVES, E_SWINGS, E_CHASE_TICKS, E_CHASE_BAND_TICKS, E_CHASE_GAP, E_CHASE_HERE_TICKS,
 E_CHASE_SLIP_DIFF, E_CHASE_LINE_DIFF, E_CONTACTS, E_CHASE_DRIFT_TICKS,
 E_CONTACT_CLOSING, E_CONTACT_TAPS, E_CONTACT_TICKS, E_CONTACT_CRASHES,
 E_CONTACT_REAR_END, E_CONTACT_DOOR, E_CONTACT_NOSE_SIDE, E_TOUCH_THEN_CRASH,
 E_LEAD_UPSETS, E_LEAD_SPINS, E_SWING_ZONE_TICKS, E_LEAD_KICK) = range(58)
EP_SIZE = 58
# how hard a touch was, for the statistics: the closing speed along the line when it starts (the
# lead is a replayed ghost, so nothing pushes back and there is no force to read; closing speed is
# what an impact would scale with). Under TAP_CLOSING_MS (3.6 km/h) it counts as a tap.
TAP_CLOSING_MS = 1.0
# where a touch lands, for the statistics: a point on a car's body within this of its nose or tail
# counts as the nose or tail, anywhere else as its side. rear-end = this car's nose on the lead's
# tail, door = side on side (close tandem), nose-side = this car's nose into the lead's side.
TOUCH_END_ZONE_M = 0.5
# a touch "then a crash": within this many seconds of its start the chaser spins out (the wrong-way
# recovery takes over) or its episode ends (off the course, off the line, stalled)
TOUCH_CRASH_WINDOW_S = 3.0
# EnvConfig.chase_touch_push: a touch pushes the chaser back. The lead is a replayed ghost and
# cannot move, so the push is the chaser's half of an equal-mass collision at the contact point,
# with this restitution (0 = the cars stay together, 1 = they bounce apart), no friction.
TOUCH_RESTITUTION = 0.2
# ... and since chase_touch_push also moves the lead: its share of the same collision (equal mass and
# yaw inertia, the chaser's numbers) knocks it off its recorded run, and it returns to it as a
# critically damped spring of this natural frequency (Hz; ~1 s to settle), its offset never more than
# LEAD_OFFSET_MAX_M - a replayed driver that feels the hit and gathers the car up again
LEAD_RETURN_HZ = 0.5
LEAD_OFFSET_MAX_M = 3.0
LEAD_OFFSET_MAX_RAD = 0.6
# the lead's heading this far ahead (its own future, the reward only) tells when it is swinging into a
# transition (more than SWING_ZONE_MIN_RAD of rotation to come), and where its body will be for
# chase_swing_zone_per_s
SWING_ZONE_AHEAD_S = (0.4, 0.8)
SWING_ZONE_MIN_RAD = 0.35
# a tick counts as braking with the brake action (brake_fraction) from this much of it
BRAKE_STAT_MIN = 0.05
# Slip-angle bands of the statistics, degrees. "drift" (20-50) is the band every table up to
# slide2 reports and stays as it was. A car with the real steering lock can hold more than 50,
# which that band would count as not drifting, so two more: any slide short of a spin, and the
# part of it at a high angle.
SLIDE_MIN_DEG, HIGH_ANGLE_MIN_DEG, SLIDE_MAX_DEG = 20.0, 40.0, 80.0
# per-car counters columns: [ticks this episode, off-surface streak, no-progress streak,
# 1 + index of the course marker the body was touching last tick (0 = none),
# seconds the current drift chain has lasted, seconds since the car was last sliding,
# which way it was last sliding (+1 / -1, 0 = not yet), last tick's change of the steering action,
# the car's speed along the line averaged over the last pace_average_s seconds (m/s), and the
# speed its pace asked for (pace x the course's reference speed where the car was), averaged the
# same way (m/s), seconds since its last transition, and which way the course was turning there
# (fast_sim co[:, 9]; 2 = no transition yet)]
N_COUNTERS = 45       # ... [12, 13] the steering and pedal noise of a lower skill (SKILL_*), [14 - 19] its last two asked actions,
# [20 - 22] the way the car last rotated at swing_rate_degs or more (+1 / -1, 0 = not yet), seconds since, and which
# way the course was turning there, [23 - 28] the chase: the lead's ghost (1 + its index; 0 = no lead), the ghost's
# clock, its sample at that time, the asked gap (chase_gap), how late the lead is seen, the gap last seen,
# [29] 1 when the lead hands over its plan (a bot lead, CHASE_PLAN_SHARE)
C_GHOST, C_GHOST_T, C_GHOST_K, C_CHASE_ASK, C_CHASE_DELAY, C_CHASE_GAP, C_CHASE_PLAN = range(23, 30)
# [30, 31] the lead's mistake (CHASE_SCENARIOS): when it starts, episode seconds, and how long it lasts (0 = none)
C_MISTAKE_AT, C_MISTAKE_LEN = 30, 31
# [32] how far the gap was from the gap paid for last tick (chase_gain_per_m; -1 = not yet)
C_CHASE_OFF = 32
# [33] the inside of the lead's last turn (_inside; 0 = none yet), where the chase slot sits (chase_slot_m)
C_CHASE_SIDE = 33
# [34] how far inside the AI line the chase slot is now, m (chase_line_shift)
C_CHASE_SHIFT = 34
# [35] ticks in contact with the lead so far, this touch (chase_contact_ends 0)
C_CONTACT = 35
# [36] 1 + the episode time (s) the last touch started, until it is counted as a crash or ages out
C_TOUCH_T = 36
# [37 - 42] EnvConfig.chase_touch_push: how far a push has knocked the lead off its recorded run
# (x, z in m, heading in rad) and how fast that offset is changing (m/s, m/s, rad/s); it eases back
# (LEAD_RETURN_HZ) as a driver who was bumped gathers the car up again. [43] the yaw rate the touch
# under way has kicked into the lead so far, deg/s (chase_lead_upset_*)
C_LEAD_OX, C_LEAD_OZ, C_LEAD_OH, C_LEAD_VX, C_LEAD_VZ, C_LEAD_W, C_LEAD_KICK = range(37, 44)
# a steering reversal for the statistics: the steering action turning back by more than this
# (fraction of full lock) in one tick
STEER_REVERSAL_MIN = 0.05
# "a straight" for the statistics: the long straights fast_sim.World marks in co[:, 6] (radius
# above 150 m for 30 m or more - on Spirit Peaks, for example, the 92 m top straight, points 488-547). Without
# a course file, any spline point with a recorded radius above this.
STRAIGHT_RADIUS_M = 150.0

# The car's body as a rectangle around its centre, for the marker-contact test. The plugin's car
# has DistanceCgToFrontAxleM 1.035 and DistanceCgToRearAxleM 1.265 (2.30 m wheelbase); the
# overhangs and the width are NOT in the plugin's configuration and are assumed here for a car
# of that wheelbase (about 3.9 m long, 1.7 m wide).
CAR_FRONT_M = 1.80
CAR_REAR_M = 2.10
CAR_HALF_WIDTH_M = 0.85
# why an episode ended early (E_REASON)
REASONS = {0: 'time limit (completed)', 1: 'too far from the line', 2: 'spun round (travelling backwards)',
           3: 'off the track surface too long', 4: 'stuck (no progress)', 5: 'left the mesh',
           6: 'hit the car ahead', 7: 'simulation blew up (non-finite state or reward)'}
EP_NAMES = ['return', 'length', 'progress_m', 'mean_abs_slip_deg', 'drift_fraction',
            'pushout_tick_fraction', 'pushout_m_per_100m', 'offroad_fraction', 'spin_recovery_fraction',
            'mean_speed_kmh', 'mean_abs_cte_m', 'near_wall_fraction', 'steer_saturated_fraction',
            'sim_seconds', 'terminated_early', 'end_reason', 'offcourse_fraction', 'marker_hits_per_min',
            'straight_drift_fraction', 'straight_transitions_per_100m', 'mean_chain_s',
            'slide_fraction', 'high_angle_fraction', 'zone_fill_fraction', 'steer_reversals_per_s',
            'front_sliding_fraction', 'wrong_side_fraction', 'pace', 'pace_error_pct', 'pace_abs_error_pct',
            'brake_fraction', 'mean_brake', 'weaves_per_min', 'swings_per_min',
            'chase_fraction', 'chase_in_band_fraction', 'chase_mean_gap_m', 'chase_slip_diff_deg',
            'chase_line_diff_m', 'contacts', 'chase_drift_fraction']


@dataclass
class RewardConfig:
    progress_weight: float = 0.5          # reward per metre of spline progress with no slide at all...
    grip_progress_fraction: float = 0.25  # ...is this fraction of the reward per metre while drifting
    slip_ramp_start_deg: float = 10.0     # drift quality 0 below this,
    slip_full_start_deg: float = 25.0     # 1 from here...
    slip_full_end_deg: float = 45.0       # ...to here (MaxSlipAngleRadians is 45 deg),
    slip_ramp_end_deg: float = 70.0       # back to 0 here (past this it is a spin, not a drift)
    pushout_penalty_per_m: float = 2.0    # wall push-out, per metre pushed (capped at 3 m/tick)
    pushout_penalty_flat: float = 0.5     # plus this per tick of contact
    wall_proximity_penalty: float = 0.3   # scaled 0..1 as the nearest game wall (along a pin) goes 2.5 m -> 0 m
    wall_proximity_distance_m: float = 2.5
    offroad_penalty: float = 0.3          # per tick with anything but the track surface under the car
    spin_recovery_penalty: float = 0.5    # per tick the wrong-way recovery net is active
    action_rate_penalty: float = 0.05     # * sum((a - a_prev)^2)
    terminal_penalty: float = 10.0        # on early termination
    max_abs_cte_m: float = 35.0           # terminate: this far from the spline
    max_abs_slip_deg: float = 120.0       # terminate: travelling backwards
    offroad_ticks_limit: float = 60.0     # terminate: this many consecutive ticks off the tarmac
    stall_ticks_limit: float = 60.0       # terminate: this many consecutive ticks with < 0.1 m progress
    # Which collision surface counts as "the track". -1 = work it out: whatever
    # surface lies under most of the spline's own points (Road: what the track's surfaces.ini
    # marks IS_VALID_TRACK). Anything else under the car counts as off the track.
    track_surface_code: float = -1.0
    # THE COURSE: the paved surface is wider than the course, which is the lane
    # between the tire stacks, cones and barrels (build_course.py). "Off the course" = the car's
    # centre less than course_margin_m inside the course edge (so the body, not just the centre,
    # stays between the markers). Charged per tick, plus per metre beyond that.
    offcourse_penalty: float = 0.3
    offcourse_penalty_per_m: float = 0.15
    course_margin_m: float = 1.0
    # each time the car's body starts overlapping a marker. About what 10 ticks of good drifting
    # earn, so clipping a stack is never worth the line it buys.
    marker_hit_penalty: float = 5.0
    # LINKED DRIFT ("manji the straight"): everything above pays for being sideways
    # one tick at a time, so on a straight the best move was to straighten up and wait for the
    # next corner (the 92 m top straight: 2-3 deg mean slip, 3-5% of ticks at 20 deg or more).
    # This pays for KEEPING a drift going. A chain is alive while |slip| is at least
    # chain_slip_deg, and survives dips below it shorter than chain_grace_s - the car has to pass
    # through zero slip to change direction, and at the 50-60 deg/s the car yaws in a transition
    # going from +15 to -15 deg takes about half a second. The bonus is per metre of progress
    # (so parking sideways earns nothing), ramps up over the chain's first chain_full_s seconds,
    # and is paid during the dips too, so a transition is not a hole in the reward. Letting a
    # chain die costs the whole ramp again. 0 switches it off.
    chain_bonus_per_m: float = 0.25
    chain_slip_deg: float = 15.0
    chain_grace_s: float = 0.7
    chain_full_s: float = 4.0
    # SPEED IS NOT THE POINT: everything above that pays, pays per metre, so a faster
    # lap earned more and the policy drove for one. With this set, no tick is paid for more
    # distance than this speed covers: above it the pay is by time, below it still by distance
    # (so parking sideways earns nothing). 0 = off.
    paid_speed_kmh: float = 0.0
    # THE DRIFT LINE: outside zones along the outer edge of each corner
    # (build_zones.py), filled the way Formula Drift scores them - by the rear of the car, while
    # sliding. Paid per metre like the rest, times the drift quality, times how well the zone is
    # filled: 1 with the rear axle within zone_depth_m inside the edge, falling to 0 over the
    # next zone_reach_m (so there is a slope to climb from the racing line), 0 past the edge
    # (No-Go; the off-course penalty is already there). 0 = off.
    zone_bonus_per_m: float = 0.0
    zone_depth_m: float = 3.0
    zone_reach_m: float = 12.0
    # each time the steering action turns back on itself, times how far (fraction of lock): the
    # smaller of the two opposite moves. A flip is one reversal; sawing at the wheel is many.
    steer_reversal_penalty: float = 0.0
    # FRONT TIRES THAT FOLLOW THE CAR: in a flip the policy threw the front wheels
    # to full lock, 14 deg past where the front axle was travelling (the tire's peak is at 11.7),
    # and let the scrubbing front tires spin the car; a human's front tires stay within 2 - 5 deg
    # of the front axle's path all the way through. Charged per tick, per degree of front slip
    # angle beyond front_slip_free_deg. 0 = off.
    front_slip_penalty_per_deg: float = 0.0
    front_slip_free_deg: float = 8.0
    # THE TAIL ON THE OUTSIDE: pedal3 swung the tail across to the inside twice in
    # the middle of the 209 deg corner, braking each time; a human holds one drift through it.
    # Charged per second of not sliding (chain_slip_deg or more) with the tail toward the outside,
    # over the stretch of a long corner where it has to stay out (fast_sim co[:, 8]); straightening
    # up mid-corner counts too, or the policy only swaps the flip for one. 0 = off.
    wrong_side_penalty_per_s: float = 0.0
    # ONE DRIFT THROUGH A LONG CORNER: pedal4 and pedal5 still flick the tail across
    # once in the 209 deg corner and back, paying ~0.5 s of the cost above for it. The human eases
    # the angle to 20 - 30 deg there instead and never changes side. Charged once per side change
    # (a transition: sliding chain_slip_deg+ the other way, the chain still alive) inside a long
    # corner's held stretch, so going across and back costs it twice; easing off is free. 0 = off.
    side_change_penalty: float = 0.0
    # PACE: the plugin spaces its bots round the lap by asking each for a pace instead
    # of changing its grip, which changed how it drifted. A car with a pace (fast_sim.S_PACE, a
    # fraction drawn per episode from EnvConfig.pace_low/high) is asked for pace x the course's
    # reference speed at each point (DriftVecEnv pace_ref). It is paid for no more distance than
    # that speed covers (as paid_speed_kmh, which it takes the place of), and while its speed,
    # averaged over the last pace_average_s seconds, is off the asked speed averaged the same way,
    # everything it is paid for driving (progress, linked drift, zones) shrinks, down to
    # pace_min_pay of it at pace_over_full_cut too fast or pace_under_full_cut too slow (shares:
    # 0.1 = 10%) - so it has to slow down, not just stop earning more, and it is not paid to
    # crawl either. Too slow used to cost only the distance not covered, and gen4 (277M
    # ticks) settled on braking a good deal at every pace: asked 40 -> 60 km/h it drove 49 -> 51
    # on Spirit Peaks. A cut in pay with a floor, not a charge: anything
    # that left a tick worth less than nothing made ending the episode the best move (trials:
    # a charge, and a cut to zero, both had the training cars ending early 40% ->
    # 60-70% within minutes). Asking for pace x the speed at each point, not one speed for the
    # lap, keeps a hairpin from being judged by the straight's speed (gen4 asked 40 - 60 km/h
    # everywhere; flat out the courses run 42 - 73 km/h).
    pace_over_full_cut: float = 0.1
    pace_min_pay: float = 0.4
    pace_average_s: float = 1.0
    pace_under_full_cut: float = 0.2
    # WEAVING: gen5, asked to drive slower than its brake can take it, flicks from one
    # side to the other to bleed speed - 25 transitions a minute on Spirit Peaks at pace 0.8, 10 at
    # 1.0, the human 14.6 (counted the same way) - and the owner saw the rotation as impossible.
    # Charged once per transition the course did not ask for: one into a slide against the way the
    # course turns there (fast_sim co[:, 9]), or one within weave_gap_s of the last with the
    # course turning the same way (or straight) at both. On a human's laps that charges
    # 0.2 a minute, gen3 0.9, gen5 4.4 at pace 1.0 and 11.3 at 0.8. 0 = off.
    weave_penalty: float = 0.0
    weave_gap_s: float = 1.5
    # SWINGS: gen10 at pace 0.85 on Drift Playground (server test 25) reverses its rotation 15 times
    # a minute, twice the human's 7.2, and the weave penalty sees little of it: most are on one side,
    # the angle swung open and shut with the front brake to shed speed it is asked to lose. Charged
    # once per reversal of the yaw rate (swing_rate_degs one way, then the other within
    # swing_window_s: drive_report's direction changes) the course did not ask for - unless the
    # course turns at the end, the car now rotates the way it turns, and it turned differently at the
    # start. 0 = off.
    swing_penalty: float = 0.0
    swing_rate_degs: float = 60.0
    swing_window_s: float = 2.0
    # TANDEM (chase episodes, EnvConfig.chase_share; drift_rl TANDEM design): while there is a car
    # ahead, the pace asked comes from the IDM (its pay cut and cap are off) and, per metre of
    # progress: proximity, paid at the asked gap (chase_gap), falling to nothing at no gap and
    # chase_far_m past it, times this car's drift quality and the lead's (following in grip pays
    # nothing, so a lead too slow to drift behind is passed); the slip angle against the lead's where
    # it passed this spot, free within chase_slip_free_deg, nothing past chase_slip_zero_deg, times
    # the drift quality; the line against the lead's there, the same with metres. Touching the lead
    # ends the episode and costs, as GT Sophy's contact terms do (Wurman et al., Nature 2022):
    # chase_contact_penalty for any touch plus chase_rear_end_per_ms2 x the closing speed squared, so
    # a rub at matched speed door to door costs little and running into the lead a lot.
    chase_proximity_per_m: float = 1.0
    chase_far_m: float = 10.0
    chase_angle_per_m: float = 0.25
    chase_slip_free_deg: float = 5.0
    chase_slip_zero_deg: float = 20.0
    chase_line_per_m: float = 0.15
    chase_line_free_m: float = 1.0
    chase_line_zero_m: float = 4.0
    chase_contact_penalty: float = 5.0
    chase_rear_end_per_ms2: float = 1.0
    # per metre the gap comes closer to the gap paid for, and charged the same per metre it drifts
    # away: GT Sophy's passing reward (Wurman et al. 2022: 0.5 per metre gained on a car near ahead,
    # the same lost), aimed at the chase slot. A difference of a distance (potential-based shaping, Ng,
    # Harada, Russell 1999), so it adds no loop to exploit and does not move what is best; it tells the
    # chaser at once which way is better. 0 = off.
    chase_gain_per_m: float = 0.0
    # The chase pays above are scaled by both cars' drift quality, a slip-angle band that falls to
    # nothing as the slip passes through zero - at every transition, where chasing is hardest. TRI
    # (RL drifting, arXiv 2410.20990) leave slip out of their drift reward for that reason and Deep Drifting
    # (Domberg et al., ICRA 2022) traced its late, over-corrected switches to its slip-band reward.
    # 1 = through the lead's transitions (the breathing window, CHASE_BREATHE_*) the chase pays count
    # both cars as drifting; 0 = as before.
    chase_transition_pay: float = 0.0
    # The chase slot (after TRI's RL drifting, arXiv 2410.20990, which pays a chosen bumper point for
    # reaching a waypoint, and Formula Drift's door to door: the chaser's nose by the lead's door): with
    # this set, the proximity pay, chase_gain_per_m and "in band" measure how far this car's front
    # bumper is from a slot, along the line the asked gap behind the lead's centre (breathing included)
    # and across it chase_slot_m inside the lead's line at the closest asks, fading to the lead's own
    # line by an asked gap CHASE_SLOT_FADE_M wider. Close up, the chaser sits beside the lead rather than
    # behind its bumper, so a lead that slows is not run into. The line pay aims at the same offset.
    # 0 = off: the gap between the outlines, as before.
    chase_slot_m: float = 0.0
    # Not a reward: 1 = while chasing, the cross-track error input reads from the slot's line
    # (chase_slot_m inside the lead's offset) rather than the AI line, so the driving network itself
    # steers for the slot - the line it was trained to follow moved, as a path-following controller's
    # reference is (the TRI / Stanford tandem car tracks a path set from the lead's). The plugin can
    # do the same. 0 = off.
    chase_line_shift: float = 0.0
    # 1 = touching the lead ends the episode (as above); 0 = it does not, as in GT Sophy (Wurman et al.
    # 2022), which charged contact but raced on: the costs are charged once as the touch starts, the
    # chase pays nothing while the cars overlap, and a touch that lasts CHASE_CONTACT_LOST_S loses the
    # lead (a crash). The ghost lead is not pushed, so the chaser learns what a touch costs and keeps
    # the rest of the episode to learn what comes after it, rather than every touch cutting it short.
    chase_contact_ends: float = 1.0
    # THE CAR'S OWN PATH, NOT THE LINE'S: progress is measured along the AI line, a racing line,
    # and the pace asked comes from that line's radius. A drift runs wider (the owner's Drift
    # Playground corners: a ~25 m arc at 51.6 km/h and 0.84 g; trialT's ~20 m at 47.9 km/h and 0.92 g,
    # grip-limited), so a wider arc was paid as slower and charged as under pace. With this on (1),
    # a metre of the line counts as the (1 - k x cte) metres the car covers alongside it (k the line's
    # signed curvature, fast_sim co[:, 10]; held to 0.7 - 1.4), for progress and the pace, and the
    # speed asked rises with the root of it, as a corner's speed does with its radius. 0 = off.
    path_progress: float = 0.0
    # CONTACT THAT MATTERS (needs EnvConfig.chase_touch_push, which pushes both cars): rather than
    # every touch, charge what a touch does to the lead - the yaw rate it kicks into the lead's car,
    # free up to chase_lead_upset_free_degs (a tap a driver shrugs off), then
    # chase_lead_upset_per_degs per deg/s past it; a kick of chase_lead_spin_degs or more would spin
    # the lead: chase_lead_spin_penalty, and the lead is lost (a crash). And while the lead is swinging
    # into a transition, chase_swing_zone_per_s for every second this car sits where the lead's body is
    # about to be (SWING_ZONE_AHEAD_S): a chaser parked there blocks the lead's swing. 0 = off.
    chase_lead_upset_free_degs: float = 10.0
    chase_lead_upset_per_degs: float = 0.0
    chase_lead_spin_degs: float = 45.0
    chase_lead_spin_penalty: float = 0.0
    chase_swing_zone_per_s: float = 0.0

    def vector(self):
        return np.array(list(asdict(self).values()), dtype=np.float64)


(R_PROGRESS_W, R_GRIP_FRAC, R_SLIP0, R_SLIP1, R_SLIP2, R_SLIP3, R_PUSH_M, R_PUSH_FLAT, R_WALL,
 R_WALL_DIST, R_OFFROAD, R_SPIN, R_ACT_RATE, R_TERMINAL, R_MAX_CTE, R_MAX_SLIP,
 R_OFFROAD_LIMIT, R_STALL_LIMIT, R_TRACK_SURF, R_OFFCOURSE, R_OFFCOURSE_M, R_COURSE_MARGIN,
 R_MARKER_HIT, R_CHAIN_BONUS, R_CHAIN_SLIP, R_CHAIN_GRACE, R_CHAIN_FULL, R_PAID_SPEED,
 R_ZONE_BONUS, R_ZONE_DEPTH, R_ZONE_REACH, R_STEER_REVERSAL, R_FRONT_SLIP_PEN, R_FRONT_SLIP_FREE,
 R_WRONG_SIDE, R_SIDE_CHANGE, R_PACE_OVER, R_PACE_MIN_PAY, R_PACE_AVG, R_PACE_UNDER, R_WEAVE,
 R_WEAVE_GAP, R_SWING, R_SWING_RATE, R_SWING_WINDOW, R_CHASE_PROX, R_CHASE_FAR, R_CHASE_ANGLE,
 R_CHASE_SLIP_FREE, R_CHASE_SLIP_ZERO, R_CHASE_LINE, R_CHASE_LINE_FREE, R_CHASE_LINE_ZERO,
 R_CHASE_CONTACT, R_CHASE_REAR_END, R_CHASE_GAIN, R_CHASE_SWITCH_PAY, R_CHASE_SLOT, R_CHASE_LINE_SHIFT,
 R_CHASE_CONTACT_ENDS, R_PATH_PROGRESS, R_LEAD_UPSET_FREE, R_LEAD_UPSET, R_LEAD_SPIN_DEGS, R_LEAD_SPIN,
 R_SWING_ZONE) = range(66)


@dataclass
class EnvConfig:
    episode_ticks: int = 800                  # ~40 s of driving, roughly one 836 m lap
    # tick length: modelled on the server's measured RealDtMs (first live policy run,
    # 3046 ticks): 48-49 ms and 64-65 ms ticks in a "sLsLss" rhythm - a long tick followed 72.5%
    # of short ticks but only 1.1% of long ones (42.3% long overall) - plus 0.23% hitches at the
    # 200 ms MaxRealDtSeconds ceiling. randomise_dt=False fixes it at 0.049.
    randomise_dt: bool = True
    hitch_probability: float = 0.0025
    long_after_short_probability: float = 0.725
    long_after_long_probability: float = 0.011
    # spawn: a random point on the spline, nudged sideways and rotated a little
    spawn_lateral_m: float = 2.0
    spawn_heading_rad: float = 0.15
    # recovery starts: this share of episodes instead begins well off the line and pointing the
    # wrong way. The live server never resets a lost car, so the policy has to have seen being
    # lost; with only on-line starts (and episodes that end the moment the car is lost) it never
    # does. evaluate() always uses on-line starts, so its numbers stay comparable.
    recovery_start_fraction: float = 0.15
    recovery_lateral_m: float = 20.0
    recovery_heading_rad: float = 0.8
    # mid-drift starts: this share of episodes (after the recovery starts) begins at speed and
    # already sideways - held in a drift the way the course turns at that point (slip angle drawn
    # from drift_start_slip_deg, countersteer to match, full throttle), or for
    # drift_start_transition_share of them swinging from one side to the other. Randomised start
    # states, sideways and at speed, are part of how Zhou et al. trained a drifting policy that
    # held up on a real car ("Learning to Drift with Individual Wheel Drive", Tsinghua, 2025,
    # https://arxiv.org/abs/2507.23339); from standstill a policy meets a fast transition only
    # after getting itself into one. Only after an episode ends
    # (an environment's first episode starts on the line); evaluate() never uses them.
    drift_start_fraction: float = 0.0
    drift_start_transition_share: float = 0.3
    drift_start_slip_low_deg: float = 20.0
    drift_start_slip_high_deg: float = 45.0
    # this share of the mid-drift starts copies a moment of a recorded lap instead (the track's
    # ghosts: bot runs and the people's laps from telemetry_ghosts.py) where the car slides at
    # least DRIFT_START_GHOST_SLIP_DEG: its place, heading, slip, yaw rate, speed and steering.
    # Starting from states a demonstrator reached (Nair et al. 2018, https://arxiv.org/abs/1709.10089;
    # Salimans and Chen 2018, https://arxiv.org/abs/1812.03381). A track without ghosts falls back
    # to the made-up starts above.
    drift_start_ghost_share: float = 0.0
    # the style dials (STYLE_*): the share of episodes that draw them, each evenly from
    # -style_range .. style_range; the rest drive with style_fixed (angle, swing, commit, smooth;
    # 0 = the policy's own style). style_share 0 and style_fixed 0 = as before.
    style_share: float = 0.0
    style_range: float = 1.0
    style_fixed: tuple = (0.0, 0.0, 0.0, 0.0)
    # per-car MaxSpeed (CeilingKmh): real runs show 74.8 - 85.7 km/h
    max_speed_kmh_low: float = 72.0
    max_speed_kmh_high: float = 88.0
    # optional +-fraction on both axles' peak friction, per episode (0 = the plugin's own values)
    grip_randomisation: float = 0.0
    # hidden domain randomisation (fast_sim DR_*_SCALE): per episode, each axle's true peak friction
    # times 1 +- dr_axle_grip and its peak slip angle times 1 +- dr_peak_slip, drawn separately for
    # front and rear; the car inputs still show the car's own numbers. 0 = off
    dr_axle_grip: float = 0.0
    dr_peak_slip: float = 0.0
    # SurfaceGrip randomisation (fast_sim SURFACE_GRIP_DEV_SCALE): per episode, every surface's
    # difference in grip from the main road stretched by 1 +- dr_surface_grip (the track's FRICTION
    # numbers are the game's, but how the bots should feel them is a guess). 0 = off
    dr_surface_grip: float = 0.0
    # Several cars (car_param_values() of each): every episode draws one, then varies it - its
    # weight by +-car_mass_randomisation (loads and yaw inertia together) and its engine's force by
    # +-car_power_randomisation - so a policy meets cars between and around the ones it was given.
    # Empty = the one car the plugin settings describe, as before.
    car_pool: tuple = ()
    # the skill input (SKILL_*), drawn per episode from this range; (1, 1) = full skill, as before
    skill_low: float = 1.0
    skill_high: float = 1.0
    car_mass_randomisation: float = 0.0
    car_power_randomisation: float = 0.0
    # the plugin's RearSlidingGrip (share of its peak sideways grip the rear axle keeps once it is
    # sliding), drawn per episode from this range and shown to the policy in slot 35. 1.0 - 1.0 is
    # the model every policy up to direct3 was trained in. A policy trained over a range can be
    # run at any value inside it, which makes the setting a speed dial: less grip = slower drift.
    rear_sliding_grip_low: float = 1.0
    rear_sliding_grip_high: float = 1.0
    # the pace each car is asked to drive (fast_sim.S_PACE), a fraction of the course's reference
    # speed, drawn per episode from this range and shown to the policy (PACE_OBS_SLOT). 0 - 0 =
    # no pace. Needs the environment's pace_ref (DriftVecEnv / course_pace_reference()).
    pace_low: float = 0.0
    pace_high: float = 0.0
    # ... and drawn again every this many seconds on average during an episode (0 = once per
    # episode): the plugin moves a car's pace as it spaces the bots, so the policy has to follow
    # a change, not only hold one
    pace_change_s: float = 15.0
    # the share of episodes chasing a ghost leader (the world's ghosts, record_ghosts.py), set up by
    # DriftVecEnv when an episode starts; 0 = every car drives alone
    chase_share: float = 0.0
    # the asked gap (the chase_gap input, 0 - 1 over CHASE_GAP_M), drawn per chase episode
    chase_gap_low: float = 0.0
    chase_gap_high: float = 1.0
    # ... evenly between those, or with this set (the outline gaps, m, at the quantiles 0, 0.05, ...
    # 1 of how public drivers follow: crowd_fit.py, train_ppo_gpu --chase-gap-crowd) in the crowd's
    # proportions within them: a gap the crowd holds twice as often is asked twice as often
    chase_gap_crowd: tuple = ()
    # scenario starts for the chase episodes (CHASE_SCENARIOS); False = every lead pulls in plainly
    chase_scenarios: bool = False
    # the gap law (IDM / CACC, see IDM_ACCEL): its time gap behind a lead that hands over its plan
    # and behind one that does not (a player; a reactive follower needs about twice delay + lag,
    # Xiao, Darbha, Gao 2008), how far ahead its acceleration is turned into a speed (about how
    # long the policy takes to answer its pace), and the top of the pace it may ask while chasing,
    # as a share of pace_high: a chaser needs some speed over the lead's to catch up
    chase_time_gap_s: float = 0.1
    chase_time_gap_blind_s: float = 0.3
    chase_response_s: float = 1.0
    chase_pace_max: float = 1.0
    # ... and the bottom, as a share of pace_low: a chaser closing on a slower lead must slow under
    # the solo pace range (only a policy trained to will drift there)
    chase_pace_min: float = 1.0
    # a touch pushes the chaser off the lead (TOUCH_RESTITUTION); off = cars pass through each other
    # (the training default: only the touch is seen). chase_report.py --touch-push
    chase_touch_push: bool = False
    # also work out the privileged critic's inputs each step (PRIV_NAMES): DriftVecEnv.priv
    privileged: bool = False
    # also work out how each car follows its lead each step (FOLLOW_NAMES): DriftVecEnv.follow
    follow: bool = False
    # Plugin settings (the names in GradientDriftConfiguration.cs / extra_cfg.yml) this car is
    # simulated with where they differ from the plugin's defaults - see PLUGIN_SETTING_PARAMS.
    # A policy file carries the ones it was trained with ("plugin_settings") and the plugin
    # applies them, so a policy cannot be run with a different steering lock than it learned.
    plugin_settings: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------
# compiled kernels
# ----------------------------------------------------------------------------------------
@njit(cache=True)
def marker_contact(x, z, heading, mk):
    """Index of the first course marker the car's body overlaps, or -1. mk rows: [x, z, radius]."""
    c = math.cos(heading)
    sn = math.sin(heading)
    for j in range(mk.shape[0]):
        r = mk[j, 2]
        if r <= 0.0:
            continue
        dx = mk[j, 0] - x
        dz = mk[j, 1] - z
        if dx * dx + dz * dz > 9.0:        # 3 m: further than any body corner plus a marker radius
            continue
        fwd = dx * c + dz * sn
        lat = dz * c - dx * sn
        if -CAR_REAR_M - r < fwd < CAR_FRONT_M + r and abs(lat) < CAR_HALF_WIDTH_M + r:
            return j
    return -1


@njit(cache=True)
def course_overrun_m(cte, nearest, margin, co, n_points):
    """How far (m) the car's centre is past the course edge less `margin`; 0 = inside.
    co rows: [positive-side half width, negative-side half width, ...] per spline point; a co
    without one row per spline point means no course is known and this is always 0."""
    if co.shape[0] != n_points or nearest < 0 or nearest >= n_points:
        return 0.0
    over = cte - (co[nearest, 0] - margin)
    other = -cte - (co[nearest, 1] - margin)
    if other > over:
        over = other
    return over if over > 0.0 else 0.0


@njit(cache=True)
def _style_angle_scale(s):
    """How much the angle that counts as full drift is scaled by the angle dial (STYLE_*)."""
    return max(0.5, 1.0 + STYLE_ANGLE_SHARE * s[fs.S_STYLE0])


@njit(cache=True)
def _line_tightness(sp_radius, nearest):
    """+1 where the line's radius is 20 m or less, 0 at 40 m, toward -1 on a straight (the swing dial's c)."""
    if 0 <= nearest < sp_radius.shape[0]:
        return max(-1.0, min(1.0, 40.0 / max(sp_radius[nearest], 1.0) - 1.0))
    return 0.0


@njit(cache=True)
def _corner_entry(sp_radius, la_min_radius, point):
    """0 - 1: how much the line tightens over the next MIN_RADIUS_WINDOW_M (a corner coming up)."""
    if point < 0 or point >= sp_radius.shape[0] or la_min_radius.shape[0] != sp_radius.shape[0]:
        return 0.0
    return max(0.0, min(1.0, 20.0 / max(la_min_radius[point], 1.0) - 20.0 / max(sp_radius[point], 1.0)))


@njit(cache=True)
def _drift_quality(abs_slip_deg, rw):
    if abs_slip_deg <= rw[R_SLIP0]:
        return 0.0
    if abs_slip_deg < rw[R_SLIP1]:
        return (abs_slip_deg - rw[R_SLIP0]) / (rw[R_SLIP1] - rw[R_SLIP0])
    if abs_slip_deg <= rw[R_SLIP2]:
        return 1.0
    if abs_slip_deg < rw[R_SLIP3]:
        return 1.0 - (abs_slip_deg - rw[R_SLIP2]) / (rw[R_SLIP3] - rw[R_SLIP2])
    return 0.0


@njit(cache=True)
def build_obs(s, mid, prev_act, p, obs, sp_dir, la_idx, la_min_radius, co, pace_over):
    """The inputs (OBS_NAMES; older policies read the first 46 or 52). Slot 35 is the share of rear grip lost when sliding,
    (1 - RearSlidingGrip) / 0.5, and slot 36 reads 0: both carried the hand-written controller's
    steering corrections until it was retired, and the network shape stayed."""
    own = s[S_OWN_SPEED]
    nearest = int(mid[M_NEAREST])
    first = mid[M_FIRST] > 0.5
    obs[0] = own / 25.0
    obs[1] = s[S_LATV] / 10.0
    obs[2] = s[S_YAW] / 2.0
    obs[3] = math.atan2(s[S_LATV], max(own, 3.0)) / (math.pi / 2)
    obs[4] = fs.wrap_pi(mid[M_CORR_ANGLE] - s[S_HEADING]) / math.pi
    obs[5] = max(-3.0, min(3.0, mid[M_CTE] / 15.0))
    obs[6] = min(2.0, 20.0 / max(mid[M_RADIUS], 1.0))
    for j in range(N_LOOK):
        obs[7 + j] = fs.wrap_pi(sp_dir[la_idx[nearest, j]] - mid[M_CORR_ANGLE]) / math.pi
    k = 7 + N_LOOK
    obs[k] = s[S_MAX_SPEED] / 25.0
    k += 1
    for i in range(N_RAYS):
        obs[k + i] = s[S_RAY0 + i] / 60.0
    k += N_RAYS
    obs[k] = 0.0 if first else fs.wrap_pi(s[S_FAN_CENTER] - s[S_HEADING]) / math.pi
    k += 1
    for i in range(N_PINS):
        obs[k + i] = s[S_PIN0 + i] / 12.0
    k += N_PINS
    obs[k] = (1.0 - fs.rear_sliding_grip(s)) / 0.5
    obs[k + 1] = 0.0
    obs[k + 2] = prev_act[0]
    obs[k + 3] = prev_act[1]
    obs[k + 4] = mid[M_DT] / 0.1
    obs[k + 5] = s[S_SPIN_RECOVERING]
    obs[k + 6] = s[S_LAST_STEER] / p[fs.P_MAX_STEER_RAD]
    obs[k + 7] = s[S_LAST_FSAT]
    obs[k + 8] = s[S_LAST_RSAT]
    obs[k + 9] = min(2.0, 20.0 / max(la_min_radius[nearest], 1.0))
    obs[k + 10] = 1.0 if first else 0.0
    k += 11
    cte = mid[M_CTE]
    has_course = co.shape[0] == la_idx.shape[0]
    for j in range(3):
        point = nearest if j == 0 else la_idx[nearest, j]
        pos_room = EDGE_ROOM_MAX_M
        neg_room = EDGE_ROOM_MAX_M
        if has_course:
            pos_room = max(-10.0, min(EDGE_ROOM_MAX_M, co[point, 0] - cte))
            neg_room = max(-10.0, min(EDGE_ROOM_MAX_M, co[point, 1] + cte))
        obs[k + 2 * j] = pos_room / 10.0
        obs[k + 2 * j + 1] = neg_room / 10.0
    k += 6
    obs[k] = s[fs.S_PACE]
    obs[k + 1] = prev_act[2]
    obs[k + 2] = max(-PACE_OVER_CLIP, min(PACE_OVER_CLIP, pace_over))
    car_inputs(p, obs, k + 3)
    obs[k + 3 + N_CAR_OBS] = p[fs.P_SKILL]
    for j in range(N_CHASE_OBS + N_PLAN_OBS):
        obs[CHASE_OBS_SLOT + j] = 0.0
    if obs.shape[0] >= STYLE_OBS_SLOT + N_STYLE_OBS:
        for j in range(N_STYLE_OBS):
            obs[STYLE_OBS_SLOT + j] = s[fs.S_STYLE0 + j]


@njit(cache=True)
def car_inputs(p, out, k):
    """The car inputs (OBS_NAMES 'car_*') into out[k:k + N_CAR_OBS]: mass, yaw inertia per kg,
    wheelbase, the front's share of the weight, steering lock, the rear tires' grip at their static
    load and the front's against it, the rear's peak slip angle, how much more force the engine can
    put down than the rear tires can take at 50 and at 90 km/h (log2, so 1 = twice; +1.5 = no engine
    limit), and the CG height."""
    f_load = p[fs.P_FRONT_STATIC_LOAD_N]
    r_load = p[fs.P_REAR_STATIC_LOAD_N]
    mass = (f_load + r_load) / 9.80665
    mu_f = p[fs.P_LAT_FRONT_PEAK_FRICTION]
    mu_r = p[fs.P_LAT_REAR_PEAK_FRICTION]
    if p[fs.P_FRONT_LS_EXPY] > 0.0:
        mu_f *= (0.5 * f_load / max(p[fs.P_FRONT_FZ0_N], 1.0)) ** (p[fs.P_FRONT_LS_EXPY] - 1.0)
    elif p[fs.P_EXT_TIRE_LOAD_SENSITIVITY] > 0.5:
        mu_f += p[fs.P_FRONT_LOAD_SENSITIVITY_PER_KN] * 0.5 * f_load / 1000.0
    if p[fs.P_REAR_LS_EXPY] > 0.0:
        mu_r *= (0.5 * r_load / max(p[fs.P_REAR_FZ0_N], 1.0)) ** (p[fs.P_REAR_LS_EXPY] - 1.0)
    elif p[fs.P_EXT_TIRE_LOAD_SENSITIVITY] > 0.5:
        mu_r += p[fs.P_REAR_LOAD_SENSITIVITY_PER_KN] * 0.5 * r_load / 1000.0
    out[k] = mass / 1300.0 - 1.0
    out[k + 1] = p[fs.P_YAW_INERTIA_KGM2] / max(mass, 1.0) / 1.95 - 1.0
    out[k + 2] = (p[fs.P_DIST_CG_FRONT_M] + p[fs.P_DIST_CG_REAR_M]) / 2.5 - 1.0
    out[k + 3] = (f_load / max(f_load + r_load, 1.0) - 0.53) * 10.0
    out[k + 4] = p[fs.P_MAX_STEER_RAD] * (180.0 / math.pi) / 40.0 - 1.0
    out[k + 5] = mu_r / 1.3 - 1.0
    out[k + 6] = (mu_f / max(mu_r, 0.1) - 1.0) * 5.0
    out[k + 7] = p[fs.P_REAR_PEAK_SLIP_RAD] * (180.0 / math.pi) / 10.0 - 1.0
    rear_grip = max(mu_r * r_load, 1.0)
    for j, speed in ((8, 50.0 / 3.6), (9, 90.0 / 3.6)):
        if p[fs.P_EXT_ENGINE] > 0.5:
            out[k + j] = max(-1.5, min(1.5, math.log2(max(fs.engine_force(p, speed), 1.0) / rear_grip)))
        else:
            out[k + j] = 1.5
    out[k + 10] = p[fs.P_CG_HEIGHT_M] / 0.45 - 1.0


@njit(cache=True)
def _sample_dt(u1, u2, cfg, prev_dt):
    """cfg: the env_cfg vector (see env_cfg_vector). prev_dt: the tick length before this one."""
    if cfg[4] < 0.5:
        return 0.049
    if u1 < cfg[5]:
        return 0.080 + 0.120 * u2
    long_p = cfg[7] if prev_dt > 0.056 else cfg[6]
    if u1 < cfg[5] + long_p:
        return 0.064 + 0.001 * u2
    return 0.048 + 0.001 * u2


@njit(cache=True)
def _style_uniform(r, k):
    """Another uniform from one already used: its digits far past the ones that placed the car."""
    x = r * (7919.0 + 104.729 * k)
    return x - math.floor(x)


@njit(cache=True)
def _draw_style(s, r0, r1, r2, r3, r4, r5, cfg):
    """The style dials for a new episode (STYLE_*): with probability EnvConfig.style_share each dial
    is drawn evenly from -style_range .. style_range, else they are EnvConfig.style_fixed (0 = the
    policy's own style). The uniforms come from the reset's own (_style_uniform), so the random
    number layout every kernel shares stays as it was."""
    if cfg.shape[0] < ENV_CFG_STYLE + 2 + N_STYLE_OBS:
        return
    share = cfg[ENV_CFG_STYLE]
    if share > 0.0 and _style_uniform(r0, 0) < share:
        span = cfg[ENV_CFG_STYLE + 1]
        s[fs.S_STYLE0] = (2.0 * _style_uniform(r1, 1) - 1.0) * span
        s[fs.S_STYLE0 + 1] = (2.0 * _style_uniform(r2, 2) - 1.0) * span
        s[fs.S_STYLE0 + 2] = (2.0 * _style_uniform(r3, 3) - 1.0) * span
        s[fs.S_STYLE0 + 3] = (2.0 * _style_uniform(r5, 4) - 1.0) * span
    else:
        for j in range(N_STYLE_OBS):
            s[fs.S_STYLE0 + j] = cfg[ENV_CFG_STYLE + 2 + j]


@njit(cache=True)
def _reset_one(i, states, counters, prev_act, ep, r0, r1, r2, r3, r4, r5, r6, cfg, sp_pos, sp_dir):
    """r0..r6: 7 uniforms. cfg: the env_cfg vector (see env_cfg_vector)."""
    n = sp_pos.shape[0]
    k = min(n - 1, int(r0 * n))
    ang = sp_dir[k]
    recovery = r4 < cfg[8]
    lat = (r1 * 2.0 - 1.0) * (cfg[9] if recovery else cfg[0])
    heading_range = cfg[10] if recovery else cfg[1]
    s = states[i]
    for j in range(STATE_SIZE):
        s[j] = 0.0
    s[S_X] = sp_pos[k, 0] + lat * (-math.sin(ang))
    s[S_Y] = sp_pos[k, 1]
    s[S_Z] = sp_pos[k, 2] + lat * math.cos(ang)
    s[S_HEADING] = fs.wrap_pi(ang + (r2 * 2.0 - 1.0) * heading_range)
    s[S_CORR_ANGLE] = np.nan
    s[S_MAX_SPEED] = (cfg[2] + r3 * (cfg[3] - cfg[2])) / 3.6
    s[fs.S_REAR_SLIDE_GRIP] = cfg[11] + r5 * (cfg[12] - cfg[11])
    s[fs.S_PACE] = cfg[13] + r6 * (cfg[14] - cfg[13])
    _draw_style(s, r0, r1, r2, r3, r4, r5, cfg)
    s[S_PREV_NEAREST] = -1
    s[S_ARC] = np.nan
    s[fs.S_SMOOTH_H] = np.nan
    for j in range(N_RAYS):
        s[S_RAY0 + j] = 60.0
    for j in range(N_PINS):
        s[S_PIN0 + j] = 12.0
        s[S_PINSURF0 + j] = SURF_NONE
    for j in range(counters.shape[1]):
        counters[i, j] = 0.0
    for j in range(prev_act.shape[1]):
        prev_act[i, j] = 0.0
    for j in range(ep.shape[1]):
        ep[i, j] = 0.0
    return k


DRIFT_START_SPEED = (0.8, 1.0)        # share of the speed asked at that point (no pace: of MaxSpeed x 0.5 - 0.8)
DRIFT_START_CORNER_RADIUS_M = 80.0    # tighter: drift the way the course turns; wider: either way, round 60 m
DRIFT_START_SWING_DEGS = (40.0, 120.0)  # yaw rate of a transition, toward the other side


@njit(cache=True)
def _drift_start(s, pa, p, k, u, r_side, cfg, pace_ref, sp_pos, sp_dir, sp_length, sp_next):
    """Turns the on-line start _reset_one just made at spline point k into a moving one, sideways
    (EnvConfig.drift_start_*). u: a uniform choosing a held drift or a transition and, split, the
    speed and swing; r_side: one choosing the side and slip angle (both reused from the reset's
    own draws, so a run without these starts draws exactly the numbers it always did)."""
    transition = u < cfg[ENV_CFG_DRIFT_START + 1]
    w = u / cfg[ENV_CFG_DRIFT_START + 1] if transition else \
        (u - cfg[ENV_CFG_DRIFT_START + 1]) / max(1.0 - cfg[ENV_CFG_DRIFT_START + 1], 1e-9)
    w = min(max(w, 0.0), 0.999999)
    w_speed = math.floor(w * 256.0) / 255.0
    w_swing = w * 256.0 - math.floor(w * 256.0)
    side = 1.0 if r_side < 0.5 else -1.0
    mag = abs(r_side * 2.0 - 1.0)
    # the course's curvature over the next 15 m (+ = heading increasing)
    j = k
    run = 0.0
    while run < 15.0 and sp_next[j] >= 0 and sp_next[j] != k:
        run += sp_length[j]
        j = sp_next[j]
    curv = fs.wrap_pi(sp_dir[j] - sp_dir[k]) / run if run > 1.0 else 0.0
    # speed: what the car is asked for here (its pace x the course's reference, never over its limit)
    max_ms = s[S_MAX_SPEED]
    ref = pace_ref[k] if pace_ref.shape[0] == sp_pos.shape[0] else 0.0
    if p[fs.P_PACE_SCALE] > 0.0:
        ref *= p[fs.P_PACE_SCALE]
    if ref > 0.0 and s[fs.S_PACE] > 0.0:
        v = min(s[fs.S_PACE] * ref / 3.6, max_ms) * (DRIFT_START_SPEED[0] + w_speed * (DRIFT_START_SPEED[1] - DRIFT_START_SPEED[0]))
    else:
        v = max_ms * (0.5 + 0.3 * w_speed)
    v = max(v, 8.0)
    slip_low, slip_high = cfg[ENV_CFG_DRIFT_START + 2], cfg[ENV_CFG_DRIFT_START + 3]
    if transition:
        # swinging through: a smaller angle on one side, rotating toward the other
        beta = side * math.radians(mag * slip_low)
        yaw = -side * math.radians(DRIFT_START_SWING_DEGS[0] + w_swing * (DRIFT_START_SWING_DEGS[1] - DRIFT_START_SWING_DEGS[0]))
    else:
        if abs(curv) * DRIFT_START_CORNER_RADIUS_M < 1.0:
            curv = side / 60.0
        turn = 1.0 if curv > 0.0 else -1.0
        beta = turn * math.radians(slip_low + mag * (slip_high - slip_low))   # nose into the turn
        yaw = v * curv                                    # the direction of travel follows the course
    s[S_HEADING] = fs.wrap_pi(sp_dir[k] + beta)          # travelling along the line, pointing beta off it
    s[fs.S_OWN_SPEED] = v * math.cos(beta)
    s[fs.S_LATV] = -v * math.sin(beta)
    s[fs.S_YAW] = yaw
    # hands where they would be: the front wheels along their own direction of travel
    # (countersteer), throttle down
    steer = math.atan2(s[fs.S_LATV] + p[fs.P_DIST_CG_FRONT_M] * yaw, s[fs.S_OWN_SPEED])
    steer = max(-p[fs.P_MAX_STEER_RAD], min(p[fs.P_MAX_STEER_RAD], steer))
    s[S_LAST_STEER] = steer
    pa[0] = steer / max(p[fs.P_MAX_STEER_RAD], 1e-6)
    pa[1] = 1.0
    # not a first tick: the plugin's own first-tick handling would set the speed from the pedal
    s[S_CORR_ANGLE] = sp_dir[k]
    s[S_PREV_NEAREST] = k


DRIFT_START_GHOST_SLIP_DEG = 12.0


@njit(cache=True)
def _ghost_start(s, pa, p, r_ghost, r_time, gh, gh_len, sp_pos, sp_dir, sp_cum):
    """Puts the car where a ghost was at a sliding moment (EnvConfig.drift_start_ghost_share);
    False, the car untouched, when the ghost drawn has none in the stretch searched."""
    n_g = gh_len.shape[0]
    if n_g == 0:
        return False
    g = min(n_g - 1, int(r_ghost * n_g))
    n = gh_len[g]
    if n < 4:
        return False
    j0 = min(n - 2, int(r_time * (n - 1)))
    j = -1
    for d in range(400):
        c = (j0 + d) % (n - 1)
        if abs(gh[g, c, GH_SLIP]) >= math.radians(DRIFT_START_GHOST_SLIP_DEG) and gh[g, c, GH_SPEED] > 5.0:
            j = c
            break
    if j < 0:
        return False
    # the spline point at that place along the line (for the height and the corrector's start)
    arc = gh[g, j, GH_ARC]
    lo, hi = 0, sp_cum.shape[0] - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sp_cum[mid] <= arc:
            lo = mid
        else:
            hi = mid - 1
    k = lo
    v = gh[g, j, GH_SPEED]
    beta = gh[g, j, GH_SLIP]
    s[S_X] = gh[g, j, GH_X]
    s[S_Y] = sp_pos[k, 1]
    s[S_Z] = gh[g, j, GH_Z]
    s[S_HEADING] = fs.wrap_pi(gh[g, j, GH_HEADING])
    s[fs.S_OWN_SPEED] = v * math.cos(beta)
    s[fs.S_LATV] = -v * math.sin(beta)
    s[fs.S_YAW] = gh[g, j, GH_YAW]
    steer = gh[g, j, GH_STEER]
    if steer == 0.0:        # a ghost without its controls: the front wheels along their own path
        steer = math.atan2(s[fs.S_LATV] + p[fs.P_DIST_CG_FRONT_M] * s[fs.S_YAW], s[fs.S_OWN_SPEED])
    steer = max(-p[fs.P_MAX_STEER_RAD], min(p[fs.P_MAX_STEER_RAD], steer))
    s[S_LAST_STEER] = steer
    pa[0] = steer / max(p[fs.P_MAX_STEER_RAD], 1e-6)
    pa[1] = 1.0
    s[S_CORR_ANGLE] = sp_dir[k]
    s[S_PREV_NEAREST] = k
    return True


@njit(cache=True)
def _wrap_arc(d, lap):
    if d > 0.5 * lap:
        return d - lap
    if d < -0.5 * lap:
        return d + lap
    return d


@njit(cache=True)
def _ghost_index(gh, g, n, t, k):
    """The last sample of ghost g at or before its time t, searched from sample k; -1 past its end."""
    k = max(0, min(n - 1, k))
    while k + 1 < n and gh[g, k + 1, GH_T] <= t:
        k += 1
    while k > 0 and gh[g, k, GH_T] > t:
        k -= 1
    return -1 if k + 1 >= n else k


@njit(cache=True)
def _lead_state(gh, g, k, t, lap):
    """Ghost g at time t (sample k at or before it): x, z, heading, slip, yaw rate, speed, place along
    the line, offset from it."""
    t0 = gh[g, k, GH_T]
    f = max(0.0, min(1.0, (t - t0) / max(gh[g, k + 1, GH_T] - t0, 1e-6)))
    x = gh[g, k, GH_X] + f * (gh[g, k + 1, GH_X] - gh[g, k, GH_X])
    z = gh[g, k, GH_Z] + f * (gh[g, k + 1, GH_Z] - gh[g, k, GH_Z])
    h = gh[g, k, GH_HEADING] + f * fs.wrap_pi(gh[g, k + 1, GH_HEADING] - gh[g, k, GH_HEADING])
    arc = gh[g, k, GH_ARC] + f * _wrap_arc(gh[g, k + 1, GH_ARC] - gh[g, k, GH_ARC], lap)
    if arc >= lap:
        arc -= lap
    elif arc < 0.0:
        arc += lap
    v = gh[g, k, GH_SPEED] + f * (gh[g, k + 1, GH_SPEED] - gh[g, k, GH_SPEED])
    cte = gh[g, k, GH_CTE] + f * (gh[g, k + 1, GH_CTE] - gh[g, k, GH_CTE])
    return x, z, h, gh[g, k, GH_SLIP], gh[g, k, GH_YAW], v, arc, cte


@njit(cache=True)
def _ghost_here(gh, g, k, arc, lap):
    """The sample where ghost g, before sample k, last passed this place along the line; -1 if it
    has not within CHASE_HISTORY samples."""
    j = k
    while j > 0 and k - j < CHASE_HISTORY:
        if _wrap_arc(gh[g, j - 1, GH_ARC] - arc, lap) <= 0.0 < _wrap_arc(gh[g, j, GH_ARC] - arc, lap):
            return j - 1
        j -= 1
    return -1


@njit(cache=True)
def _cars_overlap(x1, z1, h1, x2, z2, h2):
    """Two car bodies (CAR_FRONT_M, CAR_REAR_M, CAR_HALF_WIDTH_M round each centre) overlap."""
    half_len = 0.5 * (CAR_FRONT_M + CAR_REAR_M)
    shift = 0.5 * (CAR_FRONT_M - CAR_REAR_M)
    c1x = x1 + shift * math.cos(h1)
    c1z = z1 + shift * math.sin(h1)
    c2x = x2 + shift * math.cos(h2)
    c2z = z2 + shift * math.sin(h2)
    for a in range(4):
        h = h1 if a < 2 else h2
        if a % 2 == 0:
            ux, uz = math.cos(h), math.sin(h)
        else:
            ux, uz = -math.sin(h), math.cos(h)
        r1 = half_len * abs(math.cos(h1) * ux + math.sin(h1) * uz) + CAR_HALF_WIDTH_M * abs(math.cos(h1) * uz - math.sin(h1) * ux)
        r2 = half_len * abs(math.cos(h2) * ux + math.sin(h2) * uz) + CAR_HALF_WIDTH_M * abs(math.cos(h2) * uz - math.sin(h2) * ux)
        if abs((c2x - c1x) * ux + (c2z - c1z) * uz) > r1 + r2:
            return False
    return True


@njit(cache=True)
def _body_zone(x, z, h, px, pz):
    """Where point px, pz meets the body (CAR_FRONT_M, CAR_REAR_M, CAR_HALF_WIDTH_M) at x, z,
    heading h: the body's point nearest it is its nose (1), its tail (-1) or its side (0)."""
    c, sn = math.cos(h), math.sin(h)
    f = (px - x) * c + (pz - z) * sn
    f = max(-CAR_REAR_M, min(CAR_FRONT_M, f))
    if f >= CAR_FRONT_M - TOUCH_END_ZONE_M:
        return 1
    if f <= -CAR_REAR_M + TOUCH_END_ZONE_M:
        return -1
    return 0


@njit(cache=True)
def _touch_push(s, p, lx, lz, lh, lead_vx, lead_vz, c):
    """EnvConfig.chase_touch_push: an equal-mass collision with the lead at the point of this car's
    body nearest the lead's centre (TOUCH_RESTITUTION, no friction). This car's forward and sideways
    speed and yaw rate change; the lead takes the opposite impulse, which knocks it off its recorded
    run (counters c, C_LEAD_*) and kicks a yaw rate into it. Only while the two close on each other.
    Returns that yaw-rate kick, deg/s (0 when nothing happened)."""
    h = s[fs.S_HEADING]
    cs, sn = math.cos(h), math.sin(h)
    nx, nz = s[fs.S_X] - lx, s[fs.S_Z] - lz           # from the lead to this car
    dist = math.sqrt(nx * nx + nz * nz)
    if dist < 1e-6:
        return 0.0
    nx /= dist
    nz /= dist
    # contact point: this body's point nearest the lead's centre, relative to its centre
    f = (lx - s[fs.S_X]) * cs + (lz - s[fs.S_Z]) * sn
    l = -(lx - s[fs.S_X]) * sn + (lz - s[fs.S_Z]) * cs
    f = max(-CAR_REAR_M, min(CAR_FRONT_M, f))
    l = max(-CAR_HALF_WIDTH_M, min(CAR_HALF_WIDTH_M, l))
    rx, rz = f * cs - l * sn, f * sn + l * cs
    fwd, lat, w = s[fs.S_OWN_SPEED], s[fs.S_LATV], s[fs.S_YAW]
    vx = fwd * cs - lat * sn - w * rz
    vz = fwd * sn + lat * cs + w * rx
    lvx = lead_vx + c[C_LEAD_VX]
    lvz = lead_vz + c[C_LEAD_VZ]
    vn = (vx - lvx) * nx + (vz - lvz) * nz
    if vn >= 0.0:
        return 0.0                                    # already moving apart
    mass = (p[fs.P_FRONT_STATIC_LOAD_N] + p[fs.P_REAR_STATIC_LOAD_N]) / 9.80665
    inertia = p[fs.P_YAW_INERTIA_KGM2]
    rn = rx * nz - rz * nx
    # the same point seen from the lead's centre (the lead: this car's mass and inertia)
    qx, qz = s[fs.S_X] + rx - lx, s[fs.S_Z] + rz - lz
    qn = qx * nz - qz * nx
    j = -(1.0 + TOUCH_RESTITUTION) * vn / (2.0 / mass + rn * rn / inertia + qn * qn / inertia)
    dvx, dvz = j * nx / mass, j * nz / mass
    s[fs.S_OWN_SPEED] = max(0.0, fwd + dvx * cs + dvz * sn)
    s[fs.S_LATV] = lat - dvx * sn + dvz * cs
    s[fs.S_YAW] = w + rn * j / inertia
    # the lead: the opposite impulse
    c[C_LEAD_VX] -= dvx
    c[C_LEAD_VZ] -= dvz
    dw = -qn * j / inertia
    c[C_LEAD_W] += dw
    return abs(dw) * (180.0 / math.pi)


@njit(cache=True)
def _lead_offset_step(c, dt):
    """The lead's knock off its recorded run (C_LEAD_*) easing back to it: a critically damped
    spring at LEAD_RETURN_HZ (semi-implicit Euler)."""
    if c[C_LEAD_OX] == 0.0 and c[C_LEAD_OZ] == 0.0 and c[C_LEAD_OH] == 0.0 \
            and c[C_LEAD_VX] == 0.0 and c[C_LEAD_VZ] == 0.0 and c[C_LEAD_W] == 0.0:
        return
    w0 = 2.0 * math.pi * LEAD_RETURN_HZ
    _spring(c, C_LEAD_OX, C_LEAD_VX, LEAD_OFFSET_MAX_M, w0, dt)
    _spring(c, C_LEAD_OZ, C_LEAD_VZ, LEAD_OFFSET_MAX_M, w0, dt)
    _spring(c, C_LEAD_OH, C_LEAD_W, LEAD_OFFSET_MAX_RAD, w0, dt)


@njit(cache=True)
def _spring(c, o, v, lim, w0, dt):
    c[v] += (-w0 * w0 * c[o] - 2.0 * w0 * c[v]) * dt
    c[o] = max(-lim, min(lim, c[o] + c[v] * dt))
    if abs(c[o]) < 1e-4 and abs(c[v]) < 1e-3:
        c[o] = 0.0
        c[v] = 0.0


@njit(cache=True)
def _lead_offset_clear(c):
    for j in range(C_LEAD_OX, C_LEAD_KICK + 1):
        c[j] = 0.0


@njit(cache=True)
def _lead_offset(c, lx, lz, lh, larc, lap):
    """The lead where it is now: its recorded state plus the knock a push gave it (C_LEAD_*)."""
    ox, oz, oh = c[C_LEAD_OX], c[C_LEAD_OZ], c[C_LEAD_OH]
    if ox == 0.0 and oz == 0.0 and oh == 0.0:
        return lx, lz, lh, larc
    a = larc + ox * math.cos(lh) + oz * math.sin(lh)
    if a >= lap:
        a -= lap
    elif a < 0.0:
        a += lap
    return lx + ox, lz + oz, lh + oh, a


@njit(cache=True)
def _in_swing_zone(s, gh, g, n, k, t, rate, lx, lz, lh, lap):
    """True while the lead is swinging into a transition (its recorded heading turns more than
    SWING_ZONE_MIN_RAD within SWING_ZONE_AHEAD_S) and this car's body overlaps where the lead's body is
    about to be: the lead's car turned to that heading about a point near its front (the rear
    swings), at its place now."""
    pf = 0.5 * CAR_FRONT_M
    for m in range(len(SWING_ZONE_AHEAD_S)):
        tf = t + SWING_ZONE_AHEAD_S[m] * rate
        kf = _ghost_index(gh, g, n, tf, k)
        if kf < 0:
            return False
        fh = _lead_state(gh, g, kf, tf, lap)[2]
        k0 = _ghost_index(gh, g, n, t, k)
        if k0 < 0:
            return False
        dh = fs.wrap_pi(fh - _lead_state(gh, g, k0, t, lap)[2])
        if abs(dh) < SWING_ZONE_MIN_RAD:
            continue
        h2 = lh + dh
        cx = lx + pf * (math.cos(lh) - math.cos(h2))
        cz = lz + pf * (math.sin(lh) - math.sin(h2))
        if _cars_overlap(s[fs.S_X], s[fs.S_Z], s[fs.S_HEADING], cx, cz, h2):
            return True
    return False


@njit(cache=True)
def _corner(x, z, h, k, ox, oz):
    """Corner k (0 - 3) of a car body at x, z, heading h, as two numbers through ox, oz (arrays of 1)."""
    f = CAR_FRONT_M if k < 2 else -CAR_REAR_M
    w = CAR_HALF_WIDTH_M if k == 0 or k == 3 else -CAR_HALF_WIDTH_M
    c, sn = math.cos(h), math.sin(h)
    ox[0] = x + f * c - w * sn
    oz[0] = z + f * sn + w * c


@njit(cache=True)
def _outline_distance(x1, z1, h1, x2, z2, h2):
    """The distance between two car bodies' outlines (0 when they overlap)."""
    if _cars_overlap(x1, z1, h1, x2, z2, h2):
        return 0.0
    ax = np.zeros(1)
    az = np.zeros(1)
    bx = np.zeros(1)
    bz = np.zeros(1)
    px = np.zeros(1)
    pz = np.zeros(1)
    best = 1e9
    for side in range(2):
        xa, za, ha, xb, zb, hb = (x1, z1, h1, x2, z2, h2) if side == 0 else (x2, z2, h2, x1, z1, h1)
        for k in range(4):
            _corner(xa, za, ha, k, px, pz)
            for e in range(4):
                _corner(xb, zb, hb, e, ax, az)
                _corner(xb, zb, hb, (e + 1) % 4, bx, bz)
                ex, ez = bx[0] - ax[0], bz[0] - az[0]
                t = max(0.0, min(1.0, ((px[0] - ax[0]) * ex + (pz[0] - az[0]) * ez) / max(ex * ex + ez * ez, 1e-9)))
                dx, dz = px[0] - ax[0] - t * ex, pz[0] - az[0] - t * ez
                best = min(best, math.sqrt(dx * dx + dz * dz))
    return best


@njit(cache=True)
def _outline_gap(x, z, h, arc, lx, lz, lh, larc, lap):
    """The gap to the lead between the outlines, signed: negative once this car is the further along
    the line (see CHASE_BREATHE_M)."""
    dist = _outline_distance(x, z, h, lx, lz, lh)
    return dist if _wrap_arc(larc - arc, lap) >= 0.0 else -dist


@njit(cache=True)
def _breathe(gh, g, n, k, t):
    """0 - 1: how far the gap paid for is opened (CHASE_BREATHE_M) by the lead's transitions round
    its time t (sample k)."""
    lim = CHASE_TRANSITION_DEG * math.pi / 180.0
    side = 0.0
    j = k
    while j > 0 and gh[g, j, GH_T] > t - CHASE_BREATHE_AFTER_S - CHASE_BREATHE_EASE_S - 2.0:
        j -= 1
    since = 1e9
    until = 1e9
    while j < n and gh[g, j, GH_T] < t + CHASE_BREATHE_BEFORE_S + CHASE_BREATHE_EASE_S:
        sl = gh[g, j, GH_SLIP]
        if abs(sl) >= lim:
            now = 1.0 if sl > 0.0 else -1.0
            if side != 0.0 and now != side:
                dt = gh[g, j, GH_T] - t
                if dt <= 0.0:
                    since = -dt
                elif dt < until:
                    until = dt
            side = now
        j += 1
    b_before = (CHASE_BREATHE_BEFORE_S + CHASE_BREATHE_EASE_S - until) / CHASE_BREATHE_EASE_S
    b_after = (CHASE_BREATHE_AFTER_S + CHASE_BREATHE_EASE_S - since) / CHASE_BREATHE_EASE_S
    return max(0.0, min(1.0, max(b_before, b_after)))


@njit(cache=True)
def _inside(sp_pos, sp_next, sp_radius, point):
    """+1 / -1: the side of the line (cross-track error's sign) the course turns to at this point,
    0 on a straight (CHASE_INSIDE_RADIUS_M)."""
    if point < 0 or point >= sp_pos.shape[0] or sp_radius[point] > CHASE_INSIDE_RADIUS_M:
        return 0.0
    a = point
    b = a
    for _ in range(4):
        b = sp_next[b]
        if b < 0:
            return 0.0
    c = b
    for _ in range(4):
        c = sp_next[c]
        if c < 0:
            return 0.0
    h1 = math.atan2(sp_pos[b, 2] - sp_pos[a, 2], sp_pos[b, 0] - sp_pos[a, 0])
    h2 = math.atan2(sp_pos[c, 2] - sp_pos[b, 2], sp_pos[c, 0] - sp_pos[b, 0])
    turn = fs.wrap_pi(h2 - h1)
    return 1.0 if turn > 0.0 else (-1.0 if turn < 0.0 else 0.0)


@njit(cache=True)
def _lead_accel(gh, g, k, rate):
    """Ghost g's acceleration along its path at sample k, m/s^2, its clock running at rate."""
    k0 = max(0, k - LEAD_ACCEL_TICKS)
    if k <= k0:
        return 0.0
    return rate * rate * (gh[g, k, GH_SPEED] - gh[g, k0, GH_SPEED]) / max(gh[g, k, GH_T] - gh[g, k0, GH_T], 1e-3)


@njit(cache=True)
def _ghost_rate(c, el):
    """How fast the lead's clock runs at episode second el: CHASE_MISTAKE_RATE through its mistake."""
    if c[C_MISTAKE_LEN] > 0.0 and c[C_MISTAKE_AT] <= el < c[C_MISTAKE_AT] + c[C_MISTAKE_LEN]:
        return CHASE_MISTAKE_RATE
    return 1.0


@njit(cache=True)
def _ghost_clock_ahead(c, el, h):
    """Ghost seconds that pass over the next h seconds from episode second el (its mistake included)."""
    if c[C_MISTAKE_LEN] <= 0.0:
        return h
    a = max(el, c[C_MISTAKE_AT])
    b = min(el + h, c[C_MISTAKE_AT] + c[C_MISTAKE_LEN])
    slow = max(0.0, b - a)
    return h - slow * (1.0 - CHASE_MISTAKE_RATE)


@njit(cache=True)
def _chase_obs(s, c, obs, gh, gh_len, lap, dt, cte, rate):
    """The chase inputs (CHASE_OBS_SLOT) for a car with counters c: the lead as seen C_CHASE_DELAY late.
    rate: how fast the lead's clock runs now (_ghost_rate)."""
    g = int(c[C_GHOST]) - 1
    if g < 0 or g >= gh_len.shape[0] or math.isnan(s[S_ARC]):
        return
    t = max(0.0, c[C_GHOST_T] - c[C_CHASE_DELAY])
    k = _ghost_index(gh, g, gh_len[g], t, int(c[C_GHOST_K]))
    if k < 0:
        return
    lx, lz, lh, ls, ly, lv, larc, lcte = _lead_state(gh, g, k, t, lap)
    lx, lz, lh, larc = _lead_offset(c, lx, lz, lh, larc, lap)
    k0 = max(0, k - CHASE_LEAD_SPEED_TICKS)
    lv_line = lv
    if k > k0:
        lv_line = _wrap_arc(gh[g, k, GH_ARC] - gh[g, k0, GH_ARC], lap) / max(gh[g, k, GH_T] - gh[g, k0, GH_T], 1e-3)
    lv_line *= rate
    gap = _outline_gap(s[S_X], s[S_Z], s[S_HEADING], s[S_ARC], lx, lz, lh, larc, lap)
    closing = 0.0 if c[C_CHASE_GAP] < -1e8 else (c[C_CHASE_GAP] - gap) / max(dt, 1e-3)
    c[C_CHASE_GAP] = gap
    dx = lx - s[S_X]
    dz = lz - s[S_Z]
    ch = math.cos(s[S_HEADING])
    sh = math.sin(s[S_HEADING])
    k0 = CHASE_OBS_SLOT
    obs[k0] = 1.0
    obs[k0 + 1] = max(-1.0, min(3.0, gap / 20.0))
    obs[k0 + 2] = max(-1.0, min(3.0, gap / max(s[S_OWN_SPEED], 3.0)))
    obs[k0 + 3] = max(-3.0, min(3.0, (dx * ch + dz * sh) / 20.0))
    obs[k0 + 4] = max(-3.0, min(3.0, (dz * ch - dx * sh) / 20.0))
    obs[k0 + 5] = max(-3.0, min(3.0, closing / 10.0))
    obs[k0 + 6] = fs.wrap_pi(lh - s[S_HEADING]) / math.pi
    obs[k0 + 7] = ls / (math.pi / 2)
    obs[k0 + 8] = ly / 2.0
    obs[k0 + 9] = max(-3.0, min(3.0, (lcte - cte) / 5.0))
    j = _ghost_here(gh, g, k, s[S_ARC], lap)
    if j >= 0:
        obs[k0 + 10] = max(-3.0, min(3.0, (gh[g, j, GH_CTE] - cte) / 5.0))
        obs[k0 + 11] = gh[g, j, GH_SLIP] / (math.pi / 2)
    obs[k0 + 12] = c[C_CHASE_ASK]
    if c[C_CHASE_SHIFT] != 0.0:
        obs[5] = max(-3.0, min(3.0, (cte - c[C_CHASE_SHIFT]) / 15.0))
    kc = LEAD_CTRL_OBS_SLOT
    obs[kc] = gh[g, k, GH_STEER] / (math.pi / 4)
    obs[kc + 1] = gh[g, k, GH_PEDAL]
    obs[kc + 2] = gh[g, k, GH_BRAKE]
    obs[kc + 3] = max(-3.0, min(3.0, _lead_accel(gh, g, k, rate) / 5.0))
    kp = PLAN_OBS_SLOT
    plan = c[C_CHASE_PLAN] > 0.0
    obs[kp] = 1.0 if plan else 0.0
    for m in range(3):
        h = CHASE_PATH_AHEAD_S[m]
        if plan:
            tf = c[C_GHOST_T] + h
            kf = _ghost_index(gh, g, gh_len[g], tf, int(c[C_GHOST_K]))
            if kf < 0:
                kf = gh_len[g] - 2
                tf = gh[g, kf + 1, GH_T]
            fx, fz, fh, fslip, fy, fv, farc, fcte = _lead_state(gh, g, kf, tf, lap)
        else:
            farc = larc + lv_line * (h + c[C_CHASE_DELAY])
            fcte = lcte
            fslip = ls
        fgap = _wrap_arc(farc - s[S_ARC], lap) - CAR_FRONT_M - CAR_REAR_M
        obs[kp + 1 + 3 * m] = max(-1.0, min(3.0, fgap / 20.0))
        obs[kp + 2 + 3 * m] = max(-3.0, min(3.0, (fcte - cte) / 5.0))
        obs[kp + 3 + 3 * m] = fslip / (math.pi / 2)


@njit(cache=True)
def _step_one(i, states, mids, diags, actions, prev_act, counters, ep, params, rw, obs, rewards,
              terminated, truncated, final_obs, ep_out, rnd, env_cfg, episode_ticks,
              sp_dir, la_idx, la_min_radius, pace_ref,
              sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, sp_cum,
              tri_v, tri_surf, gmin, cell_size, dims, cell_start, cell_items,
                   rm_pos, rm_min, rm_cell, rm_dims, rm_start, rm_items, co, mk, tri_grip, gh, gh_len):
    """One environment step for car i: finish the current tick with the given action
    (step_post), score it, then start the next tick (step_pre) and build the next observation.
    A finished episode is reset in place; its last observation is kept in final_obs[i] and its
    statistics in ep_out[i]. counters: see N_COUNTERS.
    co, mk: the course edges and markers (see fast_sim.World). pace_ref: the course's reference
    speed per spline point, km/h (zeros = none; see course_pace_reference()). gh, gh_len: the
    ghost leaders and their lengths (record_ghosts.py; none = shape (0, 2, GH_COLS))."""
    s = states[i]
    p = params[i]
    d = diags[i]
    a0 = max(-1.0, min(1.0, actions[i, 0]))
    a1 = max(-1.0, min(1.0, actions[i, 1]))
    a2 = max(0.0, min(1.0, actions[i, 2]))
    lack = 1.0 - max(0.0, min(1.0, p[fs.P_SKILL]))     # d in SKILL_*: 0 at full skill
    if lack > 0.0 and rnd.shape[1] >= RND_COLS + 2:
        # worse hands: noise that wanders (unit variance) on a delayed reaction
        for j in range(2):
            z = (rnd[i, RND_COLS + j] - 0.5) * 3.4641016
            counters[i, 12 + j] = SKILL_NOISE_KEEP * counters[i, 12 + j] + math.sqrt(1.0 - SKILL_NOISE_KEEP ** 2) * z
        # a slower reaction: what is applied is what was asked SKILL_DELAY_TICKS x d ticks ago
        # (rounded), so the car is already further on when an input lands - corrections overshoot
        # and have to be corrected again, the busy hands of a weaker driver
        delay = int(SKILL_DELAY_TICKS * lack + 0.5)
        c0, c1, c2 = a0, a1, a2
        if delay >= 1 and counters[i, 0] >= delay:
            k = 14 if delay == 1 else 17
            a0, a1, a2 = counters[i, k], counters[i, k + 1], counters[i, k + 2]
        counters[i, 17], counters[i, 18], counters[i, 19] = counters[i, 14], counters[i, 15], counters[i, 16]
        counters[i, 14], counters[i, 15], counters[i, 16] = c0, c1, c2
        a0 = max(-1.0, min(1.0, a0 + SKILL_STEER_NOISE * lack * counters[i, 12]))
        a1 = max(-1.0, min(1.0, a1 + SKILL_PEDAL_NOISE * lack * counters[i, 13]))
    smooth_dial = s[fs.S_STYLE0 + 3]
    if smooth_dial > 0.0 and counters[i, 0] >= 1.0:
        a0 = prev_act[i, 0] + (1.0 - STYLE_SMOOTH_FILTER * smooth_dial) * (a0 - prev_act[i, 0])
    dt = mids[i, M_DT]
    fs.step_post(s, a0, a1, a2, p, d, mids[i], sp_pos, sp_radius, sp_length, sp_next, sp_prev,
                 sp_fwd, sp_cum, tri_v, tri_surf, gmin, cell_size, dims, cell_start, cell_items,
                   rm_pos, rm_min, rm_cell, rm_dims, rm_start, rm_items, co, mk, tri_grip)

    # ---- the car ahead (chase episodes) ----
    lap = sp_cum[sp_cum.shape[0] - 1] + sp_length[sp_length.shape[0] - 1]
    chasing = False
    contact = False
    gap = 0.0
    lead_q = 0.0
    lead_v = 0.0
    lead_vx = 0.0
    lead_vz = 0.0
    lx = 0.0
    lz = 0.0
    lh = 0.0
    swing = False
    spun = False
    lead_v_ahead = 0.0
    breathe = 0.0
    inside = 0.0
    lead_a = 0.0
    larc = 0.0
    lcte = 0.0
    here = -1
    g = int(counters[i, C_GHOST]) - 1
    if 0 <= g < gh_len.shape[0] and not math.isnan(s[S_ARC]):
        k = int(counters[i, C_GHOST_K])
        rate = _ghost_rate(counters[i], ep[i, E_TIME_S])
        t_g = counters[i, C_GHOST_T] + dt * rate
        k = _ghost_index(gh, g, gh_len[g], t_g, k)
        if k < 0:
            counters[i, C_GHOST] = 0.0
            _lead_offset_clear(counters[i])
        else:
            counters[i, C_GHOST_T] = t_g
            counters[i, C_GHOST_K] = k
            lx, lz, lh, ls, ly, lv, larc, lcte = _lead_state(gh, g, k, t_g, lap)
            _lead_offset_step(counters[i], dt)
            lx, lz, lh, larc = _lead_offset(counters[i], lx, lz, lh, larc, lap)
            gap = _outline_gap(s[S_X], s[S_Z], s[S_HEADING], s[S_ARC], lx, lz, lh, larc, lap)
            if gap < CHASE_LOST_M:
                counters[i, C_GHOST] = 0.0
                _lead_offset_clear(counters[i])
            else:
                chasing = True
                contact = _cars_overlap(s[S_X], s[S_Z], s[S_HEADING], lx, lz, lh)
                if not contact and (env_cfg[21] > 0.5 or rw[R_SWING_ZONE] > 0.0):
                    swing = _in_swing_zone(s, gh, g, gh_len[g], k, t_g, rate, lx, lz, lh, lap)
                lead_q = _drift_quality(abs(ls) * (180.0 / math.pi), rw)
                here = _ghost_here(gh, g, k, s[S_ARC], lap)
                k0 = max(0, k - CHASE_LEAD_SPEED_TICKS)
                if k > k0:
                    lead_v = _wrap_arc(gh[g, k, GH_ARC] - gh[g, k0, GH_ARC], lap) / max(gh[g, k, GH_T] - gh[g, k0, GH_T], 1e-3)
                lead_v *= rate
                kn = min(k + 1, gh_len[g] - 1)
                if kn > k:
                    span = max(gh[g, kn, GH_T] - gh[g, k, GH_T], 1e-3)
                    lead_vx = rate * (gh[g, kn, GH_X] - gh[g, k, GH_X]) / span
                    lead_vz = rate * (gh[g, kn, GH_Z] - gh[g, k, GH_Z]) / span
                lead_a = _lead_accel(gh, g, k, rate)
                lead_v_ahead = lead_v
                breathe = _breathe(gh, g, gh_len[g], k, t_g)
                inside = _inside(sp_pos, sp_next, sp_radius, int(d[fs.D_NearestPointId]))
                if counters[i, C_CHASE_PLAN] > 0.0:
                    k1 = k
                    while k1 + 1 < gh_len[g] and gh[g, k1, GH_T] < t_g + CHASE_PREVIEW_S:
                        k1 += 1
                    if k1 > k:
                        lead_v_ahead = rate * _wrap_arc(gh[g, k1, GH_ARC] - gh[g, k, GH_ARC], lap) / max(gh[g, k1, GH_T] - gh[g, k, GH_T], 1e-3)

    # ---- reward ----
    progress = max(-2.0, min(5.0, d[D_ProgressM]))
    abs_slip = abs(d[D_RealSlipAngleRad]) * (180.0 / math.pi)
    q = _drift_quality(abs_slip / ((1.0 - SKILL_ANGLE * lack) * _style_angle_scale(s)), rw)
    pace = s[fs.S_PACE]
    ref_point = max(0, min(pace_ref.shape[0] - 1, int(d[fs.D_NearestPointId])))
    ref_kmh = pace_ref[ref_point] if pace_ref.shape[0] == sp_pos.shape[0] else 0.0
    if p[fs.P_PACE_SCALE] > 0.0:
        ref_kmh *= p[fs.P_PACE_SCALE]
    # never more than the car's speed limit: on a long straight the course's reference runs up to
    # pace_model's 216 km/h ceiling, which no car limited to 72 - 88 km/h reaches, and the pace
    # error it sees there read 27% slow (Black Cat County, 2026-10-19). The plugin's UpdatePaceOver
    # asks the same.
    ask = CHASE_GAP_M[0] + counters[i, C_CHASE_ASK] * (CHASE_GAP_M[1] - CHASE_GAP_M[0])
    target = ask + CHASE_BREATHE_M * breathe        # the gap paid for (breathing)
    closing = 0.0
    if chasing:
        closing = progress / max(dt, 1e-3) - lead_v
    if chasing and pace > 0.0 and ref_kmh > 0.0:
        ref_ms = min(ref_kmh, s[fs.S_MAX_SPEED] * 3.6) / 3.6
        v = max(0.0, progress / max(dt, 1e-3))
        top = env_cfg[14] * env_cfg[19]
        v0 = max(1.0, IDM_FREE_SPEED * top * ref_ms)
        time_gap = env_cfg[16] if counters[i, C_CHASE_PLAN] > 0.0 else env_cfg[17]
        aim = target if counters[i, C_CHASE_PLAN] > 0.0 else ask
        s_star = max(0.0, aim + v * time_gap + v * (v - lead_v_ahead) / (2.0 * math.sqrt(IDM_ACCEL * IDM_BRAKE)))
        a_idm = IDM_ACCEL * (1.0 - (v / v0) ** 4 - (s_star / max(gap, 0.1)) ** 2)
        a_idm += IDM_LEAD_ACCEL_GAIN * lead_a
        a_idm = max(-3.0 * IDM_BRAKE, a_idm)
        pace = max(env_cfg[13] * env_cfg[20], min(top, (v + a_idm * env_cfg[18]) / ref_ms))
        s[fs.S_PACE] = pace
    asked_kmh = pace * min(ref_kmh, s[fs.S_MAX_SPEED] * 3.6)
    if s[fs.S_STYLE0 + 2] != 0.0 and asked_kmh > 0.0:
        asked_kmh = min(asked_kmh * (1.0 + STYLE_COMMIT_SHARE * s[fs.S_STYLE0 + 2]
                                     * _corner_entry(sp_radius, la_min_radius, ref_point)), s[fs.S_MAX_SPEED] * 3.6)
    if rw[R_PATH_PROGRESS] > 0.0 and co.shape[0] == sp_pos.shape[0]:
        path = max(0.7, min(1.4, 1.0 - co[ref_point, 10] * d[D_CrossTrackErrorM]))
        progress *= path
        asked_kmh = min(asked_kmh * math.sqrt(path), s[fs.S_MAX_SPEED] * 3.6)
    # while chasing, the asked speed is the IDM's suggestion to the frozen driver, not a target the
    # pay holds the car to: closing in past it is what the chase pay is for (chase_debug2 held ~9 m,
    # the IDM's own gap, because the pace pay charged every metre closer)
    paid_speed = asked_kmh if asked_kmh > 0.0 and not chasing else rw[R_PAID_SPEED]
    paid = progress
    if paid_speed > 0.0:
        paid = min(progress, paid_speed / 3.6 * dt)
    # the car's speed along the line and the speed asked of it, averaged over about the last
    # pace_average_s seconds
    speed_now = progress / max(dt, 1e-3)
    if counters[i, 0] == 0.0:
        counters[i, 8] = speed_now
        counters[i, 9] = asked_kmh / 3.6
        counters[i, 11] = 2.0
    else:
        k_avg = min(1.0, dt / max(rw[R_PACE_AVG], 1e-3))
        counters[i, 8] += (speed_now - counters[i, 8]) * k_avg
        counters[i, 9] += (asked_kmh / 3.6 - counters[i, 9]) * k_avg
    pace_over = counters[i, 8] / counters[i, 9] - 1.0 if counters[i, 9] > 0.5 else 0.0    # share too fast
    pay = 1.0           # share of the driving pay this tick earns
    if asked_kmh > 0.0 and pace_over != 0.0 and not chasing:
        cut = rw[R_PACE_OVER] if pace_over > 0.0 else rw[R_PACE_UNDER]
        pay = max(rw[R_PACE_MIN_PAY], 1.0 - (1.0 - rw[R_PACE_MIN_PAY]) * abs(pace_over) / max(cut, 1e-3))
    r = pay * rw[R_PROGRESS_W] * paid * (rw[R_GRIP_FRAC] + (1.0 - rw[R_GRIP_FRAC]) * q)
    swing_dial = s[fs.S_STYLE0 + 1]
    if swing_dial != 0.0 and abs_slip > rw[R_SLIP0]:
        deeper = max(-1.0, min(1.0, (abs_slip - STYLE_SWING_MID) / STYLE_SWING_SPAN))
        r += (pay * rw[R_PROGRESS_W] * paid * (1.0 - rw[R_GRIP_FRAC]) * STYLE_SWING_PAY * swing_dial
              * _line_tightness(sp_radius, int(d[fs.D_NearestPointId])) * deeper)
    push = d[D_CollisionPushOutM]
    if push > 0.0:
        r -= rw[R_PUSH_FLAT] + rw[R_PUSH_M] * min(push, 3.0)
    near = d[D_MinWallDistanceM] < rw[R_WALL_DIST]
    if near:
        r -= rw[R_WALL] * (1.0 - d[D_MinWallDistanceM] / rw[R_WALL_DIST])
    offroad = d[D_SurfaceUnderCar] != rw[R_TRACK_SURF]
    if offroad:
        r -= rw[R_OFFROAD]
    spinning = d[D_UncontrolledSpinRecovering] > 0.5
    if spinning:
        r -= rw[R_SPIN]
    overrun = course_overrun_m(d[D_CrossTrackErrorM], int(d[fs.D_NearestPointId]), rw[R_COURSE_MARGIN], co,
                               sp_pos.shape[0])
    offcourse = overrun > 0.0
    if offcourse:
        r -= rw[R_OFFCOURSE] + rw[R_OFFCOURSE_M] * min(overrun, 10.0)
    touching = marker_contact(s[S_X], s[S_Z], s[S_HEADING], mk) + 1      # 0 = none
    new_hit = touching > 0 and float(touching) != counters[i, 3]
    if new_hit:
        r -= rw[R_MARKER_HIT]
    counters[i, 3] = float(touching)
    # linked drift: counters[4] = seconds the chain has lasted, [5] = seconds since last sliding,
    # [6] = the side it was last sliding to
    slip_signed = d[D_RealSlipAngleRad] * (180.0 / math.pi)
    sliding = abs_slip >= rw[R_CHAIN_SLIP]
    transition = False
    side = 0.0
    if sliding:
        side = 1.0 if slip_signed > 0.0 else -1.0
        # a transition: sliding again, the other way, with the chain still alive
        transition = counters[i, 6] != 0.0 and side != counters[i, 6] and counters[i, 4] > 0.0
        counters[i, 6] = side
        counters[i, 5] = 0.0
        counters[i, 4] += dt
    else:
        counters[i, 5] += dt
        if counters[i, 5] > rw[R_CHAIN_GRACE]:
            counters[i, 4] = 0.0
        elif counters[i, 4] > 0.0:
            counters[i, 4] += dt
    if counters[i, 4] > 0.0 and progress > 0.0:
        r += pay * rw[R_CHAIN_BONUS] * (1.0 - SKILL_CHAIN * lack) * paid * min(1.0, counters[i, 4] / rw[R_CHAIN_FULL])
    # the drift line: the rear axle's distance inside the zone edge at this point of the course
    in_zone = False
    zone_filled = False
    point = int(d[fs.D_NearestPointId])
    if co.shape[0] == sp_pos.shape[0] and 0 <= point < co.shape[0] and co[point, 7] != 0.0:
        in_zone = True
        j = 2 if co[point, 7] > 0.0 else 4
        k = 4 if co[point, 7] > 0.0 else 2
        in_x = co[point, k] - co[point, j]
        in_z = co[point, k + 1] - co[point, j + 1]
        width = math.sqrt(in_x * in_x + in_z * in_z)
        rear_x = s[S_X] - p[fs.P_DIST_CG_REAR_M] * math.cos(s[S_HEADING])
        rear_z = s[S_Z] - p[fs.P_DIST_CG_REAR_M] * math.sin(s[S_HEADING])
        depth = ((rear_x - co[point, j]) * in_x + (rear_z - co[point, j + 1]) * in_z) / max(width, 1e-6)
        fill = 0.0
        if 0.0 <= depth <= rw[R_ZONE_DEPTH]:
            fill = 1.0
            zone_filled = abs_slip >= SLIDE_MIN_DEG
        elif depth > rw[R_ZONE_DEPTH] and rw[R_ZONE_REACH] > 0.0:
            fill = max(0.0, 1.0 - (depth - rw[R_ZONE_DEPTH]) / rw[R_ZONE_REACH])
        if paid > 0.0:
            r += pay * rw[R_ZONE_BONUS] * (1.0 - lack) * paid * q * fill
    held = co.shape[0] == sp_pos.shape[0] and 0 <= point < co.shape[0] and co[point, 8] != 0.0
    wrong_side = held and not (sliding and slip_signed * co[point, 8] < 0.0)
    if wrong_side:
        r -= rw[R_WRONG_SIDE] * dt
    if held and transition:
        r -= rw[R_SIDE_CHANGE]
    counters[i, 10] += dt
    weave = False
    if transition:
        turn = co[point, 9] if co.shape[0] == sp_pos.shape[0] and 0 <= point < co.shape[0] else 0.0
        weave = (turn != 0.0 and side != turn) or (counters[i, 10] < rw[R_WEAVE_GAP] and turn == counters[i, 11])
        counters[i, 10] = 0.0
        counters[i, 11] = turn
    if weave:
        r -= rw[R_WEAVE]
    counters[i, 21] += dt
    swing = False
    yaw_degs = s[S_YAW] * (180.0 / math.pi)
    if abs(yaw_degs) >= rw[R_SWING_RATE]:
        way = 1.0 if yaw_degs > 0.0 else -1.0
        turn = co[point, 9] if co.shape[0] == sp_pos.shape[0] and 0 <= point < co.shape[0] else 0.0
        if counters[i, 20] != 0.0 and way != counters[i, 20] and counters[i, 21] < rw[R_SWING_WINDOW]:
            swing = not (turn == way and turn != counters[i, 22])
        counters[i, 20] = way
        counters[i, 21] = 0.0
        counters[i, 22] = turn
    if swing:
        r -= rw[R_SWING]
    in_band = False
    slip_diff = 0.0
    line_diff = 0.0
    counters[i, C_CHASE_SHIFT] = 0.0
    if chasing:
        if inside != 0.0:
            counters[i, C_CHASE_SIDE] = inside
        line_inside = CHASE_INSIDE_M * inside
        if rw[R_CHASE_SLOT] > 0.0:
            fade = max(0.0, min(1.0, 1.0 - (target - CHASE_GAP_M[0]) / CHASE_SLOT_FADE_M))
            line_inside = rw[R_CHASE_SLOT] * fade * counters[i, C_CHASE_SIDE]
            if rw[R_CHASE_LINE_SHIFT] > 0.0:
                counters[i, C_CHASE_SHIFT] = lcte + line_inside
            d_arc = _wrap_arc(larc - target - (s[S_ARC] + CAR_FRONT_M), lap)
            d_cte = lcte + line_inside - d[D_CrossTrackErrorM]
            off = math.sqrt(d_arc * d_arc + d_cte * d_cte)
            near_pay = math.exp(-(off / CHASE_SLOT_SIGMA_M) ** 2)
            in_band = off <= 1.0
        else:
            off = abs(gap - target)
            if gap <= target:
                near_pay = max(0.0, gap / target)
            else:
                near_pay = max(0.0, 1.0 - max(0.0, gap - target - 0.5) / rw[R_CHASE_FAR])
            in_band = off <= 1.0
        if contact:
            near_pay = 0.0          # no chase pay while touching (chase_contact_ends 0 lets it go on)
            in_band = False
        moved = max(paid, 0.0)
        q_c = q
        if rw[R_CHASE_SWITCH_PAY] > 0.0:
            q_c = max(q, breathe)
            lead_q = max(lead_q, breathe)
        r += rw[R_CHASE_PROX] * moved * q_c * lead_q * near_pay
        if here >= 0:
            slip_diff = abs(slip_signed - gh[g, here, GH_SLIP] * (180.0 / math.pi))
            line_diff = abs(d[D_CrossTrackErrorM] - (gh[g, here, GH_CTE] + line_inside))
            if near_pay > 0.0:
                fit = 1.0 - max(0.0, slip_diff - rw[R_CHASE_SLIP_FREE]) / max(rw[R_CHASE_SLIP_ZERO] - rw[R_CHASE_SLIP_FREE], 1e-3)
                r += rw[R_CHASE_ANGLE] * moved * q_c * max(0.0, fit)
                fit = 1.0 - max(0.0, line_diff - rw[R_CHASE_LINE_FREE]) / max(rw[R_CHASE_LINE_ZERO] - rw[R_CHASE_LINE_FREE], 1e-3)
                r += rw[R_CHASE_LINE] * moved * max(0.0, fit)
        if rw[R_CHASE_GAIN] > 0.0 and counters[i, C_CHASE_OFF] >= 0.0:
            r += rw[R_CHASE_GAIN] * (counters[i, C_CHASE_OFF] - off)
        counters[i, C_CHASE_OFF] = off
        if contact and counters[i, C_CONTACT] == 0.0:
            r -= rw[R_CHASE_CONTACT] + rw[R_CHASE_REAR_END] * max(0.0, closing) ** 2
        if contact and env_cfg[21] > 0.5:
            # the push (both cars). The lead's upset = the largest yaw rate the touch has put into it;
            # a light touch (under R_LEAD_UPSET_FREE) costs nothing more, past it each deg/s costs,
            # and R_LEAD_SPIN_DEGS is a spin: penalty, and the lead is gone.
            if counters[i, C_CONTACT] == 0.0:
                counters[i, C_LEAD_KICK] = 0.0
            _touch_push(s, p, lx, lz, lh, lead_vx, lead_vz, counters[i])
            upset = abs(counters[i, C_LEAD_W]) * (180.0 / math.pi)
            was = counters[i, C_LEAD_KICK]
            if upset > was:
                over_was = max(0.0, was - rw[R_LEAD_UPSET_FREE])
                over = max(0.0, min(upset, rw[R_LEAD_SPIN_DEGS]) - rw[R_LEAD_UPSET_FREE])
                r -= rw[R_LEAD_UPSET] * (over - over_was)
                counters[i, C_LEAD_KICK] = upset
                ep[i, E_LEAD_KICK] += upset - was
                if was <= rw[R_LEAD_UPSET_FREE] < upset:
                    ep[i, E_LEAD_UPSETS] += 1.0
                if was < rw[R_LEAD_SPIN_DEGS] <= upset:
                    r -= rw[R_LEAD_SPIN]
                    ep[i, E_LEAD_SPINS] += 1.0
                    spun = True
        if swing:
            r -= rw[R_SWING_ZONE] * dt
    front_over = abs(d[fs.D_FrontSlipAngleDeg]) - rw[R_FRONT_SLIP_FREE]
    if front_over > 0.0:
        r -= rw[R_FRONT_SLIP_PEN] * front_over
    da0 = a0 - prev_act[i, 0]
    da1 = a1 - prev_act[i, 1]
    turned_back = 0.0
    if da0 * counters[i, 7] < 0.0:
        turned_back = min(abs(da0), abs(counters[i, 7]))
        r -= rw[R_STEER_REVERSAL] * (1.0 - SKILL_STEER * lack) * turned_back
    if da0 != 0.0:
        counters[i, 7] = da0
    da2 = a2 - prev_act[i, 2]
    r -= rw[R_ACT_RATE] * (1.0 - SKILL_STEER * lack) * (da0 * da0 + da1 * da1 + da2 * da2)
    prev_act[i, 0] = a0
    prev_act[i, 1] = a1
    prev_act[i, 2] = a2

    # ---- termination ----
    counters[i, 0] += 1.0
    counters[i, 1] = counters[i, 1] + 1.0 if offroad else 0.0
    counters[i, 2] = counters[i, 2] + 1.0 if d[D_ProgressM] < 0.1 else 0.0
    reason = 0.0
    if d[D_SurfaceUnderCar] == SURF_NONE:
        reason = 5.0
    elif abs(d[D_CrossTrackErrorM]) > rw[R_MAX_CTE]:
        reason = 1.0
    elif abs_slip > rw[R_MAX_SLIP]:
        reason = 2.0
    elif counters[i, 1] >= rw[R_OFFROAD_LIMIT]:
        reason = 3.0
    elif counters[i, 2] >= rw[R_STALL_LIMIT]:
        reason = 4.0
    elif contact and rw[R_CHASE_CONTACT_ENDS] > 0.5:
        reason = 6.0
    # a NaN fails every comparison above, so a car whose state or reward went non-finite would
    # never end and its observations would poison the trainer's running normalisation (fresh2 went
    # NaN at 28M ticks): end it and start the car afresh
    blown = not math.isfinite(r)
    for k in (fs.S_X, fs.S_Y, fs.S_Z, fs.S_HEADING, fs.S_YAW, fs.S_LATV, fs.S_OWN_SPEED,
              fs.S_LAST_STEER, fs.S_PACE):
        if not math.isfinite(s[k]):
            blown = True
    if blown:
        r = 0.0
        reason = 7.0
    term = reason > 0.0
    if term:
        r -= rw[R_TERMINAL]
    trunc = (not term) and counters[i, 0] >= episode_ticks
    rewards[i] = r
    terminated[i] = term
    truncated[i] = trunc

    # ---- episode statistics ----
    e = ep[i]
    e[E_RETURN] += r
    e[E_LENGTH] += 1.0
    e[E_PROGRESS] += d[D_ProgressM]
    e[E_ABS_SLIP_DEG] += abs_slip
    if 20.0 <= abs_slip <= 50.0:
        e[E_DRIFT_TICKS] += 1.0
    if SLIDE_MIN_DEG <= abs_slip <= SLIDE_MAX_DEG:
        e[E_SLIDE_TICKS] += 1.0
        if abs_slip >= HIGH_ANGLE_MIN_DEG:
            e[E_HIGH_ANGLE_TICKS] += 1.0
    if push > 0.0:
        e[E_PUSHOUT_TICKS] += 1.0
        e[E_PUSHOUT_M] += push
    if offroad:
        e[E_OFFROAD_TICKS] += 1.0
    if offcourse:
        e[E_OFFCOURSE_TICKS] += 1.0
    if new_hit:
        e[E_MARKER_HITS] += 1.0
    e[E_CHAIN_S] += counters[i, 4]
    if in_zone:
        e[E_ZONE_TICKS] += 1.0
        if zone_filled:
            e[E_ZONE_FILLED_TICKS] += 1.0
    if turned_back > STEER_REVERSAL_MIN:
        e[E_STEER_REVERSALS] += 1.0
    if front_over > 0.0:
        e[E_FRONT_SLIDING_TICKS] += 1.0
    if held:
        e[E_HELD_TICKS] += 1.0
        if wrong_side:
            e[E_WRONG_SIDE_TICKS] += 1.0
    point = max(0, min(sp_pos.shape[0] - 1, int(d[fs.D_NearestPointId])))
    if co.shape[0] == sp_pos.shape[0]:
        on_straight = co[point, 6] > 0.5
    else:
        on_straight = sp_radius[point] > STRAIGHT_RADIUS_M
    if on_straight:
        e[E_STRAIGHT_TICKS] += 1.0
        e[E_STRAIGHT_M] += max(0.0, d[D_ProgressM])
        if abs_slip >= 20.0:
            e[E_STRAIGHT_DRIFT_TICKS] += 1.0
        if transition:
            e[E_STRAIGHT_TRANSITIONS] += 1.0
    if spinning:
        e[E_SPIN_TICKS] += 1.0
    e[E_SPEED_KMH] += d[D_SpeedKmh]
    e[E_ABS_CTE] += abs(d[D_CrossTrackErrorM])
    if near:
        e[E_NEARWALL_TICKS] += 1.0
    if d[D_SteerSaturated] > 0.5:
        e[E_STEER_SAT_TICKS] += 1.0
    e[E_TIME_S] += dt
    e[E_PACE_TARGET] = pace
    # a new pace part-way through (EnvConfig.pace_change_s), from the next tick on
    if pace > 0.0 and env_cfg[15] > 0.0 and rnd[i, 11] < dt / env_cfg[15]:
        s[fs.S_PACE] = env_cfg[13] + rnd[i, 12] * (env_cfg[14] - env_cfg[13])
    if asked_kmh > 0.0:
        e[E_PACE_ERROR] += pace_over
        e[E_PACE_ABS_ERROR] += abs(pace_over)
    if weave:
        e[E_WEAVES] += 1.0
    if swing:
        e[E_SWINGS] += 1.0
    # the brake applied, not asked for: DisableBrakes (pedal mode) ignores the brake action
    a2_applied = 0.0 if (p[fs.P_EXT_REAR_FRICTION_CIRCLE] > 0.5 and p[fs.P_EXT_NO_BRAKES] > 0.5) else a2
    if a2_applied >= BRAKE_STAT_MIN:
        e[E_BRAKE_TICKS] += 1.0
    e[E_BRAKE_SUM] += a2_applied
    if chasing:
        e[E_CHASE_TICKS] += 1.0
        e[E_CHASE_GAP] += gap
        if in_band:
            e[E_CHASE_BAND_TICKS] += 1.0
        if abs_slip >= SLIDE_MIN_DEG:
            e[E_CHASE_DRIFT_TICKS] += 1.0
        if here >= 0:
            e[E_CHASE_HERE_TICKS] += 1.0
            e[E_CHASE_SLIP_DIFF] += slip_diff
            e[E_CHASE_LINE_DIFF] += line_diff
        if contact and counters[i, C_CONTACT] == 0.0:
            e[E_CONTACTS] += 1.0
            e[E_CONTACT_CLOSING] += max(0.0, closing)
            if closing < TAP_CLOSING_MS:
                e[E_CONTACT_TAPS] += 1.0
            mine = _body_zone(s[S_X], s[S_Z], s[S_HEADING], lx, lz)
            theirs = _body_zone(lx, lz, lh, s[S_X], s[S_Z])
            if mine == 1 and theirs == -1:
                e[E_CONTACT_REAR_END] += 1.0
            elif mine == 0 and theirs == 0:
                e[E_CONTACT_DOOR] += 1.0
            elif mine == 1 and theirs == 0:
                e[E_CONTACT_NOSE_SIDE] += 1.0
            counters[i, C_TOUCH_T] = 1.0 + e[E_TIME_S]
        if contact:
            e[E_CONTACT_TICKS] += 1.0
        if swing:
            e[E_SWING_ZONE_TICKS] += 1.0
    if counters[i, C_TOUCH_T] > 0.0:
        since = e[E_TIME_S] - (counters[i, C_TOUCH_T] - 1.0)
        if (s[fs.S_SPIN_RECOVERING] > 0.5 or (reason > 0.0 and reason != 6.0)) and since <= TOUCH_CRASH_WINDOW_S:
            e[E_TOUCH_THEN_CRASH] += 1.0
            counters[i, C_TOUCH_T] = 0.0
        elif since > TOUCH_CRASH_WINDOW_S:
            counters[i, C_TOUCH_T] = 0.0
    if contact:
        counters[i, C_CONTACT] += 1.0
        if counters[i, C_CONTACT] * dt >= CHASE_CONTACT_LOST_S:
            e[E_CONTACT_CRASHES] += 1.0
            counters[i, C_GHOST] = 0.0          # a crash: the lead is gone
            counters[i, C_CONTACT] = 0.0
            _lead_offset_clear(counters[i])
    else:
        counters[i, C_CONTACT] = 0.0
    if spun:
        counters[i, C_GHOST] = 0.0              # the push spun the lead: it is gone
        counters[i, C_CONTACT] = 0.0
        _lead_offset_clear(counters[i])

    # ---- start the next tick, build its observation ----
    ndt = _sample_dt(rnd[i, 0], rnd[i, 1], env_cfg, dt)
    fs.step_pre(s, ndt, p, mids[i], sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd)
    build_obs(s, mids[i], prev_act[i], p, obs[i], sp_dir, la_idx, la_min_radius, co,
              pace_over if asked_kmh > 0.0 else 0.0)
    _chase_obs(s, counters[i], obs[i], gh, gh_len, lap, ndt, mids[i, M_CTE], _ghost_rate(counters[i], ep[i, E_TIME_S]))

    if term or trunc:
        for j in range(obs.shape[1]):
            final_obs[i, j] = obs[i, j]
        e[E_TERMINATED] = 1.0 if term else 0.0
        e[E_REASON] = reason
        for j in range(ep.shape[1]):
            ep_out[i, j] = e[j]
        k = _reset_one(i, states, counters, prev_act, ep, rnd[i, 2], rnd[i, 3], rnd[i, 4], rnd[i, 5], rnd[i, 8], rnd[i, 9], rnd[i, 10],
                       env_cfg, sp_pos, sp_dir)
        u = (rnd[i, 8] - env_cfg[8]) / max(env_cfg[ENV_CFG_DRIFT_START], 1e-9)
        if rnd[i, 8] >= env_cfg[8] and u < 1.0:
            _drift_start(s, prev_act[i], p, k, u, rnd[i, 4], env_cfg, pace_ref, sp_pos, sp_dir, sp_length, sp_next)
            # the ghost draw reuses the reset's own uniforms, their low digits so it is not tied to them
            r_g = rnd[i, 9] * 997.0 - math.floor(rnd[i, 9] * 997.0)
            if r_g < env_cfg[ENV_CFG_DRIFT_START + 4]:
                r_t = rnd[i, 10] * 991.0 - math.floor(rnd[i, 10] * 991.0)
                _ghost_start(s, prev_act[i], p, r_g / max(env_cfg[ENV_CFG_DRIFT_START + 4], 1e-9), r_t,
                             gh, gh_len, sp_pos, sp_dir, sp_cum)
        ndt = _sample_dt(rnd[i, 6], rnd[i, 7], env_cfg, 0.049)
        fs.step_pre(s, ndt, p, mids[i], sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd)
        build_obs(s, mids[i], prev_act[i], p, obs[i], sp_dir, la_idx, la_min_radius, co, 0.0)


@njit(cache=True, parallel=True)
def priv_batch(states, mids, counters, ep, gh, gh_len, lap, priv):
    """The privileged critic's inputs (PRIV_NAMES) for every car, as things stand now."""
    for i in prange(states.shape[0]):
        for j in range(N_PRIV):
            priv[i, j] = 0.0
        s = states[i]
        c = counters[i]
        g = int(c[C_GHOST]) - 1
        if g < 0 or g >= gh_len.shape[0] or math.isnan(s[S_ARC]):
            continue
        t = c[C_GHOST_T]
        k = _ghost_index(gh, g, gh_len[g], t, int(c[C_GHOST_K]))
        if k < 0:
            continue
        el = ep[i, E_TIME_S]
        rate = _ghost_rate(c, el)
        cte = mids[i, M_CTE]
        lx, lz, lh, ls, ly, lv, larc, lcte = _lead_state(gh, g, k, t, lap)
        lx, lz, lh, larc = _lead_offset(c, lx, lz, lh, larc, lap)
        gap = _outline_gap(s[S_X], s[S_Z], s[S_HEADING], s[S_ARC], lx, lz, lh, larc, lap)
        b = _breathe(gh, g, gh_len[g], k, t)
        target = CHASE_GAP_M[0] + c[C_CHASE_ASK] * (CHASE_GAP_M[1] - CHASE_GAP_M[0]) + CHASE_BREATHE_M * b
        k0 = max(0, k - CHASE_LEAD_SPEED_TICKS)
        v = lv
        if k > k0:
            v = _wrap_arc(gh[g, k, GH_ARC] - gh[g, k0, GH_ARC], lap) / max(gh[g, k, GH_T] - gh[g, k0, GH_T], 1e-3)
        priv[i, 0] = 1.0
        priv[i, 1] = max(-1.0, min(3.0, gap / 20.0))
        priv[i, 2] = max(-3.0, min(3.0, (gap - target) / 5.0))
        priv[i, 3] = b
        priv[i, 4] = v * rate / 25.0
        priv[i, 5] = ls / (math.pi / 2)
        priv[i, 6] = max(-3.0, min(3.0, (lcte - cte) / 5.0))
        for m in range(3):
            tf = t + _ghost_clock_ahead(c, el, CHASE_PATH_AHEAD_S[m])
            kf = _ghost_index(gh, g, gh_len[g], tf, k)
            if kf < 0:
                kf = gh_len[g] - 2
                tf = gh[g, kf + 1, GH_T]
            fx, fz, fh, fslip, fy, fv, farc, fcte = _lead_state(gh, g, kf, tf, lap)
            fgap = _wrap_arc(farc - s[S_ARC], lap) - CAR_FRONT_M - CAR_REAR_M
            priv[i, 7 + 3 * m] = max(-1.0, min(3.0, fgap / 20.0))
            priv[i, 8 + 3 * m] = max(-3.0, min(3.0, (fcte - cte) / 5.0))
            priv[i, 9 + 3 * m] = fslip / (math.pi / 2)
        if c[C_MISTAKE_LEN] > 0.0 and el < c[C_MISTAKE_AT] + c[C_MISTAKE_LEN]:
            priv[i, 16] = 1.0


@njit(cache=True)
def _box_gap(x1, z1, h1, x2, z2, h2, half_len, half_wid):
    """The distance between two equal car bodies, half_len x half_wid about their positions (0 when
    they overlap)."""
    best = 1e9
    apart = False
    for side in range(2):
        xa, za, ha, xb, zb, hb = (x1, z1, h1, x2, z2, h2) if side == 0 else (x2, z2, h2, x1, z1, h1)
        ca, sa = math.cos(ha), math.sin(ha)
        cb, sb = math.cos(hb), math.sin(hb)
        fwd_lo = left_lo = 1e9
        fwd_hi = left_hi = -1e9
        for k in range(4):                  # a's corners in b's frame: distance from b's body
            f = half_len if k < 2 else -half_len
            w = half_wid if k % 2 == 0 else -half_wid
            px = xa + f * ca - w * sa - xb
            pz = za + f * sa + w * ca - zb
            fwd = px * cb + pz * sb
            left = -px * sb + pz * cb
            fwd_lo, fwd_hi = min(fwd_lo, fwd), max(fwd_hi, fwd)
            left_lo, left_hi = min(left_lo, left), max(left_hi, left)
            best = min(best, math.hypot(max(0.0, abs(fwd) - half_len), max(0.0, abs(left) - half_wid)))
        if fwd_lo > half_len or fwd_hi < -half_len or left_lo > half_wid or left_hi < -half_wid:
            apart = True
    return best if apart else 0.0


@njit(cache=True)
def follow_state(x, z, h, slip, speed, brake, lx, lz, lh, gh, g, k, t, out):
    """FOLLOW_NAMES for a car at x, z, heading h (rad), with this slip (rad), speed (m/s) and brake,
    behind a lead now at lx, lz, lh whose recorded run is gh[g], at its time t (sample k)."""
    out[:] = 0.0
    if speed < FOLLOW_MIN_MS or gh[g, k, GH_SPEED] < FOLLOW_MIN_MS:
        return
    gap = _box_gap(x, z, h, lx, lz, lh, FOLLOW_HALF_LENGTH_M, FOLLOW_HALF_WIDTH_M)
    if gap > FOLLOW_MAX_GAP_M:
        return
    best = 1e18
    j = k
    near = k
    while j >= 0 and gh[g, j, GH_T] >= t - FOLLOW_LOOK_S:
        d2 = (gh[g, j, GH_X] - x) ** 2 + (gh[g, j, GH_Z] - z) ** 2
        if d2 < best:
            best, near = d2, j
        j -= 1
    # nearest to where the lead is now = not behind it; to the oldest spot = not on its path
    if near >= k or near <= j + 1 or best > FOLLOW_MAX_SIDE_M ** 2:
        return
    a, b = max(0, near - 2), min(k, near + 2)
    dx, dz = gh[g, b, GH_X] - gh[g, a, GH_X], gh[g, b, GH_Z] - gh[g, a, GH_Z]
    n = math.hypot(dx, dz)
    if n < 0.1:
        return
    lead_slip = gh[g, near, GH_SLIP]
    turn = 1.0 if lead_slip >= 0.0 else -1.0        # a drifting car's nose points into the turn
    left = (dx * (z - gh[g, near, GH_Z]) - dz * (x - gh[g, near, GH_X])) / n
    out[0] = 1.0
    out[1] = gap
    out[2] = turn * left
    out[3] = turn * fs.wrap_pi(slip - lead_slip) * (180.0 / math.pi)
    out[4] = max(0.0, min(1.0, brake))


@njit(cache=True, parallel=True)
def follow_batch(states, diags, prev_act, counters, gh, gh_len, lap, follow):
    """FOLLOW_NAMES for every car, as things stand now (0s with no lead)."""
    for i in prange(states.shape[0]):
        follow[i, :] = 0.0
        s = states[i]
        c = counters[i]
        g = int(c[C_GHOST]) - 1
        if g < 0 or g >= gh_len.shape[0] or math.isnan(s[S_ARC]):
            continue
        t = c[C_GHOST_T]
        k = _ghost_index(gh, g, gh_len[g], t, int(c[C_GHOST_K]))
        if k < 0:
            continue
        lx, lz, lh, ls, ly, lv, larc, lcte = _lead_state(gh, g, k, t, lap)
        lx, lz, lh, larc = _lead_offset(c, lx, lz, lh, larc, lap)
        follow_state(s[S_X], s[S_Z], s[S_HEADING], diags[i, D_RealSlipAngleRad], diags[i, fs.D_SpeedKmh] / 3.6,
                     prev_act[i, 2], lx, lz, lh, gh, g, k, t, follow[i])


@njit(cache=True, parallel=True)
def step_batch(states, mids, diags, actions, prev_act, counters, ep, params, rw, obs, rewards,
               terminated, truncated, final_obs, ep_out, rnd, env_cfg, episode_ticks,
               sp_dir, la_idx, la_min_radius, pace_ref,
               sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, sp_cum,
               tri_v, tri_surf, gmin, cell_size, dims, cell_start, cell_items,
                   rm_pos, rm_min, rm_cell, rm_dims, rm_start, rm_items, co, mk, tri_grip, gh, gh_len):
    """_step_one for every car. Cars are independent, so the loop runs across CPU cores."""
    for i in prange(states.shape[0]):
        _step_one(i, states, mids, diags, actions, prev_act, counters, ep, params, rw, obs, rewards,
                  terminated, truncated, final_obs, ep_out, rnd, env_cfg, episode_ticks,
                  sp_dir, la_idx, la_min_radius, pace_ref,
                  sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, sp_cum,
                  tri_v, tri_surf, gmin, cell_size, dims, cell_start, cell_items,
                   rm_pos, rm_min, rm_cell, rm_dims, rm_start, rm_items, co, mk, tri_grip, gh, gh_len)


@njit(cache=True)
def _reset_and_observe(i, states, mids, prev_act, counters, ep, params, obs, rnd, env_cfg, sp_dir, la_idx,
                       la_min_radius, sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, co):
    _reset_one(i, states, counters, prev_act, ep, rnd[i, 2], rnd[i, 3], rnd[i, 4], rnd[i, 5], rnd[i, 8], rnd[i, 9], rnd[i, 10],
               env_cfg, sp_pos, sp_dir)
    ndt = _sample_dt(rnd[i, 6], rnd[i, 7], env_cfg, 0.049)
    fs.step_pre(states[i], ndt, params[i], mids[i], sp_pos, sp_radius, sp_length, sp_next,
                sp_prev, sp_fwd)
    build_obs(states[i], mids[i], prev_act[i], params[i], obs[i], sp_dir,
              la_idx, la_min_radius, co, 0.0)


@njit(cache=True)
def reset_batch(states, mids, prev_act, counters, ep, params, obs, rnd, env_cfg, sp_dir, la_idx,
                la_min_radius, sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, co):
    for i in range(states.shape[0]):
        _reset_and_observe(i, states, mids, prev_act, counters, ep, params, obs, rnd, env_cfg, sp_dir, la_idx,
                           la_min_radius, sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, co)


if _TARGET == 'cuda':
    # GPU entry points: one thread per car, each running the same _step_one / _reset_and_observe
    # device functions the CPU loops above call.
    from numba import cuda as _cuda

    @_cuda.jit
    def step_kernel(states, mids, diags, actions, prev_act, counters, ep, params, rw, obs, rewards,
                    terminated, truncated, final_obs, ep_out, rnd, env_cfg, episode_ticks,
                    sp_dir, la_idx, la_min_radius, pace_ref,
                    sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, sp_cum,
                    tri_v, tri_surf, gmin, cell_size, dims, cell_start, cell_items,
                   rm_pos, rm_min, rm_cell, rm_dims, rm_start, rm_items, co, mk, tri_grip, gh, gh_len):
        i = _cuda.grid(1)
        if i < states.shape[0]:
            _step_one(i, states, mids, diags, actions, prev_act, counters, ep, params, rw, obs, rewards,
                      terminated, truncated, final_obs, ep_out, rnd, env_cfg, episode_ticks,
                      sp_dir, la_idx, la_min_radius, pace_ref,
                      sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, sp_cum,
                      tri_v, tri_surf, gmin, cell_size, dims, cell_start, cell_items,
                   rm_pos, rm_min, rm_cell, rm_dims, rm_start, rm_items, co, mk, tri_grip, gh, gh_len)

    @_cuda.jit
    def reset_kernel(states, mids, prev_act, counters, ep, params, obs, rnd, env_cfg, sp_dir, la_idx,
                     la_min_radius, sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, co):
        i = _cuda.grid(1)
        if i < states.shape[0]:
            _reset_and_observe(i, states, mids, prev_act, counters, ep, params, obs, rnd, env_cfg, sp_dir, la_idx,
                               la_min_radius, sp_pos, sp_radius, sp_length, sp_next, sp_prev, sp_fwd, co)


def finalize_episode_stats(raw):
    """Raw per-episode accumulators (n, EP_SIZE) -> dict of per-episode arrays in EP_NAMES units."""
    raw = np.atleast_2d(raw)
    L = np.maximum(raw[:, E_LENGTH], 1.0)
    prog = raw[:, E_PROGRESS]
    return {
        'return': raw[:, E_RETURN],
        'length': raw[:, E_LENGTH],
        'progress_m': prog,
        'mean_abs_slip_deg': raw[:, E_ABS_SLIP_DEG] / L,
        'drift_fraction': raw[:, E_DRIFT_TICKS] / L,
        'pushout_tick_fraction': raw[:, E_PUSHOUT_TICKS] / L,
        'pushout_m_per_100m': 100.0 * raw[:, E_PUSHOUT_M] / np.maximum(prog, 1.0),
        'pushout_m': raw[:, E_PUSHOUT_M],
        'offroad_fraction': raw[:, E_OFFROAD_TICKS] / L,
        'spin_recovery_fraction': raw[:, E_SPIN_TICKS] / L,
        'mean_speed_kmh': raw[:, E_SPEED_KMH] / L,
        'mean_abs_cte_m': raw[:, E_ABS_CTE] / L,
        'near_wall_fraction': raw[:, E_NEARWALL_TICKS] / L,
        'steer_saturated_fraction': raw[:, E_STEER_SAT_TICKS] / L,
        'sim_seconds': raw[:, E_TIME_S],
        'terminated_early': raw[:, E_TERMINATED],
        'end_reason': raw[:, E_REASON],
        'offcourse_fraction': raw[:, E_OFFCOURSE_TICKS] / L,
        'marker_hits_per_min': 60.0 * raw[:, E_MARKER_HITS] / np.maximum(raw[:, E_TIME_S], 1e-9),
        'marker_hits': raw[:, E_MARKER_HITS],
        'straight_drift_fraction': raw[:, E_STRAIGHT_DRIFT_TICKS] / np.maximum(raw[:, E_STRAIGHT_TICKS], 1.0),
        'straight_transitions_per_100m': 100.0 * raw[:, E_STRAIGHT_TRANSITIONS] / np.maximum(raw[:, E_STRAIGHT_M], 1.0),
        'mean_chain_s': raw[:, E_CHAIN_S] / L,
        'slide_fraction': raw[:, E_SLIDE_TICKS] / L,
        'high_angle_fraction': raw[:, E_HIGH_ANGLE_TICKS] / L,
        'zone_fill_fraction': raw[:, E_ZONE_FILLED_TICKS] / np.maximum(raw[:, E_ZONE_TICKS], 1.0),
        'steer_reversals_per_s': raw[:, E_STEER_REVERSALS] / np.maximum(raw[:, E_TIME_S], 1e-9),
        'front_sliding_fraction': raw[:, E_FRONT_SLIDING_TICKS] / L,
        'wrong_side_fraction': raw[:, E_WRONG_SIDE_TICKS] / np.maximum(raw[:, E_HELD_TICKS], 1.0),
        'pace': raw[:, E_PACE_TARGET],                  # the pace asked (a fraction of the reference), last tick
        'pace_error_pct': 100.0 * raw[:, E_PACE_ERROR] / L,   # mean % the averaged speed was above the asked; 0 with no pace
        # mean % off the asked speed either way: the one to watch over a range of paces, where the
        # signed mean can sit near 0 with every pace missed (too fast when slow is asked, too slow
        # when fast is)
        'pace_abs_error_pct': 100.0 * raw[:, E_PACE_ABS_ERROR] / L,
        'brake_fraction': raw[:, E_BRAKE_TICKS] / L,
        'mean_brake': raw[:, E_BRAKE_SUM] / L,
        'weaves_per_min': 60.0 * raw[:, E_WEAVES] / np.maximum(raw[:, E_TIME_S], 1e-9),
        'swings_per_min': 60.0 * raw[:, E_SWINGS] / np.maximum(raw[:, E_TIME_S], 1e-9),
        # chase episodes: share of ticks with a lead; of those, inside the asked gap +-1 m, the mean
        # gap, sliding 20 deg or more; where the lead's past was found at this car's spot, the mean
        # slip-angle and line difference to it; contacts (each ends the episode)
        'chase_fraction': raw[:, E_CHASE_TICKS] / L,
        'chase_in_band_fraction': raw[:, E_CHASE_BAND_TICKS] / np.maximum(raw[:, E_CHASE_TICKS], 1.0),
        'chase_mean_gap_m': raw[:, E_CHASE_GAP] / np.maximum(raw[:, E_CHASE_TICKS], 1.0),
        'chase_slip_diff_deg': raw[:, E_CHASE_SLIP_DIFF] / np.maximum(raw[:, E_CHASE_HERE_TICKS], 1.0),
        'chase_line_diff_m': raw[:, E_CHASE_LINE_DIFF] / np.maximum(raw[:, E_CHASE_HERE_TICKS], 1.0),
        'contacts': raw[:, E_CONTACTS],
        # per touch: closing speed when it started (m/s), share under TAP_CLOSING_MS, seconds in
        # contact, share that lasted CHASE_CONTACT_LOST_S (a crash: the lead is lost)
        'contact_closing_ms': raw[:, E_CONTACT_CLOSING] / np.maximum(raw[:, E_CONTACTS], 1.0),
        'contact_taps': raw[:, E_CONTACT_TAPS],
        'contact_s': raw[:, E_CONTACT_TICKS] * raw[:, E_TIME_S] / np.maximum(raw[:, E_LENGTH], 1.0),
        'contact_crashes': raw[:, E_CONTACT_CRASHES],
        # where touches landed (TOUCH_END_ZONE_M), and touches followed within TOUCH_CRASH_WINDOW_S
        # by a spin-out or the episode ending
        'contact_rear_end': raw[:, E_CONTACT_REAR_END],
        'contact_door': raw[:, E_CONTACT_DOOR],
        'contact_nose_side': raw[:, E_CONTACT_NOSE_SIDE],
        'touch_then_crash': raw[:, E_TOUCH_THEN_CRASH],
        'lead_upsets': raw[:, E_LEAD_UPSETS],
        'lead_spins': raw[:, E_LEAD_SPINS],
        'swing_zone_fraction': raw[:, E_SWING_ZONE_TICKS] / np.maximum(raw[:, E_CHASE_TICKS], 1.0),
        'lead_kick_degs': raw[:, E_LEAD_KICK] / np.maximum(raw[:, E_CONTACTS], 1.0),
        'chase_drift_fraction': raw[:, E_CHASE_DRIFT_TICKS] / np.maximum(raw[:, E_CHASE_TICKS], 1.0),
    }


# ----------------------------------------------------------------------------------------
# Python-facing environment
# ----------------------------------------------------------------------------------------
def spline_lookahead_tables(world):
    """Per spline point: its direction angle, the point index LOOKAHEAD_M metres further on, and
    the tightest radius within the next MIN_RADIUS_WINDOW_M. Cheap to rebuild identically in C#
    at plugin start-up (walk NextId, accumulate Length)."""
    n = len(world.sp_pos)
    sp_dir = np.arctan2(world.sp_fwd[:, 2], world.sp_fwd[:, 0])
    la_idx = np.zeros((n, N_LOOK), dtype=np.int64)
    la_min_radius = np.zeros(n)
    for i in range(n):
        for j, dist in enumerate(LOOKAHEAD_M):
            cur, acc = i, 0.0
            while acc + world.sp_length[cur] <= dist and world.sp_next[cur] >= 0:
                acc += world.sp_length[cur]
                cur = world.sp_next[cur]
            la_idx[i, j] = cur
        cur, acc, mr = i, 0.0, world.sp_radius[i]
        while acc < MIN_RADIUS_WINDOW_M and world.sp_next[cur] >= 0:
            acc += world.sp_length[cur]
            cur = world.sp_next[cur]
            mr = min(mr, world.sp_radius[cur])
        la_min_radius[i] = mr
    return sp_dir, la_idx, la_min_radius


RND_COLS = 13      # uniforms per car per step: [0,1] next tick length, [2..5,8,9,10] reset, [6,7] tick length after a reset,
                   # [11,12] a new pace mid-episode


ENV_CFG_SLIDING_GRIP_LOW = 11      # indices into env_cfg_vector()
ENV_CFG_PACE_LOW = 13
ENV_CFG_DRIFT_START = 22
ENV_CFG_STYLE = 27                 # style_share, style_range, then the 4 style_fixed dials


def env_cfg_vector(cfg):
    """EnvConfig -> the flat vector the compiled kernels read."""
    return np.array([cfg.spawn_lateral_m, cfg.spawn_heading_rad, cfg.max_speed_kmh_low, cfg.max_speed_kmh_high,
                     1.0 if cfg.randomise_dt else 0.0, cfg.hitch_probability, cfg.long_after_short_probability,
                     cfg.long_after_long_probability, cfg.recovery_start_fraction, cfg.recovery_lateral_m,
                     cfg.recovery_heading_rad, cfg.rear_sliding_grip_low, cfg.rear_sliding_grip_high,
                     cfg.pace_low, cfg.pace_high, cfg.pace_change_s, cfg.chase_time_gap_s,
                     cfg.chase_time_gap_blind_s, cfg.chase_response_s, cfg.chase_pace_max, cfg.chase_pace_min,
                     1.0 if cfg.chase_touch_push else 0.0, cfg.drift_start_fraction,
                     cfg.drift_start_transition_share, cfg.drift_start_slip_low_deg, cfg.drift_start_slip_high_deg,
                     cfg.drift_start_ghost_share, cfg.style_share, cfg.style_range]
                    + [float(v) for v in (tuple(cfg.style_fixed) + (0.0,) * N_STYLE_OBS)[:N_STYLE_OBS]])


def ghost_arrays(world):
    """The world's ghost leaders (world.ghosts, (n, ticks, GH_COLS); record_ghosts.py) and their
    lengths, as the compiled step takes them; none = an empty set."""
    g = getattr(world, 'ghosts', None)
    if g is None or len(g) == 0:
        return np.zeros((0, 2, GH_COLS)), np.zeros(0, dtype=np.int64)
    g = np.ascontiguousarray(g, dtype=np.float64)
    if g.shape[2] < GH_COLS:
        g = np.concatenate([g, np.zeros(g.shape[:2] + (GH_COLS - g.shape[2],))], axis=2)
    return g, np.full(len(g), g.shape[1], dtype=np.int64)


def load_ghosts(tracks_dir, track, speeds=(1.0,)):
    """<track>_ghosts.npz from the track's folder (record_ghosts.py), or None; with speeds, every
    ghost once at each of those shares of its speed (scale_ghosts)."""
    import track_files as tf
    path = os.path.join(tf.folder(tracks_dir, track), f'{track}_ghosts.npz')
    if not os.path.exists(path):
        return None
    g = np.load(path)['ghosts']
    return np.concatenate([scale_ghosts(g, r) for r in speeds]) if tuple(speeds) != (1.0,) else g


def load_ghost_kinds(tracks_dir, track, speeds=(1.0,)):
    """A label per ghost of load_ghosts(tracks_dir, track, speeds): what drove it ('bot pace 0.90
    skill 0.5', 'public <recording> car 4 (<model>)', 'telemetria <recording>'), with ' x<speed>'
    when replayed at another share of its speed. Files from before the labels were saved get
    guess_ghost_kinds()."""
    import track_files as tf
    path = os.path.join(tf.folder(tracks_dir, track), f'{track}_ghosts.npz')
    if not os.path.exists(path):
        return None
    f = np.load(path)
    kinds = [str(k) for k in f['kinds']] if 'kinds' in f.files else guess_ghost_kinds(f['ghosts'])
    if tuple(speeds) == (1.0,):
        return kinds
    return [k + (f' x{r:g}' if r != 1.0 else '') for r in speeds for k in kinds]


def guess_ghost_kinds(g):
    """Labels for a ghost file saved without them. A recorded human (telemetry_ghosts.py) is sampled
    on an even clock (its --tick); a bot (record_ghosts.py) on the simulator's uneven server-like
    ticks. Bots in record_ghosts.py's default layout (paces 0.85 / 0.9 / 0.95 x skills 1.0 / 0.5 x 16
    cars, in that order, first in the file) get their pace and skill, marked '?' as inferred."""
    g = np.asarray(g)
    n = len(g)
    dt = np.diff(g[:, :50, GH_T], axis=1)
    even = (np.ptp(dt, axis=1) < 1e-6) & (dt[:, 0] > 0)
    kinds = ['recorded human ?' if e else 'bot ?' for e in even]
    bots = int(np.argmax(even)) if even.any() else n
    if bots == 96 and not even[:96].any():
        kinds[:96] = [f'bot pace {p:.2f} skill {s:.1f} ?' for p in (0.85, 0.9, 0.95) for s in (1.0, 0.5)
                      for _ in range(16)]
    return kinds


def lead_traits(g):
    """How a ghost drives, from its own samples: mean km/h, share sliding over 20 deg, worst distance
    from the AI line (m), share braking (brake input over 0.2), steering reversals a minute, and its
    95th-percentile yaw acceleration (deg/s2) - the last two a measure of how jerky it is."""
    t = g[:, GH_T]
    ok = np.r_[True, np.diff(t) > 0]
    g, t = g[ok], t[ok]
    minutes = max((t[-1] - t[0]) / 60.0, 1e-9)
    steer = g[:, GH_STEER]
    s = np.sign(np.round(steer, 3))
    s = s[s != 0]
    reversals = int(np.sum(s[1:] != s[:-1])) / minutes
    yaw_acc = np.abs(np.diff(g[:, GH_YAW]) / np.maximum(np.diff(t), 1e-3))
    return (float(np.mean(g[:, GH_SPEED])) * 3.6, float(np.mean(np.abs(g[:, GH_SLIP]) > np.radians(20.0))),
            float(np.max(np.abs(g[:, GH_CTE]))), float(np.mean(g[:, GH_BRAKE] > 0.2)), reversals,
            float(np.degrees(np.quantile(yaw_acc, 0.95))) if len(yaw_acc) else 0.0)


# Curated leads (train_ppo_gpu.py --curated-leads): the leads a chaser practises behind decide how
# often it hits them and whether it learns to hang back (GT Sophy, Wurman et al. 2022: a curated
# opponent mix; Sony AI: erratic opponents teach "learned helplessness"). Our chase_report --by-lead
# (2026-11-02) found the hits come from a few kinds: recorded humans driving far off the line (SP)
# and slow bots braking hard with busy steering (Klutch). Those are "hard" leads: kept, but drawn
# only a set share of the time instead of in proportion to how many there are.
HARD_LEAD_OFF_LINE_M = 6.0         # 95th percentile of |cross-track| from the AI line
HARD_LEAD_BRAKE_SHARE = 0.4        # share of samples with the brake over 0.2
HARD_LEAD_REVERSALS_MIN = 30.0     # steering reversals a minute


def hard_lead_reasons(g, off_line_m=HARD_LEAD_OFF_LINE_M, brake_share=HARD_LEAD_BRAKE_SHARE,
                      reversals_min=HARD_LEAD_REVERSALS_MIN):
    """Why ghost g is a hard lead ('off line 9.1 m', 'brake 62%', '41 reversals/min'), [] if it is not.
    Off line uses the 95th percentile so one glitched sample does not decide it."""
    t = g[:, GH_T]
    ok = np.r_[True, np.diff(t) > 0]
    off = float(np.quantile(np.abs(g[ok, GH_CTE]), 0.95))
    _, _, _, brake, rev, _ = lead_traits(g)
    why = []
    if off > off_line_m:
        why.append(f'off line {off:.1f} m')
    if brake > brake_share:
        why.append(f'brake {brake:.0%}')
    if rev > reversals_min:
        why.append(f'{rev:.0f} reversals/min')
    return why


def curated_lead_weights(ghosts, hard_share, keep_easy=(), **limits):
    """Draw weights for a track's ghost leaders (summing to 1): the hard leads (hard_lead_reasons)
    together get hard_share of the draws (0 = never drawn), the rest share what is left equally.
    keep_easy: indices never counted hard (self-play slots, re-recorded from the learner). With no
    hard leads, or no easy ones, every lead is equally likely. Returns (weights, hard mask)."""
    n = len(ghosts)
    hard = np.array([bool(hard_lead_reasons(ghosts[i], **limits)) for i in range(n)], dtype=bool)
    hard[list(keep_easy)] = False
    nh = int(hard.sum())
    if nh == 0 or nh == n:
        return np.full(n, 1.0 / max(n, 1)), hard
    w = np.where(hard, hard_share / nh, (1.0 - hard_share) / (n - nh))
    return w / w.sum(), hard


def scale_ghosts(g, r):
    """Ghosts driving the same path at r times their speed: their clock runs 1 / r as long, speeds and
    yaw rates are r times as large. A tandem lead drives under the chaser's limit, so a chaser has
    speed in hand to close up with; leads recorded at the car's own limit leave it none."""
    g = np.array(g, dtype=np.float64)
    if r == 1.0:
        return g
    g[:, :, GH_T] /= r
    g[:, :, GH_SPEED] *= r
    g[:, :, GH_YAW] *= r
    return g


def surface_under(world, x, y, z):
    """The ground's surface code directly under (x, z), from 3 m above y (fast_sim.surface_below) -
    the same probe fast_sim.step_post uses for D_SurfaceUnderCar."""
    return int(fs.surface_below(x, y + 3.0, z, 12.0, *world.ray_arrays()))


def track_surface_code(world):
    codes = [surface_under(world, p[0], p[1], p[2]) for p in world.sp_pos]
    return float(np.bincount(codes, minlength=5).argmax())


class DriftVecEnv:
    def __init__(self, world, n_envs=64, env_config=None, reward_config=None, seed=0):
        self.world = world
        self.W = world.arrays()
        self.n = n_envs
        # its own copy: the trainer walks some settings (set_chase_gap_low) and must not move the
        # evaluation's with them
        self.cfg = replace(env_config) if env_config is not None else EnvConfig()
        self.rcfg = reward_config or RewardConfig()
        if self.rcfg.wall_proximity_distance_m > fs.WALL_PROXIMITY_RANGE_M:
            raise ValueError(f"wall_proximity_distance_m above fast_sim.WALL_PROXIMITY_RANGE_M ({fs.WALL_PROXIMITY_RANGE_M} m)")
        self.rw = self.rcfg.vector()
        if self.rw[R_TRACK_SURF] < 0:
            self.rw[R_TRACK_SURF] = track_surface_code(world)
        self.rng = np.random.default_rng(seed)
        self.sp_dir, self.la_idx, self.la_min_radius = spline_lookahead_tables(world)
        # the course's reference speed per point for paces (course_pace_reference(); set on the world by
        # the trainer); a car with a pace on a world without one is asked for nothing
        ref = getattr(world, 'pace_ref', None)
        self.pace_ref = np.ascontiguousarray(ref if ref is not None else np.zeros(len(world.sp_pos)), dtype=np.float64)
        self.gh, self.gh_len = ghost_arrays(world)
        self.chase_join = np.full(n_envs, -1.0)
        # which ghost each car chases this episode (-1: none yet), and at an episode's end the one it
        # chased (evaluate()'s 'ghost', for reports by lead)
        self.chase_ghost = np.full(n_envs, -1, dtype=np.int64)
        self.ghost_out = np.full(n_envs, -1, dtype=np.int64)
        self.lap = float(world.sp_cum[-1] + world.sp_length[-1])
        self.base_params = fs.make_params()
        apply_plugin_settings(self.base_params, self.cfg.plugin_settings)
        self.params = np.tile(self.base_params, (n_envs, 1))
        self.car_index = np.zeros(n_envs, dtype=np.int64)       # which car_pool entry each drives
        self.env_cfg = env_cfg_vector(self.cfg)
        self.states = np.zeros((n_envs, STATE_SIZE))
        self.mids = np.zeros((n_envs, MID_SIZE))
        self.diags = np.zeros((n_envs, DIAG_SIZE))
        self.prev_act = np.zeros((n_envs, ACT_SIZE))
        self.counters = np.zeros((n_envs, N_COUNTERS))
        self.ep = np.zeros((n_envs, EP_SIZE))
        self.obs = np.zeros((n_envs, OBS_SIZE))
        self.rewards = np.zeros(n_envs)
        self.terminated = np.zeros(n_envs, dtype=np.bool_)
        self.truncated = np.zeros(n_envs, dtype=np.bool_)
        self.final_obs = np.zeros((n_envs, OBS_SIZE))
        self.ep_out = np.zeros((n_envs, EP_SIZE))
        # the privileged critic's inputs (EnvConfig.privileged): now, and for a car whose episode just
        # ended, as they were at its last observation but one (the step resets the car before they can
        # be read; a tick apart, near enough for the time-limit bootstrap)
        self.priv = np.zeros((n_envs, N_PRIV))
        self.final_priv = np.zeros((n_envs, N_PRIV))
        self.follow = np.zeros((n_envs, N_FOLLOW))      # EnvConfig.follow

    def _randomise_grip(self, idx):
        for share, names in ((self.cfg.dr_axle_grip, ('DR_FRONT_GRIP_SCALE', 'DR_REAR_GRIP_SCALE')),
                             (self.cfg.dr_peak_slip, ('DR_FRONT_PEAK_SLIP_SCALE', 'DR_REAR_PEAK_SLIP_SCALE'))):
            if share > 0.0:
                for name in names:
                    self.params[idx, fs.P[name]] = 1.0 + self.rng.uniform(-share, share, size=len(idx))
        if self.cfg.dr_surface_grip > 0.0:
            self.params[idx, fs.P['SURFACE_GRIP_DEV_SCALE']] = \
                1.0 + self.rng.uniform(-self.cfg.dr_surface_grip, self.cfg.dr_surface_grip, size=len(idx))
        g = self.cfg.grip_randomisation
        if g <= 0.0:
            return
        scale = 1.0 + self.rng.uniform(-g, g, size=len(idx))
        for name in ('LAT_FRONT_PEAK_FRICTION', 'LAT_REAR_PEAK_FRICTION'):
            if self.cfg.car_pool:
                base = np.array([self.cfg.car_pool[k].get(name, self.base_params[fs.P[name]]) for k in self.car_index[idx]])
            else:
                base = self.base_params[fs.P[name]]
            self.params[idx, fs.P[name]] = base * scale

    def _draw_cars(self, idx):
        """A car from the pool for each of these environments (car_pool), varied."""
        pool = self.cfg.car_pool
        if not pool:
            return
        picks = self.rng.integers(0, len(pool), size=len(idx))
        mass_r, power_r = self.cfg.car_mass_randomisation, self.cfg.car_power_randomisation
        for i, k in zip(idx, picks):
            row = self.params[i]
            for name, value in pool[k].items():
                row[fs.P[name]] = value
            if mass_r > 0.0:
                m = 1.0 + self.rng.uniform(-mass_r, mass_r)
                for name in ('FRONT_STATIC_LOAD_N', 'REAR_STATIC_LOAD_N', 'YAW_INERTIA_KGM2'):
                    row[fs.P[name]] *= m
            if power_r > 0.0:
                row[fs.P_ENGINE_FORCE_00:fs.P_ENGINE_FORCE_00 + fs.ENGINE_CURVE_POINTS] *= \
                    1.0 + self.rng.uniform(-power_r, power_r)
            self.car_index[i] = k

    def _draw_skill(self, idx):
        if self.cfg.skill_low >= 1.0 and self.cfg.skill_high >= 1.0:
            return
        self.params[idx, fs.P_SKILL] = self.rng.uniform(self.cfg.skill_low, self.cfg.skill_high, size=len(idx))

    def _start_chases(self, idx):
        """EnvConfig.chase_share of these cars, just reset, get a ghost leader: it pulls in ahead
        of the car CHASE_JOIN_S into the episode (_join_chases)."""
        self.chase_join[idx] = -1.0
        self.chase_ghost[idx] = -1
        if self.cfg.chase_share <= 0.0 or len(self.gh_len) == 0:
            return
        idx = idx[self.rng.random(len(idx)) < self.cfg.chase_share]
        self.chase_join[idx] = self.rng.uniform(*CHASE_JOIN_S, size=len(idx))

    def _join_chases(self):
        """Each car whose leader is due pulls one in ahead of it: a little ahead of its nose, or with
        EnvConfig.chase_scenarios one of CHASE_SCENARIOS."""
        due = np.nonzero((self.chase_join >= 0.0) & (self.counters[:, 0] * self.mids[:, M_DT] >= self.chase_join))[0]
        self.chase_join[due] = -1.0
        for i in due:
            if np.isnan(self.states[i, S_ARC]):
                continue
            lw = getattr(self.world, 'lead_weights', None)       # --curated-leads
            if lw is not None and len(lw) == len(self.gh_len):
                g = int(self.rng.choice(len(self.gh_len), p=lw))
            else:
                g = int(self.rng.integers(len(self.gh_len)))
            ghost = self.gh[g, :self.gh_len[g]]
            k = int(fs.world_to_spline(self.states[i, S_X], self.states[i, S_Y], self.states[i, S_Z],
                                       self.world.sp_pos))
            scenario = int(self.rng.choice(4, p=CHASE_SCENARIOS)) if self.cfg.chase_scenarios else 0
            if scenario == 1:
                ahead = self.rng.uniform(*CHASE_CATCHUP_M) + CAR_FRONT_M + CAR_REAR_M
            elif scenario == 2:
                ahead = self.rng.uniform(*CHASE_ALONGSIDE_M)
            else:
                ahead = self.rng.uniform(*CHASE_START_M) + CAR_FRONT_M + CAR_REAR_M
            target = (self.world.sp_cum[k] + ahead) % self.lap
            # a pass of that spot, early enough in the ghost's run to leave most of an episode
            early = ghost[:max(2, len(ghost) - self.cfg.episode_ticks // 2)]
            d = (early[:, GH_ARC] - target + 0.5 * self.lap) % self.lap - 0.5 * self.lap
            hit = np.nonzero((d[:-1] <= 0.0) & (d[1:] > 0.0))[0]
            if scenario == 2:
                # alongside: where the lead changes direction soon after, and the bodies clear
                ok = []
                for j in hit:
                    t0 = ghost[j, GH_T]
                    sl = ghost[:, GH_SLIP]
                    w = np.nonzero((ghost[:, GH_T] >= t0) & (ghost[:, GH_T] <= t0 + CHASE_ALONGSIDE_TRANSITION_S[1]))[0]
                    big = w[np.abs(sl[w]) >= np.radians(CHASE_TRANSITION_DEG)]
                    if len(big) < 2 or not np.any(np.diff(np.sign(sl[big])) != 0):
                        continue
                    flip = big[1:][np.diff(np.sign(sl[big])) != 0][0]
                    if ghost[flip, GH_T] - t0 < CHASE_ALONGSIDE_TRANSITION_S[0]:
                        continue
                    if _outline_distance(self.states[i, S_X], self.states[i, S_Z], self.states[i, S_HEADING],
                                         ghost[j, GH_X], ghost[j, GH_Z], ghost[j, GH_HEADING]) < 0.3:
                        continue
                    ok.append(j)
                if not ok:
                    scenario = 0
                    target = (self.world.sp_cum[k] + self.rng.uniform(*CHASE_START_M) + CAR_FRONT_M + CAR_REAR_M) % self.lap
                    d = (early[:, GH_ARC] - target + 0.5 * self.lap) % self.lap - 0.5 * self.lap
                    hit = np.nonzero((d[:-1] <= 0.0) & (d[1:] > 0.0))[0]
                else:
                    hit = np.array(ok)
            if len(hit) == 0:
                continue
            j = int(hit[self.rng.integers(len(hit))])
            c = self.counters[i]
            c[C_GHOST] = g + 1
            self.chase_ghost[i] = g
            c[C_GHOST_T] = ghost[j, GH_T]
            c[C_GHOST_K] = j
            c[C_CHASE_ASK] = self._chase_ask()
            c[C_CHASE_DELAY] = self.rng.uniform(*CHASE_DELAY_S)
            c[C_CHASE_GAP] = -1e9
            c[C_CHASE_PLAN] = 1.0 if self.rng.random() < CHASE_PLAN_SHARE else 0.0
            c[C_MISTAKE_AT] = 0.0
            c[C_MISTAKE_LEN] = 0.0
            c[C_CHASE_OFF] = -1.0
            c[C_CHASE_SIDE] = 0.0
            if scenario == 3:
                c[C_MISTAKE_AT] = self.ep[i, E_TIME_S] + self.rng.uniform(*CHASE_MISTAKE_AFTER_S)
                c[C_MISTAKE_LEN] = self.rng.uniform(*CHASE_MISTAKE_S)

    def _chase_ask(self):
        """One episode's asked gap, 0 - 1 over CHASE_GAP_M (EnvConfig.chase_gap_crowd)."""
        low, high = self.cfg.chase_gap_low, self.cfg.chase_gap_high
        if not self.cfg.chase_gap_crowd:
            return self.rng.uniform(low, high)
        return crowd_ask(self.cfg.chase_gap_crowd, low, high, self.rng.random())

    def _rnd(self):
        """The step's uniforms; two more per car (the noise of a lower skill) only when skill is
        drawn, so a run without it draws exactly the numbers it always did."""
        rnd = self.rng.random((self.n, RND_COLS))
        if self.cfg.skill_low < 1.0 or self.cfg.skill_high < 1.0:
            rnd = np.concatenate([rnd, self.rng.random((self.n, 2))], axis=1)
        return rnd

    def reset(self):
        self._draw_skill(np.arange(self.n))
        self._draw_cars(np.arange(self.n))
        self._randomise_grip(np.arange(self.n))
        rnd = self.rng.random((self.n, RND_COLS))
        reset_batch(self.states, self.mids, self.prev_act, self.counters, self.ep, self.params,
                    self.obs, rnd, self.env_cfg, self.sp_dir, self.la_idx, self.la_min_radius,
                    *self.W[:6], self.W[20])
        self._start_chases(np.arange(self.n))
        return self.obs.copy()

    def step(self, actions):
        """Returns obs, reward, terminated, truncated, info. Auto-resets finished cars: for those,
        obs is the new episode's first observation and info['final_obs'] holds the last one of
        the episode that just ended (needed to bootstrap the value on a time-limit truncation).
        info['episodes'] is a dict of per-episode statistics for episodes that ended this step."""
        rnd = self._rnd()
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape[1] < ACT_SIZE:
            # a policy with fewer outputs (two: no brake action) - the rest are 0
            actions = np.concatenate([actions, np.zeros((actions.shape[0], ACT_SIZE - actions.shape[1]))], axis=1)
        if self.cfg.privileged:
            prev_priv = self.priv.copy()
        step_batch(self.states, self.mids, self.diags, np.ascontiguousarray(actions),
                   self.prev_act, self.counters, self.ep, self.params, self.rw, self.obs, self.rewards,
                   self.terminated, self.truncated, self.final_obs, self.ep_out, rnd,
                   self.env_cfg, float(self.cfg.episode_ticks), self.sp_dir, self.la_idx,
                   self.la_min_radius, self.pace_ref, *self.W, self.gh, self.gh_len)
        self._join_chases()
        info = {'final_obs': self.final_obs}
        done_idx = np.nonzero(self.terminated | self.truncated)[0]
        if len(done_idx):
            info['episodes'] = finalize_episode_stats(self.ep_out[done_idx])
            info['episode_cars'] = done_idx
            self.ghost_out[done_idx] = self.chase_ghost[done_idx]
            self._draw_skill(done_idx)
            self._draw_cars(done_idx)
            self._randomise_grip(done_idx)
            self._start_chases(done_idx)
        if self.cfg.privileged:
            self.final_priv[done_idx] = prev_priv[done_idx]
            priv_batch(self.states, self.mids, self.counters, self.ep, self.gh, self.gh_len, self.lap, self.priv)
        if self.cfg.follow:
            follow_batch(self.states, self.diags, self.prev_act, self.counters, self.gh, self.gh_len, self.lap, self.follow)
        return self.obs.copy(), self.rewards.copy(), self.terminated.copy(), self.truncated.copy(), info


# car_param_values(): a car's simulator parameters from its cars/car_numbers.py entry (it lives there,
# free of the simulator, so setup can write the plugin's car files with it)
from cars.car_numbers import DRIFT_STEER_LOCK_DEG, car_param_values  # noqa: E402,F401


def load_car_pool(path, names=None, exclude=(), steer_lock_deg=None):
    """Cars from a car_numbers.py --json file as car_param_values() dicts: the named ones (all
    by default), less exclude, and never one that drives all four wheels."""
    import json
    with open(path) as f:
        cars = json.load(f)
    out = []
    for c in cars:
        if (names and c['car'] not in names) or c['car'] in exclude:
            continue
        if str(c.get('driven_wheels', 'RWD')).upper() != 'RWD':
            continue
        out.append((c['car'], car_param_values(c, steer_lock_deg)))
    return out


def car_pace_scale(worlds, car):
    """How fast this car (a car_param_values() dict) goes against the default car the courses'
    pace references are for: pace_model's speed round each world for it over the default car's,
    averaged. A pace then asks it for pace x reference x this, so a slow car is not asked for a
    fast one's speed. (Measured until 2026-10-18 by a reference policy driving each car.)"""
    import pace_model
    car = {k: v for k, v in car.items() if not k.startswith('_')}
    return pace_model.car_pace_scale(worlds, car)


def policy_pace_scale(world, policy_meta, car, base_dir=None):
    """car_pace_scale() on this one world: what a server on this track should give the car
    (PACE_SCALE in the plugin's car file). The policy file and base_dir are no longer needed (a
    reference policy measured it before pace_model); kept so older callers still work."""
    return car_pace_scale([world], car)


def policy_course_pace_reference(data_dir, course, world, policy_meta=None, base_dir=None):
    """course_pace_reference() for a policy file: lets setup give a track the policy never trained
    on its <course>_pace_reference.csv. The same for every policy now (pace_model)."""
    return course_pace_reference(data_dir, course, world)


def evaluate(world, policy_fn, n_episodes=64, seed=12345, env_config=None, reward_config=None):
    """Runs n_episodes complete episodes (one per car, no auto-reset carry-over) under
    policy_fn(obs)->actions and returns the dict of per-episode statistics. The same seed gives
    the same spawns and the same tick-length sequence for every policy, so two calls with the
    same seed are a like-for-like comparison."""
    # always from ordinary on-line starts, whatever mix of recovery starts training used
    eval_config = replace(env_config or EnvConfig(), recovery_start_fraction=0.0, drift_start_fraction=0.0)
    env = DriftVecEnv(world, n_envs=n_episodes, env_config=eval_config, reward_config=reward_config,
                      seed=seed)
    obs = env.reset()
    finished = np.zeros(n_episodes, dtype=bool)
    stats = np.zeros((n_episodes, EP_SIZE))
    ghosts = np.full(n_episodes, -1, dtype=np.int64)
    while not finished.all():
        act = policy_fn(obs)
        obs, r, term, trunc, info = env.step(act)
        done = (term | trunc) & ~finished      # only each car's FIRST episode counts
        stats[done] = env.ep_out[done]
        ghosts[done] = env.ghost_out[done]
        finished |= done
    out = finalize_episode_stats(stats)
    out['ghost'] = ghosts                      # the ghost each episode chased (world.ghosts row), -1 none
    return out


def env_config_for(policy_meta=None, **overrides):
    """The EnvConfig a policy file was trained for. Every tool that runs a policy file builds its
    environment through this."""
    meta = policy_meta or {}
    require_direct(meta)
    grip_low, grip_high = sliding_grip_range(meta)
    pace_low, pace_high = pace_range(meta)
    cfg = EnvConfig(rear_sliding_grip_low=grip_low, rear_sliding_grip_high=grip_high,
                    pace_low=pace_low, pace_high=pace_high,
                    plugin_settings=dict(meta.get('plugin_settings') or {}),
                    **chase_controller_settings((meta.get('chase') or {}).get('controller')))
    return replace(cfg, **overrides) if overrides else cfg


CHASE_CONTROLLER = ('chase_time_gap_s', 'chase_time_gap_blind_s', 'chase_response_s', 'chase_pace_max',
                    'chase_pace_min')


def chase_controller_settings(saved):
    """The gap law's EnvConfig settings a policy file was trained with (meta chase.controller);
    the defaults for an older file."""
    return {k: float(v) for k, v in (saved or {}).items() if k in CHASE_CONTROLLER}


def add_chase_controller_args(ap):
    """Command-line options for the gap law (EnvConfig chase_time_gap_s ...); unset = the policy's own."""
    ap.add_argument('--chase-time-gap', type=float, nargs=2, default=None, metavar=('PLAN', 'BLIND'),
                    help='the gap law\'s time gap (s) behind a lead that hands over its plan (a bot) and one '
                         'that does not (a player)')
    ap.add_argument('--chase-response', type=float, default=None, metavar='S',
                    help='how far ahead (s) the gap law turns its acceleration into the pace it asks')
    ap.add_argument('--chase-pace-max', type=float, default=None, metavar='SHARE',
                    help='the top of the pace asked while chasing, as a share of the pace range\'s top')
    ap.add_argument('--chase-pace-min', type=float, default=None, metavar='SHARE',
                    help='the bottom of the pace asked while chasing, as a share of the pace range\'s bottom')
    ap.add_argument('--lead-speed', type=float, nargs='+', default=(1.0,), metavar='SHARE',
                    help='the ghost leads, each once at every one of these shares of its speed (0.9 = 10%% slower)')


def chase_controller_overrides(args):
    """The EnvConfig overrides add_chase_controller_args' options ask for."""
    out = {}
    if args.chase_time_gap is not None:
        out['chase_time_gap_s'], out['chase_time_gap_blind_s'] = (float(g) for g in args.chase_time_gap)
    if args.chase_response is not None:
        out['chase_response_s'] = float(args.chase_response)
    if args.chase_pace_max is not None:
        out['chase_pace_max'] = float(args.chase_pace_max)
    if args.chase_pace_min is not None:
        out['chase_pace_min'] = float(args.chase_pace_min)
    return out


SLIDING_GRIP_OBS_SLOT = 35      # see build_obs

# plugin setting name -> (simulator parameter, conversion). The settings a policy file may carry.
PLUGIN_SETTING_PARAMS = {
    'MaxSteerAngleDeg': ('MAX_STEER_RAD', math.radians),
    'WrongWayEntryThresholdDeg': ('WRONG_WAY_ENTRY_DEG', float),
    'WrongWayEntryTicks': ('WRONG_WAY_ENTRY_TICKS', float),
    'WrongWayExitSlipDeg': ('WRONG_WAY_EXIT_SLIP_DEG', float),
    'WrongWayExitYawRateDegS': ('WRONG_WAY_EXIT_YAW_DEGS', float),
    'EnableRearThrustLimit': ('EXT_REAR_THRUST_LIMIT', float),      # 1 = on
    'MaxSteerRateDegS': ('MAX_STEER_RATE_RAD_S', math.radians),
    'EnableRearBrakeLimit': ('EXT_REAR_BRAKE_LIMIT', float),        # 1 = on
    'EnableRearFrictionCircle': ('EXT_REAR_FRICTION_CIRCLE', float),  # 1 = on
    'EnableWeightTransfer': ('EXT_WEIGHT_TRANSFER', float),          # 1 = on
    'CgHeightMeters': ('CG_HEIGHT_M', float),
    'LoadTransferTimeConstantS': ('LOAD_TRANSFER_TIME_S', float),
    'EnableTireLoadSensitivity': ('EXT_TIRE_LOAD_SENSITIVITY', float),  # 1 = on
    'FrontTireLoadSensitivityPerKn': ('FRONT_LOAD_SENSITIVITY_PER_KN', float),
    'RearTireLoadSensitivityPerKn': ('REAR_LOAD_SENSITIVITY_PER_KN', float),
    'FrontTrackMeters': ('FRONT_TRACK_M', float),
    'RearTrackMeters': ('REAR_TRACK_M', float),
    'RollStiffnessFrontShare': ('ROLL_STIFFNESS_FRONT_SHARE', float),
    # the proximity and contact pins' height over the car's position (0.40 m above the road):
    # 0.15 = 0.55 m up, over the top of a low tire wall (Spirit Peaks' straight, 15 - 27 cm)
    'ProximityPinHeightOffsetMeters': ('PROXIMITY_PIN_HEIGHT_OFFSET_M', float),
    'DisableBrakes': ('EXT_NO_BRAKES', float),                      # 1 = no pedal brake, no brake action
    'FrontBrakeOnly': ('EXT_FRONT_BRAKE_ONLY', float),              # 1 = no pedal brake; the brake action stays
    'CarOutlineContact': ('EXT_CAR_OUTLINE_CONTACT', float),        # 1 = walls touch the car's outline, not a circle
    'RoundTireCurve': ('EXT_ROUND_TIRE_CURVE', float),              # 1 = brush-curve tyres (fast_sim._tire_curve)
    'RearSpinGripShare': ('REAR_SPIN_GRIP_SHARE', float),          # rear circle while spinning, share of peak; 1 = off
    'SurfaceGrip': ('EXT_SURFACE_GRIP', float),                     # 1 = tyre grip x the surface's (surfaces.ini FRICTION)
    'FittedTireCorrection': ('EXT_FITTED_TIRE_CORRECTION', float),  # 1 = each axle's force + the correction fitted to the game
}
DEFAULT_MAX_STEER_DEG = 28.125      # the plugin's MaxSteerAngleRadians default


def apply_plugin_settings(params, settings):
    """Writes a plugin_settings dict into a parameter vector (or every row of a matrix of them)."""
    for name, value in (settings or {}).items():
        if name not in PLUGIN_SETTING_PARAMS:
            raise KeyError(f"plugin setting '{name}' is not one the simulator can take from a policy file "
                           f"({', '.join(PLUGIN_SETTING_PARAMS)})")
        param, convert = PLUGIN_SETTING_PARAMS[name]
        params[..., fs.P[param]] = convert(float(value))
    return params


def max_steer_deg(policy_meta):
    return float(((policy_meta or {}).get('plugin_settings') or {}).get('MaxSteerAngleDeg', DEFAULT_MAX_STEER_DEG))


def sliding_grip_range(policy_meta):
    """(low, high) of the RearSlidingGrip values a policy file was trained over; (1, 1) for every
    policy without the key, i.e. everything up to direct3."""
    r = (policy_meta or {}).get('rear_sliding_grip_range')
    if not r:
        return 1.0, 1.0
    return float(r[0]), float(r[1])


def pace_range(policy_meta):
    """(low, high), fractions of the reference speed, of the paces a policy file was trained to
    drive; (0, 0) for a policy without them (gen4's km/h paces, "pace_kmh_range", are not run by
    this simulator: it asks for fractions)."""
    r = (policy_meta or {}).get('pace_fraction_range')
    if not r:
        return 0.0, 0.0
    return float(r[0]), float(r[1])


def pace_reference(world, policy, n_cars=64, seed=3, sliding_grip=None, smooth_m=20.0, lost_s=3.0, car=None):
    """How fast `policy` drives each spline point flat out, km/h (a measurement for reports, e.g.
    drive_report --pace-reference; courses' pace references are pace_model's since 2026-10-18,
    course_pace_reference()): no pace; at sliding_grip, else the middle of its range; the middle of
    the speed ceiling range; smoothed along about smooth_m of the line. Per point: the median over cars of
    each car's mean speed there, leaving out each car's last lost_s before it was lost (a car
    about to leave the course is not driving flat out; on Drift Playground the
    plain mean over every tick asked 16 km/h of the hairpin's approach instead of ~45). Points
    fewer than 3 cars passed take the nearest measured value."""
    meta = policy.meta
    grip = sliding_grip if sliding_grip is not None else 0.5 * sum(sliding_grip_range(meta))
    cfg = env_config_for(meta, rear_sliding_grip_low=grip, rear_sliding_grip_high=grip, recovery_start_fraction=0.0,
                         pace_low=0.0, pace_high=0.0)
    if car is not None:                 # one car_param_values() dict: that car instead of the policy's
        cfg = replace(cfg, car_pool=(car,))
    env = DriftVecEnv(world, n_envs=n_cars, env_config=cfg, seed=seed)
    obs = env.reset()
    n = len(world.sp_pos)
    if len(policy.obs_mean) > PACE_OBS_SLOT:
        print("  (pace_reference: the reference policy reads a pace; it is given none, which it may never have seen)")
    total = np.zeros((n_cars, n))
    count = np.zeros((n_cars, n))
    recent = []                  # each tick's (point, speed, cars counted), kept until it is lost_s old
    lost_ticks = 0.0
    finished = np.zeros(n_cars, dtype=bool)
    cars = np.arange(n_cars)

    def commit(entry):
        point, speed, ok = entry
        np.add.at(total, (cars[ok], point[ok]), speed[ok])
        np.add.at(count, (cars[ok], point[ok]), 1.0)

    while not finished.all():
        obs, r, term, trunc, info = env.step(policy(obs))
        dt = np.maximum(env.mids[:, M_DT], 1e-3)
        lost_ticks = lost_s / float(np.median(dt))
        point = env.states[:, fs.S_PREV_NEAREST].astype(np.int64)
        ok = ~finished & (point >= 0) & (point < n)
        recent.append((point, env.diags[:, fs.D_ProgressM] / dt * 3.6, ok))
        for entry in recent:         # a car lost this tick: drop its last lost_s
            entry[2][term & ~finished] = False
        while len(recent) > lost_ticks:
            commit(recent.pop(0))
        finished |= term | trunc
    for entry in recent:             # the cars still running at the end were not lost
        commit(entry)
    passed = count > 0
    per_car = np.where(passed, total / np.maximum(count, 1.0), np.nan)
    measured = passed.sum(axis=0) >= 3
    if not measured.any():
        raise RuntimeError("pace_reference: no run got anywhere on this course")
    v = np.full(n, np.nan)
    v[measured] = np.nanmedian(per_car[:, measured], axis=0)
    idx = np.arange(n)
    v = np.interp(idx, idx[measured], v[measured], period=n)          # fill the gaps round the loop
    # smooth along the line: the mean over the points within smooth_m either way
    arc = np.r_[0.0, np.cumsum(world.sp_length[:-1])]
    lap = float(world.sp_length.sum())
    out = np.empty(n)
    for i in range(n):
        gap = np.abs(arc - arc[i])
        gap = np.minimum(gap, lap - gap)
        out[i] = v[gap <= smooth_m].mean()
    return np.maximum(out, 5.0)


# Plugin settings that are the car's physics rather than how a policy drives: drive_report measures
# a policy's flat-out speed with its own settings plus the run's values of these.
PHYSICS_SETTINGS = ('EnableTireLoadSensitivity', 'FrontTireLoadSensitivityPerKn', 'RearTireLoadSensitivityPerKn',
                    'FrontTrackMeters', 'RearTrackMeters', 'RollStiffnessFrontShare', 'CgHeightMeters')


def crowd_ask(gaps_m, low, high, u):
    """The chase_gap input (0 - 1 over CHASE_GAP_M) at u (0 - 1) of the crowd's gap distribution
    (gaps_m: metres at evenly spaced quantiles) cut to the asks low - high: the crowd's inverse
    CDF between the shares of it under those two gaps."""
    q = np.linspace(0.0, 1.0, len(gaps_m))
    g = np.maximum.accumulate(np.asarray(gaps_m, dtype=np.float64))
    lo_m = CHASE_GAP_M[0] + low * (CHASE_GAP_M[1] - CHASE_GAP_M[0])
    hi_m = CHASE_GAP_M[0] + high * (CHASE_GAP_M[1] - CHASE_GAP_M[0])
    f_lo, f_hi = np.interp(lo_m, g, q), np.interp(hi_m, g, q)
    if f_hi - f_lo < 1e-6:                      # the crowd is never there: evenly instead
        return low + u * (high - low)
    m = np.interp(f_lo + u * (f_hi - f_lo), q, g)
    return float(np.clip((m - CHASE_GAP_M[0]) / (CHASE_GAP_M[1] - CHASE_GAP_M[0]), low, high))


def read_crowd_gaps(path):
    """The outline gaps (m) at 21 evenly spaced quantiles from a crowd_fit.py --out file."""
    import json
    with open(path) as f:
        quant = json.load(f)['gap']['quantiles']
    return tuple(float(quant[str(round(q, 2))]) for q in np.linspace(0.0, 1.0, 21))


def read_pace_reference(path):
    """(km/h per point, source) from a <course>_pace_reference.csv; source is the file's Source
    column (pace_model.MODEL for pace_model's), or None for an older file measured by a policy."""
    import csv
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or 'PointId' not in rows[0] or 'Kmh' not in rows[0]:
        raise RuntimeError(f"{path} lacks the PointId / Kmh columns")
    ids = np.array([int(r['PointId']) for r in rows])
    if not np.array_equal(ids, np.arange(len(rows))):
        raise RuntimeError(f"{path} is not in point order")
    return np.array([float(r['Kmh']) for r in rows]), (rows[0].get('Source') or None)


def write_pace_reference(path, kmh, source):
    with open(path, 'w') as f:
        f.write('PointId,Kmh,Source\n')
        for i, v in enumerate(kmh):
            f.write(f'{i},{v:.3f},{source}\n')


def course_pace_reference(data_dir, course, world, *_old_args, **_old_kwargs):
    """The course's reference speed per point, km/h (what a pace of 1.0 asks for), from
    <data_dir>/<course>_pace_reference.csv; made with pace_model and written there when the file is
    missing, was not made by this pace_model (an older one - an earlier pace_model, or measured by a
    reference policy - is kept beside it as .before_pace_model, .before_pace_model2, ...), or was made
    for another AI line (a different number of points; kept as .before_new_line). The same file goes
    to the server folder for the plugin, which reads only PointId and Kmh."""
    import pace_model
    import track_files as tf
    path = tf.pace_reference_path(data_dir, course)
    n = len(world.sp_pos)
    if os.path.exists(path):
        kmh, source = read_pace_reference(path)
        if source == pace_model.MODEL and len(kmh) == n:
            return kmh
        suffix = '.before_new_line' if source == pace_model.MODEL else '.before_pace_model'
        old, k = path + suffix, 1
        while os.path.exists(old):
            k += 1
            old = f'{path}{suffix}{k}'
        os.replace(path, old)
    kmh = pace_model.course_speed(world, track=course)
    write_pace_reference(path, kmh, pace_model.MODEL)
    return read_pace_reference(path)[0]


def require_direct(policy_meta):
    """The earliest policies corrected the hand-written controller ("residual" mode),
    which is gone from the plugin and from this simulator."""
    if policy_meta and policy_meta.get('control_mode', 'residual') != 'direct':
        raise SystemExit("this policy corrects the hand-written controller (residual mode), which the "
                         "plugin and the simulator no longer have; only direct-control policies run")


def server_run_configs(policy_meta=None, ticks=3300, ceiling_kmh=None, sliding_grip=None, pace=None, skill=None,
                       style=None):
    """(EnvConfig, RewardConfig) for simulating what the SERVER does with a car: one long run of
    `ticks` ticks (3300 is about 3 minutes) in which nothing ever resets the car - on the server a
    car that leaves the track has to drive back, and the time it spends doing that is what the
    first live run showed the 800-tick training episodes hide (they end when the car is lost,
    so a crash costs an episode ~1 s of bad numbers instead of ~15 s).
    Use with evaluate(): every car's single "episode" is then a whole server run.
    ceiling_kmh fixes the car's speed limit (a telemetry file's CeilingKmh); None keeps the
    training range. sliding_grip fixes RearSlidingGrip; None keeps the range the policy was
    trained over; pace fixes the pace (a fraction; a policy with paces), None keeps its range.
    A pace needs the world's pace_ref (course_pace_reference()). skill fixes the skill input (the
    plugin's BotSkill; a policy trained with one); None drives at full skill. style fixes the four
    style dials (angle, swing, commit, smooth; STYLE_*); None = all 0."""
    cfg = env_config_for(policy_meta, episode_ticks=int(ticks))
    cfg = replace(cfg, style_share=0.0, style_fixed=tuple(float(v) for v in (style or (0.0,) * N_STYLE_OBS)))
    if skill is not None:
        cfg = replace(cfg, skill_low=float(skill), skill_high=float(skill))
    if pace is not None:
        cfg = replace(cfg, pace_low=float(pace), pace_high=float(pace))
    if ceiling_kmh is not None:
        cfg = replace(cfg, max_speed_kmh_low=float(ceiling_kmh), max_speed_kmh_high=float(ceiling_kmh))
    if sliding_grip is not None:
        cfg = replace(cfg, rear_sliding_grip_low=float(sliding_grip), rear_sliding_grip_high=float(sliding_grip))
    never_reset = RewardConfig(max_abs_cte_m=1e9, max_abs_slip_deg=1e9, offroad_ticks_limit=1e9,
                               stall_ticks_limit=1e9)
    return cfg, never_reset
