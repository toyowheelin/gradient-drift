# Changelog

What changed in each release, newest first. A `v*` tag's release notes are its section here:
the release workflow copies the section whose heading is the tag into the draft release, and
refuses the tag if there is none. Add to `## Unreleased` as changes merge; rename it to the tag
when releasing.

## Unreleased

### Trainer

- `--follow`: a reward for following the car ahead as recorded drivers do, learned from AI Car Monitor
  recordings (`follow_style.py`), and `follow_report.py` to compare policies with those drivers. No
  released policy is trained with it yet.
- `--kickstart-where alone` keeps a fine-tune's solo driving near the policy it starts from while its
  chasing changes. A `--kickstart` policy that reads the style dials now pulls at every dial setting.

## v0.4.0

New since v0.3.1: a new bot policy that drifts deeper and chases closer, drift zones painted on the
road with scoring for players, and track data whose edges and AI line follow the real course. Bots
also no longer sit stuck where they have spun, or drive through guard rails.

### Upgrading

- Stop the server, then run the new setup on it (`gradient-drift-setup apply <server>`), or
  `export` again for a hosted server. It replaces the plugin and its policy (a policy of your
  own too: the old file goes to the backup), writes the cars' body sizes into their car files and
  takes out settings that no longer exist. `undo` puts back what it changed.
- **Leave the old `tracks` folder behind.** Without it, setup makes the track's data again from the
  game (a few minutes), which is what brings the new course edges, the drift line and the zones.
  With an older `tracks` folder beside it, or in a repository clone with the track already in
  `drift_rl/tracks`, setup keeps that older data: move the track's folder away first.
- **`TrainSize` and the four `Tandem*` settings are gone** (see Removed). AssettoServer stops at
  start on a setting the plugin does not have, so if you update the plugin by hand, delete them
  from `extra_cfg.yml` first.
- **Players will see new things, on by default:** the drift zones on the road and a drift HUD (with
  Custom Shaders Patch), and a chat line for each scored run. `ShowZones: false` turns the paint off,
  `ZoneHud: false` the HUD, `ZoneScoreChat: false` the chat lines and `ZoneScoring: false` all of
  the scoring.
- **Bots chase closer, from further back, by default.** For v0.3.1's behaviour set `ChaseGapMeters` 2,
  `ChaseTimeGapSeconds` 0.2, `ChasePaceMaxPercent` 110 and `ChaseOptInMeters` 7.5. Values already
  in your `extra_cfg.yml` are kept.

### How the bots drive

- **New policy: styles5** (40,003,584 training ticks), in place of combo_all2. In the simulator it
  drifts 1.5 - 3 degrees deeper on Drift Playground, Klutch Kickers and Spirit Peaks and is as fast
  or faster, with as few swings, spins and wall hits. It has driven on servers at all three; on
  Klutch Kickers its bots needed far fewer stuck resets.
- **Style dials.** The new policy can be told how to drift: `BotStyleAngle` (deeper or shallower),
  `BotStyleSwing` (deeper at the apex, or one angle throughout), `BotStyleCommit` (speed carried
  into corners) and `BotStyleSmooth` (calm or busy steering), each -1 to 1. Angle and commit default
  to 1, the setting the policy was graded and server-tested at; set them to 0 for its own style.
  Leave smooth at 0 with this policy (it doubled the swinging). `BotStyleDialSpread` gives each bot
  its own dials, and `BotStyles` entries set them bot by bot. An older policy ignores the dials,
  except smooth, which filters the steering of any policy.
- **Closer chases.** `ChaseGapMeters` is 1 (was 2), `ChaseTimeGapSeconds` 0.1 (was 0.2),
  `ChasePaceMaxPercent` 130 (was 110) and `ChaseOptInMeters` 20 (was 7.5). On a server, bots followed
  a player at a median of 4.9 - 5.5 m between bodies; people follow each other at about 4 m.
- **The bots drive through the drift zones.** Setup now moves the AI line, which the bots follow, into
  the track's zones: 3 m inside each zone's edge and 3 m from either road edge where it can, eased in
  and out without adding bends the racing line does not have. In the simulator v0.3.1's policy went
  from 0 to 8 - 14 of 40 for line on Spirit Peaks, 16 to 35 on Drift Playground and 24 to 26 on
  Klutch Kickers, with a little more running off the course edge.
- **Klutch Kickers is driven 9% faster**, at the pace of the public drivers recorded there. Drift
  Playground and every other track keep their pace.
- **`AvoidCars`** (off by default; not yet tested on a server). A bot slows for a car it would run into
  within `AvoidHorizonSeconds` (1.2 s), bot or player, moving or stopped. Only the car behind yields,
  it never steers away, and a chase's own lead is left to the chase.
- `LeadPlayers` measures a player within 20 m behind from the bot's rear or side to the player's
  nearest corner, slide angle included, instead of along the line less a car length (not yet tested
  on a server).

### Fixed

- **Spun bots sat still at corner exits** for 5 - 10 s at a time, throttle on and steering at full
  lock. The car model took the front tyres' push from the full steering angle even at a standstill, and
  it cancelled the rear wheels'. Driving at speed is unchanged. As a safety net, a bot that has not
  moved 5 m in `StuckResetSeconds` (8 s) is put back on the AI line, rolling, unless a player is near
  or another bot is on the spot.
- **Bots spun at slow corners on an empty server.** With nobody connected AssettoServer ticks about
  twice a second, and the plugin moved the bots in single steps far longer than they are trained on.
  Long ticks are now driven in steps of the usual length (`PolicyCatchUpSeconds`, 1 s; 0 for the old way).
- **Bots chasing bots on an empty server held back 15 m**, because a lead bot read about 40% of its
  real speed. Leads are now timed on the plugin's own clock. With a player on nothing changes.
- **Bots put their nose or tail through guard rails**, by up to a metre. Walls now touch the car's
  whole body, sized from its `collider.kn5` (`BodyWallContact`, on by default).
- **Course edges** no longer spike out across run-off, cross into a neighbouring stretch or step in and
  out from point to point. They end where the road does (at sand, grass or cement the track marks as
  road) and follow the white lines a track paints along its sides.
- **The server would not start on a track with layouts** ("No ai folder found"): setup put the AI line
  in the layout's own folder, which AssettoServer 0.0.54 never reads.
- **Setup stopped when updating a server without its track data.** A server set up by an earlier
  release needs a new pace reference, and setup now makes the track's data again for it.
- Setup makes a track's data again if making it stopped half way, instead of copying what was there.
- Setup refuses a track whose model files are protected. Its ground came out crumpled, and the bots
  climbed it into the air.

### Drift zones and scoring for players

- **Painted zones** (`ShowZones`, on by default). Players with Custom Shaders Patch see the track's drift
  zones as yellow boxes along the outside of the corners, striped inside. `ZoneColor`,
  `ZoneLineWidthMeters` and `ZoneStripeSpacingMeters` change the look.
- **Scored runs** (`ZoneScoring`, on by default). Each zone gives up to 100 for line, angle and speed, and
  a tandem bonus for sliding close behind another car. A spin scores 0 for the zone and each wall
  hit takes 5 off the run. The server judges from the car status it already receives.
- **Drift HUD** (`ZoneHud`) for players with Custom Shaders Patch: live zone points, popups, their best and
  the server's top five, with speed in mph or km/h (right click to switch).
- **Leaderboard.** Everyone can type `/zones` and `/top`, and the server has a web page at
  `/gradientdrift/leaderboard` (`ZoneBoardSize`). Each server keeps its own runs in a SQLite file
  (`ZoneRecordsFile`).
- **Arcade scoring** (`ZoneScoreMode: Arcade`) scores freestyle drifting on any track, no zones needed.
  Points build with angle and speed, multiplied by a combo that grows with each transition and by up
  to 2 for sliding close behind another car. Stopping banks the chain; a spin or a wall hit loses it.
  It has its own leaderboard.
- **Zone editor** in setup (**Zones...** on the last page, or `gradient-drift-setup zones <server or
  track>`). Drag, draw, delete or change zones on a map of the course, and load a recording to see
  how drivers fill them. Your zones are kept when the track's data is made again.

### Recording and logs

- `RecordPlayers` (off by default; not yet tested with other players online) records every connected
  player's car into a compressed file per server start. Players appear only as a salted hash of their
  Steam ID.
- `TelemetrySkipEmptyServer` (on by default): no telemetry while no player is on, where a night of bots
  alone used to fill the file.
- The scorecard splits out chase hits (a chaser touching the car it chases) and the share of time a
  bot slowed for another car. Telemetry logs `AvoidShare` and `ChaseLeadId`.
- AI Car Monitor (`tools/ai_car_monitor.py`) files are about 15 times smaller: every car 20 times a
  second, only the values the game really sends, written straight to `.csv.gz`.

### Removed

- The code of the tandem trains retired in v0.3.0, with the settings `TrainSize`, `TandemGapSeconds`,
  `TandemGapVariation`, `TandemMinGapMeters` and `TandemLateralOffsetMeters`, the telemetry columns
  `FollowLeadId`, `FollowPlace`, `FollowDelayMs`, `FollowGapM` and `FollowOffsetM`, the scorecard's
  `following_minutes` and `drift_rl/tandem_report.py`. Tandems come from bots chasing players and each
  other (`ChasePlayers`, `ChaseBots`), as before.

### For people training their own policies

- `train_ppo_gpu.py --style-share` trains the four style dials as policy inputs. Older policies still
  load, and `--init-policy` and `--kickstart` widen them. `style_report.py` checks a policy follows its
  dials, and `drive_report.py` grades fixed dials (`policy.json@angle,swing,commit,smooth`), with a
  new `angle` column and `--seed`.
- Fine-tuning keeps the starting policy's drift: episodes rehearse the old tasks, an anchor term keeps
  the policy near where it started on them, and the value warm-up leaves the actor alone (also with
  `--resume`).
- `--curated-leads SHARE` limits the chase episodes that follow hard-to-follow leads, and
  `chase_report.py --by-lead` marks those leads. `--chase-gap-crowd FILE` asks for chase gaps in public
  drivers' proportions.
- The simulator has the plugin's standstill fix and body wall contact.
- `setup_track.py` builds the zones and the drift line (`--drift-line off` keeps the AI line as it is).
  For data made before, run `zone_line.py` once, and again after editing zones; `--undo` puts the line
  back. Then run setup to put it in the server.
- `pace_model 4` scales the pace reference where public drivers have been recorded (`crowd_fit.py`).
- `FittedTireCorrection`, a policy-file setting (off by default), adds a sideways-force correction
  fitted to Assetto Corsa recordings. A policy has to be trained with it.
- New reports: `zone_report.py` (how well a policy fills each zone), `car_contacts.py` (how cars met in
  a telemetry file) and `tools/players_to_monitor.py` (turns a `RecordPlayers` file into AI Car Monitor's
  format).

## v0.3.1

Bots that feel other cars, fit in with the players on the server, and say hello. The policy is
the same as v0.3.0's (combo_all2), so the bots drive as before until you turn the new settings on.
The only change you will see without touching a setting is the join message.

### Upgrading

- Run the new setup on each server (`gradient-drift-setup apply <server>`, with the server
  stopped), or `export` again for a hosted server. It replaces the plugin and now also writes a
  car file for every car model in the entry list, players' cars included, so `CarContactPush`
  knows each car's mass. The policy is unchanged; a policy of your own is kept as before.
  `undo` puts back what it changed.
- Players now see a line about the bots when they join (see below). Set `JoinMessage: ""` in the
  plugin settings to turn it off.
- Everything else new is off by default or keeps the v0.3.0 behaviour at its default.

### Fixed

- Setup stopped with "the speed targets have N points and the AI line M" when it rebuilt a
  track's data (for example to make the surface grip file a v0.3.0 policy needs) and the rebuilt AI
  line came out a point longer or shorter than before. It now makes the pace reference again for
  the new line and installs both together; the old one is kept beside it as `.before_new_line`.
- A bot slowed almost to a stop (by a push, say) could twist violently back and forth for a moment:
  below walking-ish speeds the car model let the front wheels swing the car round as if it were
  still moving, and the policy sawing at the wheel shook it. The steering's effect now fades with
  speed below 3 m/s (11 km/h), in the plugin and the trainer's simulator alike; nothing changes
  above that.

### Bots feel other cars

- **`CarContactPush`** (off by default). Before, a bot drove through a car-on-car hit as if
  nothing were there. Now a bot that touches a player or another bot takes its share of the
  collision: it is pushed back, or along if hit from behind, and an off-centre hit turns it. Two
  bots that touch are both pushed. The hit is shared by the two cars' real masses and yaw
  inertia, from their car files, so a light car is pushed more than a heavy one. The player's own
  game already gives the player their share. A push held on keeps moving the bot: while the cars
  stay in contact it is kept moving away at least as fast as the player drives into it. Run on the
  project's own three bot servers with the shipped policy before this release.
- **Bot aggression now sets how close a chaser follows.** With `BotStyles` or `BotStyleSpread`,
  the pushiest bots (aggression 1) drop `ChaseTimeGapSeconds` and hold just their chase gap at any
  speed, door to door; the calmest (aggression 0) keep twice it. At the default (no spread, 0.5)
  nothing changes. The time gap is what holds a chaser about 7 m back at drifting speed, so this is
  the dial for closer tandems.

### Bots fit in with the players

- **`AdaptToPlayers`** (off by default). While players drift on the server, each bot's pace and
  chase gap move toward theirs: pace measured against the track's pace reference, the gap from
  players following a car closely. Only players drifting on the line count (sliding 12 - 75
  degrees, within 5 m of the AI line, its way); spinning, crashing or cruising players are left
  out. It stays inside the policy's trained range and goes back to the settings when the server
  is empty. Nothing is learned or kept. `AdaptToPlayersStrength`, `...LearnSeconds`,
  `...ForgetSeconds` and `...AverageSeconds` tune it; with `VerboseLogging` the log shows what it
  measured once a minute. See "Fitting in with the players" in
  [SETTINGS.md](https://github.com/toyowheelin/gradient-drift/blob/main/GradientDriftPlugin/SETTINGS.md).

### Players see who drives the bots

- **`JoinMessage`** (on by default). Players joining get "Drift bots by Gradient Drift" and a
  link to the project in their welcome message, just above AssettoServer's own "Powered by
  AssettoServer" line. Set it to any text of your own, or to `""` to turn it off.

### Tune the bots with Claude

- A **Claude Code plugin** for server owners (`claude-plugin/`, skill `tune-drift-bots`). Claude
  checks the plugin's log, reads the bots' scorecards and changes `extra_cfg.yml` one setting at
  a time, with a backup each time; you judge the driving. Install it in Claude Code with
  `/plugin marketplace add toyowheelin/gradient-drift` then
  `/plugin install gradient-drift-tuning@gradient-drift`, or upload the skill folder on
  claude.ai. See
  [claude-plugin/README.md](https://github.com/toyowheelin/gradient-drift/blob/main/claude-plugin/README.md).
  Not made or endorsed by Anthropic.

### For people training their own policies

- `train_ppo_gpu.py --chase-touch-push`: cars have mass in the simulator too. A touch moves both
  cars, the lead is knocked off its run and eases back, and the reward charges what a touch does
  to the lead (yaw kick past a free amount, a spun lead, sitting where the lead's rear is about to
  swing), not the touch itself. With it, the automatic curriculum closes the gap on upsets, not
  every touch. Policies trained with it expect `CarContactPush` on.
- `gap_traces.py` (new): per-tick chase traces from the simulator, each episode sorted by why
  the gap is what it is (holds, held back, pinned, overshoots, oscillates), with a plot.
- `pick_policy.py` (new) ranks candidate policies on one fixed set of scenarios;
  `chase_report.py --by-lead` splits a chase by who drove the lead; `--touch-push` prints lead
  kicks, upsets, spins and swing-zone time.
- `replay_live.py` replays every bot of a server run, each in its own car, and reads policies
  with a history block (it silently broke on v0.3.0's policy before).
- Fixed: `--init-policy` from a policy with history inputs (such as v0.3.0's) crashed.

### Docs

- The README, the trainer README and SETTINGS.md were checked against the code after v0.3.0:
  the dials, what the bots send players, how a policy without chase training follows, and how
  bots get their names. The quick start covers hosted servers (setup's `export`), and the release
  notes say so too.

## v0.3.0

The largest release so far: a new policy that drives in tandem, bots that can chase you and each
other, one file per server for the bots' data, and setup that checks the policy and plugin fit
before installing them.

### Upgrading

- Run the new setup on each server (`gradient-drift-setup apply <server>`). It replaces the plugin
  and the policy together, makes each track's surface grip file, and packs the bots' data into
  one file. It also takes out `TrainSize`, now retired. Stop the server first. `undo` puts back
  what it changed.
- The bots now drive at 100% pace when `BotPacePercent` is not set. Before, an unset pace meant
  the top of the policy's range, which is 120% for the new policy.
- A policy you trained or polished yourself is kept, as before. If the new plugin cannot run it,
  setup now stops and says why, in place of the bots silently falling back to the stock AI.
  `--shipped-policy` puts the release's policy in its place.

### The new policy

- One policy for every server, trained from scratch with tandem in mind: 130 inputs (including the
  car ahead and a short memory of the last few ticks), three layers of 256.
- Trained with every technique that tested well: smoother actions, hidden tyre and sensor
  variation, practice against copies of itself and recorded human laps, a style reward from a
  human's driving, mirror symmetry, and an automatic curriculum (see
  [CREDITS.md](CREDITS.md)).
- Physics it was trained with, which the plugin now runs:
  - `RoundTireCurve`: a rounder tyre curve (brush model)
  - `RearSpinGripShare`: less rear grip while the throttle spins the tyres
  - `SurfaceGrip`: grip scaled by the surface under each axle, from the track's own surfaces
- Tested on three servers. Bots slid 86 - 87% of the time at about 35° and spun 0% of the time.
  Chasing a player, they held a median gap of about 7 m.

### Tandem

- `ChasePlayers`: a bot chases a player who pulls in just ahead of it, holding a gap with a
  car-following model and the policy's own chase inputs. `ChaseOptInMeters` and
  `ChaseOptOutMeters` set how close a player has to be to start a chase and how far ahead they
  get before it ends.
- `ChaseBots`: bots chase bots too, so drift trains form on their own. Each car has at most one
  chaser, and `ChaseTrainMax` caps a train's length.
- Both are on by default, so a server gets tandem without a settings change. Set `ChaseBots: false`
  to keep bots spaced round the lap and chasing players only, or `ChasePlayers: false` for no chasing.
- `LeadPlayers`: a bot with a player close behind waits for them.
- **Retired:** `TrainSize` and its `Tandem*` settings. Followers that replayed a lead car's path
  are gone: chasing bots drive themselves and form trains on their own. The plugin ignores these
  settings (an old config still starts), and setup takes `TrainSize` out. Setup's `--train-size`
  option and its trains question are gone.

### Bots

- Each bot can have its own style: aggression, chase gap and skill (`BotStyleSpread`,
  `BotStyleSeed`, `BotStyles`). A server full of bots no longer drives like clones.
- Spacing several bots round the lap never pushes a bot above its own pace.

### For server owners

- **One data file per server.** The policy, the bots' car files and the track's data go into
  `plugins/GradientDriftPlugin/GradientDriftPlugin.bundle.zip`. A loose file you copy in by hand
  still wins, and the server log says which loose files it is reading.
- **Setup checks the pair.** Each plugin build comes with a list of the policies it can run
  (`GradientDriftPlugin.features.json`). Setup refuses a policy the plugin would turn down.
- **Scorecard.** `EnableScorecard` logs a short report card per session: slide and spin share,
  wall and car hits, chase time and gap, and time on the stock AI. Counting stops while no player
  is on.
- **Setup works on more tracks.** Big tracks fit in memory, a track without an AI line gets one
  from its side files, and low-grip verges the game counts as track are kept off the course (Black
  Cat County's course used to run out to the walls).
- `gradient-drift-setup bundle <server>` only packs a server's loose data files.

### For developers

- Regression tests in CI: golden physics traces, the plugin's network against the trainer's, drive
  checks on generated courses, and setup on a mock server.
- `tools/plugin_features.py` writes the features file from the plugin source. CI fails while it is
  out of date.
- `tools/ship_policy.py` makes a policy the release's and records its checksum. A release must ship
  exactly one policy.
- Trainer: deeper networks, kickstarting from a teacher, mid-drift and ghost starts, chase
  episodes with recorded leads, a privileged critic, population-based training (`pbt.py`), and
  switches for each technique above. Tools for reading chase runs: `chase_report.py`,
  `telemetry_ghosts.py`, `speed_limit.py`.
