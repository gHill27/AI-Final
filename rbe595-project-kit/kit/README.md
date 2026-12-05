# The project kit: your controllers, on your car

Python 3.10 or later with numpy, scipy and matplotlib. Homework 8's MPC also
needs osqp (as in Homework 8).

Your car (Part 1 of the handout):

```bash
python3 setup_car.py racer-3-7                                # set up the car, then check it
python3 setup_car.py racer-3-7 --wheels-up                    # also move the wheels: car on a box!
python3 drive.py racer-3-7                                    # drive from the keyboard, recorded
python3 drive.py --replay logs/<the drive>.rbelog             # watch a recording again, no car
python3 drive.py racer-3-7 --map home --width 0.7             # map your track: maps/, tracks/home.json
python3 map_track.py logs/<the drive>.rbelog --width 0.7      # the same map, from a recording
```

Controllers:

```bash
python3 run.py controllers/pure_pursuit.py                    # sim, 3 laps, live view
python3 run.py controllers/pure_pursuit.py --world gray       # as the car would see it
python3 run.py controllers/hw08_mpc.py --opt hw08=PATH/TO/HW08/code --speed 1.5
python3 run.py controllers/pure_pursuit.py --world real --car racer-3-7 --track home --speed 0.5
python3 plot_run.py logs/<the run>.csv                        # path, e_y and speed along the lap
python3 test_kit.py                                           # the kit's own tests
```

`python3 run.py -h` lists every option. Close the window or press Ctrl-C to stop a
run. At the end, `run.py` prints the lap times, crashes and compute time per step,
and logs the run to `logs/`.

## Files

| File | What it is | You write |
|---|---|---|
| `setup_car.py` | sets up your car for the project, and checks it | nothing |
| `drive.py` | keyboard driving, the live LiDAR view, recording | nothing |
| `link.py` | the laptop's half of the link to the car; recordings | nothing |
| `diagnose.py` | what happened on the link in a recording, or a 60 s link test (`--live CAR`) | nothing |
| `mapping.py` | the map: scan matching, laps, MAP COMPLETE; localization on a saved map | nothing |
| `map_track.py` | the map and the track from a mapping drive; the LiDAR's position | nothing |
| `lidarsim.py` | a simulated LiDAR in a simulated room: the mapping's tests | nothing |
| `car/` | the car's half of the link (`setup_car.py` copies it to the car) | nothing |
| `run.py` | runs a controller in a world: the loop, the safety, the summary | nothing |
| `worlds.py` | `sim` and `gray` (our simulator); `real` (the car, coming) | nothing |
| `actuation.py` | car files, the actuation layer, the predictor | nothing |
| `viewer.py`, `runlog.py`, `plot_run.py` | live view, lap timing and logs, plots | nothing |
| `controllers/pure_pursuit.py` | the "is everything wired?" controller | nothing |
| `controllers/hw08_mpc.py` | runs your Homework 8 `LateralMPC`, unchanged | nothing |
| `cars/<name>.json` | what your car's steer and throttle commands do | system ID writes it |
| `tracks/<name>.json` | the track: centerline points and width | nothing |
| `rbe595/` | the course's shared models (`dynamics.py`, `track.py`) | nothing |

## A controller

A Python file that sets `KIND` and defines `make(track, car, opts)`:

```python
KIND = "lane"                 # Homework 8's interface
def make(track, car, opts):
    return my_lane_keeper     # delta = my_lane_keeper(e, s),  e = (e_y, e_psi)

KIND = "full"                 # steering AND acceleration
def make(track, car, opts):
    return MyController(...)  # delta, a = ctrl.act(x, s),  x = (px, py, theta, v)
```

- **The state** is the rear axle's, as in the lectures.
- **`s` is the distance driven since the start line.** It keeps growing lap after
  lap; `track.wrap(s)` folds it back into one lap. `track` is an `rbe595.track.Loop`:
  `track.kappa(s)`, `track.pose(s)`, `track.errors(x)`, `track.query(px, py)` for
  batches.
- **`car`** holds the limits: `car.L`, `car.delta_max`, `car.a_max`.
- **`opts`** holds `speed`, `dt` (0.1 s) and `laps`, plus everything passed as
  `--opt key=value`.
- **Lane-keepers** get a provided speed loop that holds `--speed`.
- **Drawing on the view:** set `self.debug = {"plan": ..., "rollouts": ...,
  "target": ...}`; `viewer.py` says what each one takes.

## The worlds

| World | The car | What the controller sees |
|---|---|---|
| `sim` | the car file's model, exactly | the true state, now |
| `gray` | a car drawn from the car file's uncertainty (`--seed` picks the draw); commands reach the wheels late | an estimate like the car's: 6.9 updates per second, ~0.1 s old, noisy |
| `real` | your car | its LiDAR localized on your map: ~7 times a second, a few cm, ~40 ms old |

Between the world and your controller sit two provided layers:

- **The actuation layer** turns your (δ, a) into the car's steer and throttle
  commands, using the car file's maps. Its speed loop corrects for a map that is
  a little off.
- **The predictor** brings the estimate forward to the moment your command will
  reach the wheels. It replays the steering commands already sent through the
  kinematic bicycle. Without it, an estimate ~0.25 s old hits any controller tuned
  in `sim` hard. Try `--no-predict` in `gray`.

## On the car: `--world real`

Park in the start box, click the window, press Enter: GO. Space stops the car
and ends the run. The car also stops by itself if the localization is lost for
three control periods, or if the estimate leaves the lane by more than 30 cm.
Lane departures (the car's footprint over the tape, by the estimate) are
counted, not marshalled. Every real run is recorded to `logs/run-*.rbelog`
next to its CSV. The throttle cap defaults to 0.2 above where the car starts
to move (`--cap` to change it).

## Mapping and localization

`mapping.py` matches each scan to the map built so far (ICP, point-to-line,
de-skewed for the car's motion during the 0.135 s scan) and adds a keyframe
every 15 cm or 8 deg to a 3 cm grid. A lap is the car crossing the start line,
square to the direction it left the start box in. At each crossing the scan is
matched to the map of the first metre: the difference is the lap's drift. MAP
COMPLETE = lap 2 localized well throughout and drifted under 5 cm and 2 deg.
`map_track.py` then calibrates the LiDAR's position (a rear axle never slides
sideways), maps again, and saves `maps/<name>.npz`, `tracks/<name>.json` (the
laps averaged) and a picture. In `real`, `mapping.Localizer` matches each
scan to the saved map, starting with a small search around the start box.

Measured: in simulation, under 1 cm and 0.3 deg up to 1.5 m/s; on racer-1-1's
first mapping drive (a 15.5 m loop around furniture, two cats about), lap drift
under 1.2 cm and 0.8 deg, and the localizer within 0.5 cm (median) of the
mapper's poses at 10 ms per scan.

## The link to the car

`link.py` starts `car/carlink.py` on the car over SSH (as root, through the
image's passwordless sudo), and the two talk over UDP:

- **The car sends first**, to the SSH client's address, so the car's firewall
  sees an outgoing flow and lets the laptop's replies in. No firewall rule.
- Car -> laptop: every LiDAR scan (720 bytes), a sync packet per command (the
  clock offset, to a few ms), a status per servo update, an info packet per
  second (battery level, CPU load). Laptop -> car: commands, 20 per second, and
  the tail light.
- **Stopping:** the car's watchdog cuts the throttle 0.2 s after the last
  command. `CarLink.start_sender()` keeps sending the last command through a
  slow redraw, but only for 0.5 s after the program last set one. When the SSH
  session ends, `carlink.py` sees its stdin close and exits, throttle 0.
- **Recordings** (`.rbelog`) hold every packet both ways with the laptop's
  receive time; `link.replay()` reads one back as scans, commands and events.

## For instructors

- **Packaging:** `Project/make_kit.sh` builds `Project/dist/rbe595-project-kit.zip`
  for the students: `rbe595/` and `car/` (symlinks to `Assets/rbe595` and
  `Project/car`) resolved, and no recordings, maps, home tracks or instructors'
  car files. Its tests pass from the unzipped copy.
- **The cars' LiDAR fix:** the course's car setup notes edit the stock launcher
  to start `rplidar_composition`; `setup_car.py` checks for that edit and makes
  it on a car that lacks it (tested on racer-1-1, Nov 25, including a reboot).
- **Testing the real world without a car:** `run.py ... --world real --replay
  logs/<drive>.rbelog --replay-speed 4` plays a recording as the car (commands
  go nowhere; add `--no-predict`, since the predictor replays commands the
  recording ignored). `test_kit.py`'s `test_real_world_replay` does this on a
  simulated drive.
- **Car image facts that the setup handles** (measured on racer-1-1, Nov 23;
  `../bringup/README.md`): the stock launcher asks for `rplidar_node`, which the
  image lacks, so with the LiDAR plugged in at boot the whole `deepracer-core`
  service fails; a non-root process discovers the stock (root) nodes but gets
  none of their data; and ROS 2 Jazzy discovers across the subnet by default.
- **Placeholders:** `cars/nominal.json` holds guesses until system ID and the
  bring-up measurements replace them: the throttle map, the time constants, the
  delay, and the estimate's rate, latency and noise. `tracks/draft.json` stands in
  for the lab track until it is mapped.
