# MPC baseline (I-shape)

Short-horizon model predictive control (MPC) baseline used in the revised manuscript
(SI Note S1.6, Table S4, Fig. S6).

## Files

| File | Content |
|---|---|
| `mpc_core.py` | Reduced-order model (tilt lag, viscous sliding along and across the path), Kalman filter with an input-disturbance estimate (offset-free MPC), and the box-constrained QP solved by FISTA |
| `mpc_controller.py` | ROS 2 node that runs the MPC on the hardware at 20 Hz, logs every episode, and writes the session summary |
| `Ishape_N15_v2_20261224_110429.json` | Session summary of the 20 evaluation episodes (parameters, outcome and progress of each episode) |
| `mpc_logs/mpc_Ishape_epXX_*.csv` | Per-step log of each evaluation episode |

## Controller settings

Horizon N = 15 steps (0.75 s), reference speed 2 mm per step (40 mm/s), action limit ±150 mA,
20 Hz control, 600-step (30 s) limit. All settings were fixed before the evaluation episodes.

## Log columns

`step, x_mm, y_mm` droplet position; `s_meas, q_meas` measured position along and across the path;
`s_est, vs_est, q_est` filter estimates; `a_s, a_q` commands in the path frame (mA);
`current1, current2` motor currents (mA); `progress` path progress (mm); `alpha, beta` tilt estimate;
`detected` camera detection flag; `solve_ms` QP solution time; `d_s_est, d_q_est` estimated input disturbance (mA).

## Running

The node uses the same sensing pipeline and `PathTracker` as the learned policy
(`droplet_state` package, I-shape waypoint file `path_waypoints_mm_Ishape.json`):

```
python3 mpc_controller.py --ros-args -p N:=15 -p v_ref:=2.0
```

## Success criterion

As for all controllers in the paper, an episode is counted as successful when its maximum path
progress, recomputed from the logged droplet positions, reaches at least 90% of the path length
(113.0 mm). Result: 17 of 20 episodes.
