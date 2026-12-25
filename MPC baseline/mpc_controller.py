#!/usr/bin/env python3
import os
import sys
import json
import time
import datetime
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mpc_core import MPC, path_to_motor           # noqa: E402
from droplet_state.path_tracker import PathTracker  # noqa: E402


class MPCController(Node):
    def __init__(self):
        super().__init__('mpc_controller')

        self.declare_parameter('N', 15)                   # horizon, steps of 50 ms
        self.declare_parameter('v_ref', 2.0)              # reference speed, mm per step (2.0 = 40 mm/s)
        self.declare_parameter('w_s', 1.0)                # weight on progress tracking
        self.declare_parameter('w_q', 0.2)                # weight on lateral position
        self.declare_parameter('w_u', 2e-5)               # weight on command size
        self.declare_parameter('w_du', 2e-4)              # weight on command change
        self.declare_parameter('q_d', 25.0)               # disturbance random-walk variance, mA^2 per step
        self.declare_parameter('start_tolerance_mm', 15.0)

        self.N = int(self.get_parameter('N').value)
        self.v_ref = float(self.get_parameter('v_ref').value)
        self.w = dict(w_s=float(self.get_parameter('w_s').value),
                      w_q=float(self.get_parameter('w_q').value),
                      w_u=float(self.get_parameter('w_u').value),
                      w_du=float(self.get_parameter('w_du').value),
                      q_d=float(self.get_parameter('q_d').value))
        self.start_tolerance = float(self.get_parameter('start_tolerance_mm').value)

        self.max_action = 150.0
        self.max_steps = 600
        self.dt = 0.05

        self.motor_pub = self.create_publisher(Float32MultiArray, '/motor_commands', 10)
        self.state_sub = self.create_subscription(
            Float32MultiArray, '/droplet_state', self.state_callback, 10)

        # PathTracker, same file lookup as the PID nodes
        possible_paths = [
            os.path.join(os.path.dirname(__file__), '..', 'config', 'path_waypoints_mm.json'),
            os.path.expanduser('~/droplet_runner_ws/src/droplet_state/config/path_waypoints_mm.json'),
        ]
        waypoints_file = next((p for p in possible_paths if os.path.exists(p)), None)
        if waypoints_file is None:
            raise FileNotFoundError("path_waypoints_mm.json not found")
        self.path_tracker = PathTracker(waypoints_file)
        self.total_path_length = self.path_tracker.total_length
        self.geometry_file = os.path.basename(os.path.realpath(waypoints_file))
        self.geometry = self.geometry_file.replace('path_waypoints_mm_', '').replace('.json', '')
        if self.geometry != 'Ishape':
            self.get_logger().warn("This MPC node uses a straight path frame and is meant for the I-shape only.")

        # straight path frame from first to last waypoint
        w = self.path_tracker.waypoints
        self.P0 = w[0].copy()
        self.Uvec = (w[-1] - w[0]) / np.linalg.norm(w[-1] - w[0])
        self.Nvec = np.array([-self.Uvec[1], self.Uvec[0]])

        self.mpc = MPC(N=self.N, v_ref=self.v_ref, s_goal=self.total_path_length, **self.w)

        # state
        self.current_state = None
        self.last_meas_xy = None
        self.step_count = 0
        self.episode_count = 0
        self.running = False
        self.start_time = None
        self.start_distance = None
        self.action_log_file = None
        self.results = []
        self.current_episode_data = self._empty_episode()

        run_ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = os.path.expanduser('~/droplet_runner_ws/mpc_results')
        os.makedirs(out_dir, exist_ok=True)
        self.results_path = os.path.join(out_dir, f"{self.geometry}_N{self.N}_v{self.v_ref:g}_{run_ts}.json")

        self.get_logger().info("=" * 60)
        self.get_logger().info("MPC BASELINE CONTROLLER (reduced-order model)")
        self.get_logger().info(f"  Geometry file: {self.geometry_file}")
        self.get_logger().info(f"  Path length: {self.total_path_length:.1f} mm")
        self.get_logger().info(f"  Horizon N = {self.N} steps ({self.N * self.dt:.2f} s), v_ref = {self.v_ref} mm/step")
        self.get_logger().info(f"  Weights: {self.w}")
        self.get_logger().info(f"  Start point: ({self.P0[0]:.1f}, {self.P0[1]:.1f}) mm, start tolerance: {self.start_tolerance:.0f} mm")
        self.get_logger().info(f"  Results file: {self.results_path}")
        self.get_logger().info("=" * 60)
        self.get_logger().info("Place droplet at START and press Enter...")

        self.control_timer = self.create_timer(self.dt, self.control_loop)
        threading.Thread(target=self.wait_for_input, daemon=True).start()

    # helpers
    @staticmethod
    def _empty_episode():
        return {'positions': [], 'actions': [], 'progress': [], 'timestamps': [],
                'tilt': [], 'detected': [], 'solve_ms': []}

    def state_callback(self, msg):
        self.current_state = np.array(msg.data)

    def to_path(self, xy):
        d = np.asarray(xy, float) - self.P0
        return float(d @ self.Uvec), float(d @ self.Nvec)

    def wait_for_input(self):
        while rclpy.ok():
            input("\n>>> Press ENTER to start a new episode...")
            if self.running:
                continue
            if self.current_state is None:
                self.get_logger().warn("No droplet state received yet. Check the camera and estimator.")
                continue
            det_now = self.current_state[4] if len(self.current_state) > 4 else 1.0
            if det_now < 1.0:
                self.get_logger().warn("Camera is NOT detecting the droplet right now. "
                                       "Check /debug_image, lighting and droplet dye, then press ENTER again.")
                continue
            d = float(np.linalg.norm(self.current_state[:2] - self.P0))
            if d > self.start_tolerance:
                self.get_logger().warn(
                    f"Droplet is {d:.1f} mm from the start (limit {self.start_tolerance:.0f} mm). "
                    f"Move it onto the start mark and press ENTER again.")
                continue
            self.start_distance = d
            self.start_episode()

    # episodes
    def start_episode(self):
        self.episode_count += 1
        self.step_count = 0
        self.current_episode_data = self._empty_episode()
        self.path_tracker.reset()
        self.mpc.reset()
        self.last_meas_xy = None

        ts = datetime.datetime.now().strftime('%H%M%S')
        log_dir = os.path.expanduser('~/droplet_runner_ws/mpc_logs')
        os.makedirs(log_dir, exist_ok=True)
        logpath = os.path.join(log_dir, f'mpc_{self.geometry}_ep{self.episode_count:02d}_{ts}.csv')
        self.action_log_file = open(logpath, 'w')
        self.action_log_file.write(
            "step,x_mm,y_mm,s_meas,q_meas,s_est,vs_est,q_est,a_s,a_q,current1,current2,"
            "progress,alpha,beta,detected,solve_ms,d_s_est,d_q_est\n")

        self.start_time = time.time()
        self.running = True
        self.get_logger().info(f"\n--- Episode {self.episode_count} STARTED (MPC) ---")

    def end_episode(self, success, reason=""):
        self.running = False
        elapsed = time.time() - self.start_time if self.start_time else 0.0
        stop = Float32MultiArray(); stop.data = [0.0, 0.0]
        self.motor_pub.publish(stop)
        if self.action_log_file is not None:
            self.action_log_file.close(); self.action_log_file = None

        ep = self.current_episode_data
        max_progress = max(ep['progress'], default=0.0)
        det = np.array(ep['detected']) if ep['detected'] else np.zeros(1)
        det_rate = 100.0 * float(np.mean(det >= 1.0))
        solve = np.array(ep['solve_ms']) if ep['solve_ms'] else np.zeros(1)
        self.results.append({
            'episode': self.episode_count, 'success': bool(success), 'reason': reason,
            'steps': self.step_count, 'time_seconds': round(elapsed, 2),
            'detection_rate_percent': round(det_rate, 1),
            'start_distance_mm': None if self.start_distance is None else round(self.start_distance, 1),
            'max_progress_mm': round(max_progress, 1),
            'progress_percent': round(100.0 * max_progress / self.total_path_length, 1),
            'solve_ms_median': round(float(np.median(solve)), 2),
            'solve_ms_max': round(float(np.max(solve)), 2),
            **{k: ep[k] for k in ('positions', 'actions', 'progress', 'timestamps', 'tilt', 'detected')},
        })
        self.get_logger().info(f"\n--- Episode {self.episode_count} {'SUCCESS' if success else 'FAILED'} ---")
        self.get_logger().info(f"  Reason: {reason}")
        self.get_logger().info(f"  Steps: {self.step_count}, Time: {elapsed:.1f}s, "
                               f"camera detection {det_rate:.0f}%, MPC solve median {np.median(solve):.1f} ms")
        if det_rate < 80.0:
            self.get_logger().warn("  WARNING: droplet detected in fewer than 80% of steps. Check the camera.")
        self.save_results()
        n_succ = sum(r['success'] for r in self.results)
        self.get_logger().info(f"\n  Running total: {n_succ}/{len(self.results)} success")
        self.get_logger().info("\nPlace droplet at START and press Enter for next episode...")

    def save_results(self):
        n_succ = sum(r['success'] for r in self.results)
        out = {
            'controller': 'MPC, reduced-order model',
            'geometry_file': self.geometry_file,
            'total_path_length_mm': round(self.total_path_length, 1),
            'parameters': {'N': self.N, 'v_ref_mm_per_step': self.v_ref, **self.w,
                           'model': self.mpc.p, 'max_action_mA': self.max_action,
                           'max_steps': self.max_steps, 'dt_s': self.dt,
                           'start_tolerance_mm': self.start_tolerance},
            'summary': {'total_episodes': len(self.results), 'successes': n_succ},
            'episodes': self.results,
        }
        with open(self.results_path, 'w') as f:
            json.dump(out, f, indent=2)

    # control
    def control_loop(self):
        if not self.running or self.current_state is None:
            return
        self.step_count += 1
        x_mm, y_mm = float(self.current_state[0]), float(self.current_state[1])
        alpha = self.current_state[2] if len(self.current_state) > 2 else 0.0
        beta = self.current_state[3] if len(self.current_state) > 3 else 0.0
        detected = self.current_state[4] if len(self.current_state) > 4 else 1.0

        # progress and termination: identical to the PID nodes and policy_runner
        track = self.path_tracker.update([x_mm, y_mm] if detected > 0.5 else [0.0, 0.0])
        progress, path_distance = track['progress'], track['distance']
        ep = self.current_episode_data
        ep['positions'].append([x_mm, y_mm]); ep['progress'].append(float(progress))
        ep['timestamps'].append(time.time() - self.start_time)
        if track['done']:
            self.end_episode(bool(track['success']),
                             f"Reached goal! progress={progress:.1f}mm" if track['success']
                             else f"Deviation too large: {path_distance:.1f}mm")
            return
        if self.step_count >= self.max_steps:
            self.end_episode(False, f"Max steps reached: {self.max_steps}")
            return

        # measurement: every step with a camera detection updates the filter. An unchanged
        # position means the droplet did not move, which the filter must see.
        meas = None; new_frame = False
        if detected >= 1.0:
            meas = self.to_path((x_mm, y_mm))
            new_frame = True
            self.last_meas_xy = (x_mm, y_mm)
        self.mpc.update(meas, new_frame)

        t0 = time.perf_counter()
        a_path = self.mpc.act()
        solve_ms = 1e3 * (time.perf_counter() - t0)

        c = np.clip(path_to_motor(a_path, self.Uvec, self.Nvec), -self.max_action, self.max_action)
        msg = Float32MultiArray(); msg.data = [float(c[0]), float(c[1])]
        self.motor_pub.publish(msg)

        ep['actions'].append([float(c[0]), float(c[1])])
        ep['tilt'].append([float(alpha), float(beta)])
        ep['detected'].append(float(detected))
        ep['solve_ms'].append(solve_ms)

        if self.action_log_file is not None:
            sm, qm = meas if meas is not None else (float('nan'), float('nan'))
            xs = self.mpc.x
            self.action_log_file.write(
                f"{self.step_count},{x_mm:.2f},{y_mm:.2f},{sm:.2f},{qm:.2f},{xs[2]:.2f},{xs[1]:.3f},{xs[5]:.2f},"
                f"{a_path[0]:.1f},{a_path[1]:.1f},{c[0]:.1f},{c[1]:.1f},{progress:.1f},"
                f"{alpha:.2f},{beta:.2f},{detected:.1f},{solve_ms:.2f},{xs[6]:.1f},{xs[7]:.1f}\n")
        if self.step_count % 40 == 0:
            self.get_logger().info(
                f"  Step {self.step_count:4d} | s_est={self.mpc.x[2]:.1f} mm | cmd=({c[0]:.0f}, {c[1]:.0f}) mA | "
                f"progress={progress:.1f} mm | solve {solve_ms:.1f} ms")


def main(args=None):
    rclpy.init(args=args)
    node = MPCController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            stop = Float32MultiArray(); stop.data = [0.0, 0.0]
            node.motor_pub.publish(stop)
        except Exception:
            pass
        if node.action_log_file is not None:
            node.action_log_file.close()
        node.save_results()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
