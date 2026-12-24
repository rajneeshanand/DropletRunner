#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import numpy as np
import time
import os
import datetime
import json
import threading

from droplet_state.path_tracker import PathTracker


class PIDLookaheadController(Node):
    def __init__(self):
        super().__init__('pid_controller_lookahead')

        # parameters (override with --ros-args -p name:=value)
        self.declare_parameter('K_p', 4.0)
        self.declare_parameter('K_i', 0.1)
        self.declare_parameter('K_d', 2.0)
        self.declare_parameter('lookahead_mode', 'mean')   # mean | far | index
        self.declare_parameter('lookahead_index', 2)       # used only if mode == index
        self.declare_parameter('start_tolerance_mm', 15.0) # droplet must be this close to start

        self.K_p = float(self.get_parameter('K_p').value)
        self.K_i = float(self.get_parameter('K_i').value)
        self.K_d = float(self.get_parameter('K_d').value)
        self.lookahead_mode = str(self.get_parameter('lookahead_mode').value)
        self.lookahead_index = int(self.get_parameter('lookahead_index').value)
        self.start_tolerance = float(self.get_parameter('start_tolerance_mm').value)
        self.start_distance = None

        if self.lookahead_mode not in ('mean', 'far', 'index'):
            raise ValueError(f"lookahead_mode must be mean, far or index, got {self.lookahead_mode}")
        if not 0 <= self.lookahead_index <= 4:
            raise ValueError("lookahead_index must be in 0..4")

        # fixed settings, identical to pid_controller.py
        self.max_integral = 25.0      # anti-windup clamp on integral of error
        self.sign_m1 = 1.0            # same motor signs as the original PID
        self.sign_m2 = -1.0
        self.max_action = 150.0       # mA, same as MBRL action limit
        self.max_steps = 600          # 30 s at 20 Hz
        self.dt = 0.05                # 20 Hz

        self.motor_pub = self.create_publisher(Float32MultiArray, '/motor_commands', 10)
        self.state_sub = self.create_subscription(
            Float32MultiArray, '/droplet_state', self.state_callback, 10)

        # PathTracker, same file lookup as pid_controller.py
        possible_paths = [
            os.path.join(os.path.dirname(__file__), '..', 'config', 'path_waypoints_mm.json'),
            os.path.expanduser('~/droplet_runner_ws/src/droplet_state/config/path_waypoints_mm.json'),
        ]
        waypoints_file = next((p for p in possible_paths if os.path.exists(p)), None)
        if waypoints_file is None:
            self.get_logger().error("Could not find path_waypoints_mm.json for PathTracker!")
            raise FileNotFoundError("path_waypoints_mm.json not found")
        self.path_tracker = PathTracker(waypoints_file)
        self.total_path_length = self.path_tracker.total_length

        # record which geometry the symlink points to, for traceability
        resolved = os.path.realpath(waypoints_file)
        self.geometry_file = os.path.basename(resolved)
        self.geometry = (self.geometry_file
                         .replace('path_waypoints_mm_', '')
                         .replace('.json', '')) or 'unknown'

        # state
        self.current_state = None
        self.prev_error = np.zeros(2)
        self.integral_error = np.zeros(2)
        self.first_step = True
        self.last_lookahead = None
        self.step_count = 0
        self.episode_count = 0
        self.running = False
        self.start_time = None
        self.action_log_file = None
        self.results = []
        self.current_episode_data = self._empty_episode()

        # results file for this run (never overwrites the original PID results)
        run_ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        out_dir = os.path.expanduser('~/droplet_runner_ws/pid_lookahead_results')
        os.makedirs(out_dir, exist_ok=True)
        self.results_path = os.path.join(
            out_dir,
            f"{self.geometry}_{self.lookahead_mode}_Kp{self.K_p:g}_Ki{self.K_i:g}_Kd{self.K_d:g}_{run_ts}.json")

        self.get_logger().info("=" * 60)
        self.get_logger().info("LOOKAHEAD PID BASELINE CONTROLLER")
        self.get_logger().info(f"  Geometry file: {self.geometry_file}")
        self.get_logger().info(f"  Path length: {self.total_path_length:.1f} mm")
        self.get_logger().info(f"  K_p = {self.K_p}, K_i = {self.K_i}, K_d = {self.K_d}")
        mode_txt = self.lookahead_mode + (
            f" (point {self.lookahead_index})" if self.lookahead_mode == 'index' else '')
        self.get_logger().info(f"  Lookahead mode: {mode_txt}")
        self.get_logger().info(f"  Max action: +/-{self.max_action} mA, max steps: {self.max_steps}")
        s0 = self.path_tracker.waypoints[0]
        self.get_logger().info(
            f"  Start point: ({s0[0]:.1f}, {s0[1]:.1f}) mm, start tolerance: {self.start_tolerance:.0f} mm")
        self.get_logger().info(f"  Results file: {self.results_path}")
        self.get_logger().info("=" * 60)
        self.get_logger().info("Place droplet at START and press Enter...")

        self.control_timer = self.create_timer(self.dt, self.control_loop)
        self.input_thread = threading.Thread(target=self.wait_for_input, daemon=True)
        self.input_thread.start()

    # helpers
    @staticmethod
    def _empty_episode():
        return {'positions': [], 'actions': [], 'progress': [], 'timestamps': [], 'tilt': [], 'detected': []}

    def state_callback(self, msg):
        self.current_state = np.array(msg.data)

    def distance_to_start(self):
        #Distance (mm) from the current droplet estimate to the first waypoint
        if self.current_state is None:
            return None
        pos = np.array(self.current_state[:2], dtype=float)
        return float(np.linalg.norm(pos - self.path_tracker.waypoints[0]))

    def wait_for_input(self):
        while rclpy.ok():
            input("\n>>> Press ENTER to start a new episode...")
            if self.running:
                continue
            d = self.distance_to_start()
            if d is None:
                self.get_logger().warn("No droplet state received yet. Check the camera and estimator.")
                continue
            det_now = self.current_state[4] if len(self.current_state) > 4 else 1.0
            if det_now < 1.0:
                self.get_logger().warn(
                    "Camera is NOT detecting the droplet right now (detected="
                    f"{det_now:.1f}). Check /debug_image, lighting and droplet dye, then press ENTER again.")
                continue
            if d > self.start_tolerance:
                s = self.path_tracker.waypoints[0]
                x, y = self.current_state[0], self.current_state[1]
                self.get_logger().warn(
                    f"Droplet is {d:.1f} mm from the start (limit {self.start_tolerance:.0f} mm). "
                    f"Droplet at ({x:.1f}, {y:.1f}), start at ({s[0]:.1f}, {s[1]:.1f}). "
                    f"Move it onto the start mark and press ENTER again.")
                continue
            self.start_distance = d
            self.start_episode()

    def select_target(self, lookahead):
        # Build the tracking target from the five lookahead points (shape 5x2)
        if self.lookahead_mode == 'mean':
            return lookahead.mean(axis=0)
        if self.lookahead_mode == 'far':
            return lookahead[-1]
        return lookahead[self.lookahead_index]

    # episodes
    def start_episode(self):
        self.episode_count += 1
        self.step_count = 0
        self.prev_error = np.zeros(2)
        self.integral_error = np.zeros(2)
        self.first_step = True
        self.last_lookahead = None
        self.current_episode_data = self._empty_episode()
        self.path_tracker.reset()

        ts = datetime.datetime.now().strftime('%H%M%S')
        log_dir = os.path.expanduser('~/droplet_runner_ws/pid_lookahead_logs')
        os.makedirs(log_dir, exist_ok=True)
        logpath = os.path.join(
            log_dir, f'pidLA_{self.geometry}_{self.lookahead_mode}_ep{self.episode_count:02d}_{ts}.csv')
        self.action_log_file = open(logpath, 'w')
        self.action_log_file.write(
            "step,x_mm,y_mm,target_x,target_y,action_norm1,action_norm2,current1,current2,progress,alpha,beta,detected\n")

        self.start_time = time.time()
        self.running = True
        self.get_logger().info(f"\n--- Episode {self.episode_count} STARTED (lookahead PID) ---")

    def end_episode(self, success, reason=""):
        self.running = False
        elapsed = time.time() - self.start_time if self.start_time else 0.0

        stop_msg = Float32MultiArray()
        stop_msg.data = [0.0, 0.0]
        self.motor_pub.publish(stop_msg)

        if self.action_log_file is not None:
            self.action_log_file.close()
            self.action_log_file = None

        max_progress = max(self.current_episode_data['progress'], default=0.0)
        det_list = self.current_episode_data['detected']
        det_rate = 100.0 * float(np.mean(np.array(det_list) >= 1.0)) if det_list else 0.0
        result = {
            'episode': self.episode_count,
            'success': bool(success),
            'reason': reason,
            'steps': self.step_count,
            'time_seconds': round(elapsed, 2),
            'detection_rate_percent': round(det_rate, 1),
            'start_distance_mm': None if self.start_distance is None else round(self.start_distance, 1),
            'max_progress_mm': round(max_progress, 1),
            'progress_percent': round(100.0 * max_progress / self.total_path_length, 1),
            'positions': self.current_episode_data['positions'],
            'actions': self.current_episode_data['actions'],
            'progress': self.current_episode_data['progress'],
            'timestamps': self.current_episode_data['timestamps'],
            'tilt_alpha_beta': self.current_episode_data['tilt'],
        }
        self.results.append(result)

        status = "SUCCESS" if success else "FAILED"
        self.get_logger().info(f"\n--- Episode {self.episode_count} {status} ---")
        self.get_logger().info(f"  Reason: {reason}")
        self.get_logger().info(f"  Steps: {self.step_count}, Time: {elapsed:.1f}s")
        self.get_logger().info(f"  Camera detection rate: {det_rate:.0f}% of steps")
        if det_rate < 80.0:
            self.get_logger().warn(
                "  WARNING: droplet was detected in fewer than 80% of steps. "
                "This episode ran mostly blind. Fix detection before continuing.")
        self.get_logger().info(
            f"  Progress: {max_progress:.1f} / {self.total_path_length:.1f} mm "
            f"({result['progress_percent']}%)")

        self.save_results()

        n_succ = sum(r['success'] for r in self.results)
        self.get_logger().info(
            f"\n  Running total: {n_succ}/{len(self.results)} success "
            f"({100 * n_succ / len(self.results):.0f}%)")
        self.get_logger().info("\nPlace droplet at START and press Enter for next episode...")

    def save_results(self):
        if self.results:
            n_succ = sum(r['success'] for r in self.results)
            avg_prog = float(np.mean([r['max_progress_mm'] for r in self.results]))
            summary = {
                'total_episodes': len(self.results),
                'successes': n_succ,
                'success_rate': round(100 * n_succ / len(self.results), 1),
                'avg_progress_mm': round(avg_prog, 1),
                'avg_progress_percent': round(100 * avg_prog / self.total_path_length, 1),
            }
        else:
            summary = {}

        output = {
            'controller': 'Lookahead PID',
            'geometry_file': self.geometry_file,
            'total_path_length_mm': round(self.total_path_length, 1),
            'parameters': {
                'K_p': self.K_p, 'K_i': self.K_i, 'K_d': self.K_d,
                'lookahead_mode': self.lookahead_mode,
                'lookahead_index': self.lookahead_index,
                'lookahead_spacing_mm': 10.0,
                'n_lookahead_points': 5,
                'sign_m1': self.sign_m1, 'sign_m2': self.sign_m2,
                'max_action_mA': self.max_action,
                'max_integral': self.max_integral,
                'max_steps': self.max_steps,
                'dt_s': self.dt,
                'max_deviation_mm': self.path_tracker.max_deviation,
                'goal_radius_mm': self.path_tracker.goal_radius,
                'start_tolerance_mm': self.start_tolerance,
            },
            'summary': summary,
            'episodes': self.results,
        }
        with open(self.results_path, 'w') as f:
            json.dump(output, f, indent=2)
        self.get_logger().info(f"  Results saved to {self.results_path}")

    # control
    def control_loop(self):
        if not self.running or self.current_state is None:
            return

        self.step_count += 1

        x_mm = self.current_state[0]
        y_mm = self.current_state[1]
        alpha = self.current_state[2] if len(self.current_state) > 2 else 0.0
        beta = self.current_state[3] if len(self.current_state) > 3 else 0.0
        detected = self.current_state[4] if len(self.current_state) > 4 else 1.0
        pos = np.array([x_mm, y_mm])

        # Progress and termination: identical to pid_controller.py and policy_runner.py
        if detected > 0.5:
            track_result = self.path_tracker.update([x_mm, y_mm])
        else:
            track_result = self.path_tracker.update([0.0, 0.0])
        progress = track_result['progress']
        path_distance = track_result['distance']

        self.current_episode_data['positions'].append([float(x_mm), float(y_mm)])
        self.current_episode_data['progress'].append(float(progress))
        self.current_episode_data['timestamps'].append(time.time() - self.start_time)

        if track_result['done']:
            if track_result['success']:
                self.end_episode(True, f"Reached goal! progress={progress:.1f}mm")
            else:
                self.end_episode(False, f"Deviation too large: {path_distance:.1f}mm")
            return

        if self.step_count >= self.max_steps:
            self.end_episode(False, f"Max steps reached: {self.max_steps}")
            return

        # Same lookahead points the MBRL policy receives (5 points, 10 mm apart).
        # If the droplet is not detected this frame, keep the last valid points
        # so the target does not jump to the (0, 0) placeholder.
        if detected > 0.5 or self.last_lookahead is None:
            lookahead = np.asarray(track_result['lookahead_points'], dtype=float)
            if detected > 0.5:
                self.last_lookahead = lookahead
        else:
            lookahead = self.last_lookahead

        target = self.select_target(lookahead)
        error = target - pos   # [error_x, error_y] in mm

        # derivative (no kick on the first step)
        if self.first_step:
            self.prev_error = error.copy()
            self.first_step = False
        d_error = (error - self.prev_error) / self.dt
        self.prev_error = error.copy()

        # integral with anti-windup (same clamp as original)
        self.integral_error += error * self.dt
        self.integral_error = np.clip(self.integral_error, -self.max_integral, self.max_integral)

        # Motor 1 acts on error[0], Motor 2 on error[1], same as original
        motor1_cmd = self.sign_m1 * (self.K_p * error[0] + self.K_i * self.integral_error[0]
                                     + self.K_d * d_error[0])
        motor2_cmd = self.sign_m2 * (self.K_p * error[1] + self.K_i * self.integral_error[1]
                                     + self.K_d * d_error[1])
        motor1_cmd = float(np.clip(motor1_cmd, -self.max_action, self.max_action))
        motor2_cmd = float(np.clip(motor2_cmd, -self.max_action, self.max_action))

        cmd_msg = Float32MultiArray()
        cmd_msg.data = [motor1_cmd, motor2_cmd]
        self.motor_pub.publish(cmd_msg)

        self.current_episode_data['actions'].append([motor1_cmd, motor2_cmd])
        self.current_episode_data['tilt'].append([float(alpha), float(beta)])
        self.current_episode_data['detected'].append(float(detected))

        if self.action_log_file is not None:
            self.action_log_file.write(
                f"{self.step_count},{x_mm:.2f},{y_mm:.2f},{target[0]:.2f},{target[1]:.2f},"
                f"{motor1_cmd / self.max_action:.4f},{motor2_cmd / self.max_action:.4f},"
                f"{motor1_cmd:.1f},{motor2_cmd:.1f},{progress:.1f},"
                f"{alpha:.2f},{beta:.2f},{detected:.1f}\n")

        if self.step_count % 40 == 0:
            self.get_logger().info(
                f"  Step {self.step_count:4d} | pos=({x_mm:.1f}, {y_mm:.1f}) | "
                f"target=({target[0]:.1f}, {target[1]:.1f}) | "
                f"err=({error[0]:.1f}, {error[1]:.1f}) | "
                f"cmd=({motor1_cmd:.0f}, {motor2_cmd:.0f}) | "
                f"progress={progress:.1f}mm ({100 * progress / self.total_path_length:.0f}%)")


def main(args=None):
    rclpy.init(args=args)
    node = PIDLookaheadController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("\nShutting down lookahead PID controller...")
        stop_msg = Float32MultiArray()
        stop_msg.data = [0.0, 0.0]
        node.motor_pub.publish(stop_msg)
        if node.action_log_file is not None:
            node.action_log_file.close()
            node.action_log_file = None
        node.save_results()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
