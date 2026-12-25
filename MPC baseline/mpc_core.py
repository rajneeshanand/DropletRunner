import numpy as np

# parameters copied from surrogate_ishape.PAR (oil factor set to its nominal value 1.0)
PAR = dict(k_lag=0.45, k_drive=0.40, damp_s=0.62, damp_q=0.55, k_lat=0.45, mA=60.0, a_max=150.0,
           q_w=-4.8, oil_nominal=1.0)


def model_matrices(p=PAR):
    """Linear reduced-order model x' = A x + B a (a in mA, path frame)."""
    k, kd, ds, dq, kl, mA = p['k_lag'], p['k_drive'] / p['oil_nominal'], p['damp_s'], p['damp_q'], p['k_lat'], p['mA']
    # one axis block, state [th, v, pos]; th' = (1-k) th + (k/mA) a, v' = d v + c th', pos' = pos + v'
    def block(d, c):
        A = np.array([[1 - k, 0, 0],
                      [c * (1 - k), d, 0],
                      [c * (1 - k), d, 1]])
        B = np.array([[k / mA], [c * k / mA], [c * k / mA]])
        return A, B
    As, Bs = block(ds, kd)
    Aq, Bq = block(dq, kl)
    A = np.zeros((6, 6)); B = np.zeros((6, 2))
    A[:3, :3] = As; A[3:, 3:] = Aq
    B[:3, 0:1] = Bs; B[3:, 1:2] = Bq
    return A, B


def augmented_matrices(p=PAR):
    A, B = model_matrices(p)
    Aa = np.zeros((8, 8)); Aa[:6, :6] = A; Aa[:6, 6:] = B; Aa[6:, 6:] = np.eye(2)
    Ba = np.zeros((8, 2)); Ba[:6] = B
    return Aa, Ba


class MPC:
    def __init__(self, N=15, v_ref=2.0, q_ref=None, w_s=1.0, w_q=0.2, w_u=2e-5, w_du=2e-4,
                 s_goal=113.0, iters=200, q_d=25.0, p=PAR):
        self.p = p
        self.A, self.B = augmented_matrices(p)
        self.N, self.v_ref, self.s_goal = N, v_ref, s_goal
        self.q_ref = p['q_w'] if q_ref is None else q_ref
        self.iters = iters
        self.q_d = q_d          # random-walk variance of the disturbance (mA^2 per step)
        nx, nu = 8, 2
        # prediction matrices X = Phi x0 + Gam U   (X stacks x1..xN, U stacks a0..a_{N-1})
        Phi = np.zeros((N * nx, nx)); Gam = np.zeros((N * nx, N * nu))
        Ak = np.eye(nx)
        for i in range(N):
            Ak = self.A @ Ak
            Phi[i * nx:(i + 1) * nx] = Ak
            for j in range(i + 1):
                Gam[i * nx:(i + 1) * nx, j * nu:(j + 1) * nu] = np.linalg.matrix_power(self.A, i - j) @ self.B
        # outputs: s (index 2) and q (index 5)
        C = np.zeros((2 * N, N * nx))
        for i in range(N):
            C[2 * i, i * nx + 2] = 1.0
            C[2 * i + 1, i * nx + 5] = 1.0
        self.CPhi, self.CGam = C @ Phi, C @ Gam
        self.Wy = np.diag(np.tile([w_s, w_q], N))
        # command size and command change penalties
        D = np.eye(N * nu) - np.eye(N * nu, k=-nu)
        self.Ru = w_u * np.eye(N * nu)
        self.Rdu = w_du * D.T @ D
        self.D = D
        self.w_du = w_du
        self.H = self.CGam.T @ self.Wy @ self.CGam + self.Ru + self.Rdu
        self.L = np.linalg.eigvalsh(self.H).max()
        self.nu = nu
        self.U_prev = np.zeros(N * nu)
        self.reset()

    def reset(self):
        self.x = np.zeros(8)            # Kalman state [th_s, vs, s, th_q, vq, q, d_s, d_q]
        self.P = np.diag([1e-6, 4.0, 25.0, 1e-6, 4.0, 25.0, 30.0 ** 2, 30.0 ** 2])
        self.initialized = False
        self.a_last = np.zeros(2)
        self.U_prev = np.zeros(self.N * self.nu)
        self.last_meas = None

    # state estimation
    def update(self, meas_sq, new_frame):
        """Kalman update with a measured (s, q); call once per control step."""
        Q = np.diag([1e-8, 0.5, 0.05, 1e-8, 0.3, 0.05, self.q_d, self.q_d])   # process noise (vs, s, vq, q, d)
        R = np.diag([1.1 ** 2, 0.25 ** 2])               # measurement noise, as in the surrogate sensor
        if not self.initialized and meas_sq is not None:
            self.x[2], self.x[5] = meas_sq
            self.initialized = True
            return
        # predict with the last applied command
        self.x = self.A @ self.x + self.B @ self.a_last
        self.P = self.A @ self.P @ self.A.T + Q
        if new_frame and meas_sq is not None:
            Hm = np.zeros((2, 8)); Hm[0, 2] = 1; Hm[1, 5] = 1
            S = Hm @ self.P @ Hm.T + R
            K = self.P @ Hm.T @ np.linalg.inv(S)
            self.x = self.x + K @ (np.asarray(meas_sq) - Hm @ self.x)
            self.P = (np.eye(8) - K @ Hm) @ self.P

    # control
    def act(self):
        N, nu, amax = self.N, self.nu, self.p['a_max']
        s0 = self.x[2]
        sref = np.minimum(s0 + self.v_ref * np.arange(1, N + 1), self.s_goal)
        yref = np.empty(2 * N); yref[0::2] = sref; yref[1::2] = self.q_ref
        e0 = self.CPhi @ self.x - yref
        # linear term, including the change penalty relative to the last applied command
        du0 = np.zeros(N * nu); du0[:nu] = self.a_last
        f = self.CGam.T @ self.Wy @ e0 - self.w_du * self.D.T @ du0
        # warm start from the shifted previous solution, then projected accelerated gradient
        U = np.r_[self.U_prev[nu:], self.U_prev[-nu:]]
        Y, t = U.copy(), 1.0
        step = 1.0 / self.L
        for _ in range(self.iters):
            U_new = np.clip(Y - step * (self.H @ Y + f), -amax, amax)
            t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
            Y = U_new + ((t - 1) / t_new) * (U_new - U)
            U, t = U_new, t_new
        self.U_prev = U
        self.a_last = U[:nu].copy()
        return self.a_last


def path_to_motor(a_path, U_vec, NRM_vec):
    F = a_path[0] * U_vec + a_path[1] * NRM_vec      # desired push in board frame
    return np.array([F[0], -F[1]])
