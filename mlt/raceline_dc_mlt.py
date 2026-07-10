import pinocchio as pin

import numpy as np
from track_import.track import Track
from mlt.vehicle import Vehicle, VehicleProperties
from mesh_refinement.collocation import PSCollocation
from mesh_refinement.mesh_refinement import MeshRefinement
import casadi as ca
from mlt.trajectory import Trajectory
import plotly.graph_objects as go
import plotly.express as px

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np


class MLTCollocation(PSCollocation):

    n_q: int = 5
    n_u: int = 3
    n_z: int = 4

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.track = Track.load(config["track"])
        self.start_t = 0
        self.end_t = 1

    def iteration(self, N: np.ndarray, warm_start: None | Trajectory = None):
        self.opti = ca.Opti()
        self.vehicle = Vehicle(self.config["vehicle_properties"], self.track, self.opti)

        dt = 1.0 / N

        Q_1_dot = self.opti.variable(N, 1) 
        Q_1_ddot = self.opti.variable(N, 1) 

        # Q, dQ, ddQ are (N) x (n_q).
        # TODO periodicity wraparound
        Q = self.opti.variable(N, self.n_q) 
        dQ = self.opti.variable(N, self.n_q) 
        ddQ = self.opti.variable(N, self.n_q) 
        Q_dot = []
        Q_ddot = []

        U = self.opti.variable(N, self.n_u)
        Z = self.opti.variable(N, self.n_z)

        J = 0  # Cost accumulator

        # Constraints for each segment k
        for n in range(N):

            self.opti.subject_to((dQ[n, :] + dQ[n - 1, :]) / 2 == (Q[n, :] - Q[n - 1, :]) / dt)
            self.opti.subject_to((ddQ[n, :] + ddQ[n - 1, :]) / 2 == (dQ[n, :] - dQ[n - 1, :]) / dt)
            self.opti.subject_to((Q_1_ddot[n, :] + Q_1_ddot[n - 1, :]) / 2 == (Q_1_dot[n, :] - Q_1_dot[n - 1, :]) / dt)

            Q_dot.append(dQ[n, :] * Q_1_dot[n, :])
            Q_ddot.append(ddQ[n, :] * Q_1_dot[n, :] ** 2 + dQ[n, :] * Q_1_ddot[n, :])

            # Collocation constraints
            self.vehicle.set_constraints(
                n * dt,
                Q_1_dot[n, :],
                Q_1_ddot[n, :],
                Q_dot[n],
                Q_ddot[n],
                Q[n, :],
                Z[n, :],
                U[n, :],
            )

            # Quadrature cost
            # dU = (2 / (t[k + 1] - t[k])) * ca.mtimes(D, U[k])

            lagrange_term = MLTCollocation.cost(
                Q_1_dot[n, :]
            )
            J += dt * lagrange_term

        # Initial guesses
        # Cold start guesses
        # Velocity
        # curvature = np.sqrt(
        #     np.sum(self.track.der_state(t_tau * self.track.length, 2)[:, :3] ** 2, axis=1)
        # )
        # b = self.track.tnb_better(t_tau * self.track.length)[2]

        # curvature[b[:, 2] < 0] *= -1
        
        # v_guess = 20
        # # self.opti.set_initial(
        # #     Q_1_dot[k][:, :],
        # #     np.clip(v_guess, 5, 90) / self.track.length,
        # # )

        # self.opti.set_initial(Q_1_dot[k][:, :], 30 / self.track.length)
        # # Vertical tire forces
        # for i in range(2):
        #     downforce = (
        #         self.vehicle.env.rho
        #         / 2
        #         * self.vehicle.prop.g_S
        #         * v_guess**2
        #         * self.vehicle.prop.a_Cz[i]
        #     )
        #     for j in range(2):
        #         self.opti.set_initial(
        #             Z[k][:, 2 * i + j],
        #             (
        #                 (self.vehicle.prop.m_sprung + self.vehicle.prop.m_unsprung)
        #                 * 9.81
        #                 / 4
        #                 + downforce / 2
        #             ),
        #         )

        # # q2
        # # self.opti.set_initial(Q[k][:, 0], q2[k])

        # # q4
        # self.opti.set_initial(
        #     Q[k][:, 2],
        #     -(self.vehicle.prop.m_sprung + self.vehicle.prop.m_unsprung)
        #     * 9.81
        #     / self.vehicle.prop.p(self.vehicle.prop.s_k),
        # )

        # # Fxa equal with initial drag
        # self.opti.set_initial(
        #     U[k][:, 0],
        #     0.5
        #     * self.vehicle.env.rho
        #     * self.vehicle.prop.g_S
        #     * self.vehicle.prop.a_Cx
        #     * v_guess**2,
        # )

        # # delta
        # wheelbase = sum(self.vehicle.prop.g_a)
        # delta_guess = np.atan(wheelbase * curvature)

        # self.opti.set_initial(U[k][:, 2], delta_guess[:-1])

        # Periodicity
        # self.opti.subject_to(Q[-1][-1, :] == Q[0][0, :])
        # self.opti.subject_to(dQ[-1][-1, :] == dQ[0][0, :])
        # self.opti.subject_to(Q_1_dot[-1][-1, :] == Q_1_dot[0][0, :])
        # self.opti.subject_to(Q_1_ddot[-1][-1, :] == Q_1_ddot[0][0, :])
        # self.opti.subject_to(Z[-1][-1, :] == Z[0][0, :])
        # self.opti.subject_to(U[-1][-1, :] == U[0][0, :])

        # --- Cold Start Guesses ---
        v_guess = 20
        
        # 1. Initialize track velocity to prevent 0/0 in slip calculations
        self.opti.set_initial(Q_1_dot, v_guess / self.track.length)
        
        # 2. Initialize vertical tire forces (Z) to static weight + downforce
        for i in range(2):
            downforce = (
                self.vehicle.env.rho
                / 2
                * self.vehicle.prop.g_S
                * v_guess**2
                * self.vehicle.prop.a_Cz[i]
            )
            for j in range(2):
                self.opti.set_initial(
                    Z[:, 2 * i + j],
                    (
                        (self.vehicle.prop.m_sprung + self.vehicle.prop.m_unsprung)
                        * 9.81
                        / 4
                        + downforce / 2
                    ),
                )
                
        # 3. Initialize aero drag (U[:, 0]) to match the v_guess
        self.opti.set_initial(
            U[:, 0],
            0.5
            * self.vehicle.env.rho
            * self.vehicle.prop.g_S
            * self.vehicle.prop.a_Cx
            * v_guess**2,
        )

        self.opti.minimize(J)

        ipopt_settings = {
            "ipopt.print_frequency_iter": 25,
            "print_time": 0,
            "ipopt.sb": "no",
            "ipopt.max_iter": 3000,
            "detect_simple_bounds": True,
            "ipopt.linear_solver": "ma97",
            "ipopt.mu_strategy": "adaptive",
            "ipopt.nlp_scaling_method": "gradient-based",
            "ipopt.bound_relax_factor": 1e-6,
            "ipopt.hessian_approximation": "exact",
            "ipopt.tol": 1e-4,
            # "ipopt.hessian_approximation": "limited-memory",
            # "ipopt.limited_memory_max_history": 30,
            # "ipopt.limited_memory_update_type": "bfgs",
            "ipopt.derivative_test": "none",
        }

        if warm_start is not None:
            ipopt_settings["ipopt.warm_start_init_point"] = "yes"
            ipopt_settings["ipopt.warm_start_bound_push"] = 1e-6
            ipopt_settings["ipopt.warm_start_mult_bound_push"] = 1e-6
            ipopt_settings["ipopt.mu_init"] = 1e-1

        # Solve!
        try:
            self.opti.solver("ipopt", ipopt_settings)
        except Exception as e:
            if "ipopt.linear_solver" in ipopt_settings:
                print(
                    f"Could not use solver {ipopt_settings['ipopt.linear_solver']}, using default!"
                )
                ipopt_settings["ipopt.linear_solver"] = "mumps"
                self.opti.solver("ipopt", ipopt_settings)

            else:
                raise e

        print(f"Solving with {self.opti.nx} variables.")
        try:
            sol = self.opti.solve()
            stats = sol.stats()
            print(f"Solve iteration succeeded in {stats['iter_count']} iterations")
        except:
            sol = self.opti.debug
            stats = sol.stats()
            print(f"Solve iteration failed after {stats['iter_count']} iteration...")

        print(f"Final cost: {sol.value(J)}")

        # --- 1. Extract values and create proper periodic uniform grid ---
        Q_num = sol.value(Q)
        U_num = sol.value(U)
        Z_num = sol.value(Z)
        v_num = sol.value(Q_1_dot) * self.track.length 
        
        N_nodes = Q_num.shape[0]
        # Use endpoint=False because node N-1 is L - ds, not L
        s_grid = np.linspace(0, self.track.length, N_nodes, endpoint=False)

        # --- 2. Wrap data to close the loop for plotting ---
        s_plot = np.append(s_grid, self.track.length)
        v_plot = np.append(v_num.flatten(), v_num[0])
        q2_plot = np.append(Q_num[:, 0], Q_num[0, 0])
        U_plot = np.vstack((U_num, U_num[0, :]))
        Z_plot = np.vstack((Z_num, Z_num[0, :]))

        # --- 3. Telemetry Plot ---
        fig_telemetry = make_subplots(
            rows=3, cols=1, shared_xaxes=True, 
            subplot_titles=("Velocity Profile", "Controls (Throttle, Brake, Steer)", "Vertical Tire Forces (Z)")
        )

        # Velocity
        fig_telemetry.add_trace(
            go.Scatter(x=s_plot, y=v_plot, name="Velocity", line=dict(color='blue', width=2)), 
            row=1, col=1
        )

        # Controls
        control_names = ["U0 (Throttle/Drag)", "U1 (Brake)", "U2 (Steer)"]
        for i, name in enumerate(control_names):
            fig_telemetry.add_trace(
                go.Scatter(x=s_plot, y=U_plot[:, i], name=name), 
                row=2, col=1
            )

        # Tire Forces
        for i in range(Z_plot.shape[1]):
            fig_telemetry.add_trace(
                go.Scatter(x=s_plot, y=Z_plot[:, i], name=f"Fz {i+1}"), 
                row=3, col=1
            )

        fig_telemetry.update_layout(height=800, title_text="Uniform Trajectory Telemetry")
        fig_telemetry.show()

        # --- 4. 3D Track Plot ---
        fine_plot, _ = self.track.plot_uniform(1)
        ribbon = self.track.plot_ribbon()
        r = self.track.raceline(s_plot, q2_plot)

        fig_track = go.Figure()
        fig_track.add_traces(fine_plot)
        fig_track.add_trace(ribbon)

        fig_track.add_trace(go.Scatter3d(
            x=r[:, 0], y=r[:, 1], z=r[:, 2],
            name="Uniform Raceline",
            mode="lines+markers",
            marker=dict(size=3, color=v_plot, colorscale="jet"),
            line=dict(
                color=v_plot,
                colorscale="jet",
                showscale=True,
                cmin=np.min(v_plot),
                cmax=np.max(v_plot),
                width=6,
            )
        ))

        fig_track.update_layout(
            scene=dict(
                aspectmode="data",
                xaxis=dict(showbackground=False),
                yaxis=dict(showbackground=False),
                zaxis=dict(showbackground=False),
            ),
            legend=dict(orientation="h"),
            title="3D Raceline (Uniform Grid)"
        )
        fig_track.show()

        # Collect solution
        # U_sol = [np.vstack([sol.value(seg), sol.value(U[(i + 1) % len(U)][0, :])]) for i, seg in enumerate(U)]
        # Q_sol = [sol.value(seg) for seg in Q]
        # Z_sol = [np.vstack([sol.value(seg), sol.value(Z[(i + 1) % len(Z)][0, :])]) for i, seg in enumerate(Z)]
        # v_sol = [sol.value(seg) for seg in Q_1_dot]

        # # print(U_sol)

        # # Create Trajectory and save it
        # return Trajectory(Q_sol, U_sol, Z_sol, v_sol, t, self.track.length)

    @staticmethod
    def cost(q_1_dot, k_f=1e-3, k_b=1e-3):

        vel_cost = 1 / ca.sqrt(q_1_dot**2 + 1e-8)
        # ab_cost = (u[0] * u[1]) ** 2
        # steer_bang_cost = ca.sumsqr(du[2])
        # ab_bang_cost = ca.sumsqr(du[0]) + ca.sumsqr(du[1])

        return vel_cost # + steer_bang_cost * k_b

    def sample_cost(self, traj: Trajectory, points: np.ndarray) -> tuple[np.ndarray, float]:
        """
        Samples costs at the given points and computes their trapezoidal quadrature

        Args:
            points (np.ndarray): Sample points
            target (object): Configuration object for this class/problem

        Returns:
            tuple[np.ndarray, float]: Individual errors and total quadrature
        """

        # Measures runge phenomena at a point
        state = traj(points * traj.length)
        linstate = traj.linstate(points * traj.length)

        v_poly = state[:, -1]
        v_lin = linstate[:, -1]

        fz_poly = state[:, -2]  # just measure one wheel
        fz_lin = linstate[:, -2]

        # fig = go.Figure()

        # fig.add_traces(
        #     [
        #        go.Scatter(x=points*traj.length, y=v_lin),
        #        go.Scatter(x=points*traj.length, y=v_poly),
        #        go.Scatter(x=points*traj.length, y=fz_lin),
        #        go.Scatter(x=points*traj.length, y=fz_poly),
        #     ]
        # )
        # fig.show()

        v_defect = ((v_poly - v_lin) / (np.abs(v_lin) + 1e-5)) ** 2
        fz_defect = ((fz_poly - fz_lin) / (np.abs(fz_lin) + 1e-5)) ** 2

        return v_defect + fz_defect + 1e-6, np.trapezoid((v_defect + fz_defect), x=points) + 1e-6


if __name__ == "__main__":

    config = {
        # "track": "track_import/generated/cota_test.json",
        "track": "foo.json",
        "vehicle_properties": "mlt/vehicle_properties/DallaraAV24.yaml",
    }
    r_config = {
        "initial_collocation": 3,  # Number of collocation points per segment initially
        "initial_mesh_points": 20,  # Number of mesh points initially
        "refinement_steps": 2,  # Number of refinement steps to perform
        # Lower level parameters relating to the mesh refinement process
        "config": {
            "sampling_resolution": 1e-3,  # Cost function sampling resolution
            "variation_threshold": 0.2,  # Threshold of variation to choose between h and p refinement
            "h_divisions": 2,  # Number of mesh points added when h-refining a segment
            "h_min_collocation": 3,  # Number of initial collocation points per new segment
            "p_degree_increase": 3,  # Degree added when p-refining a segment
        },
    }

    # traj = mr.run()
    # traj.save("mlt/generated/testing.json")
    track = None
    # zandvoort 90 4
    # 120 fails to solve but almost converges
    for n in [200]:
        print(f"{n} segments")
        mlt = MLTCollocation(config)
        mr = MeshRefinement(mlt, r_config)

        mlt.iteration(n, track)
        # track.save("mlt/generated/testing.json")

        # props = VehicleProperties.load_yaml("mlt/vehicle_properties/DallaraAV24.yaml")
        # traj = Trajectory.load("mlt/generated/testing.json")

        # Visualize
        # fine_plot, _ = mr.colloc.track.plot_uniform(1)

        # traj.plot_collocation()

        # fig = go.Figure()

        # fig.add_traces(
        #     [
        #         mr.colloc.track.plot_raceline_colloc(traj),
        #         *fine_plot,
        #         # foo.track.plot_raceline_uniform(traj),
        #         *mr.colloc.track.plot_car_bounds(traj, props.g_t),
        #     ]
        # )
        # fig.add_trace(mr.colloc.track.plot_ribbon())

        # fig.update_layout(
        #     scene=dict(
        #         # aspectmode="data",
        #         xaxis=dict(showbackground=False),
        #         yaxis=dict(showbackground=False),
        #         zaxis=dict(showbackground=False),
        #     ),
        #     legend=dict(
        #         orientation="h",
        #     ),
        # )
        # fig.show()

        # fig.update_layout(
        #     scene=dict(
        #         aspectmode="data",
        #         xaxis=dict(showbackground=False),
        #         yaxis=dict(showbackground=False),
        #         zaxis=dict(showbackground=False),
        #     ),
        #     legend=dict(
        #         orientation="h",
        #     ),
        # )
        # fig.show()
