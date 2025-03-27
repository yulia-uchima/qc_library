import numpy as np
import plotly.graph_objects as go
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from plotly.subplots import make_subplots
from quantum_wavefunction2d import QuantumWavefunction2D


class TDSchrodinger2D:
    def __init__(
        self,
        x_grid,
        y_grid,
        time_grid,
        psi_0,
        V_func,
        dtype=np.complex128,
        time_independent=False,
    ):
        self.x_grid = np.array(x_grid)
        self.y_grid = np.array(y_grid)
        self.time_grid = np.array(time_grid)
        self.psi_0 = psi_0
        self.V_func = V_func
        self.time_independent = time_independent

        self.Nx = len(x_grid)
        self.Ny = len(y_grid)
        self.Nt = len(time_grid)
        self.dx = x_grid[1] - x_grid[0]
        self.dy = y_grid[1] - y_grid[0]
        self.dt = time_grid[1] - time_grid[0]

        self.N = self.Nx * self.Ny
        self.dtype = dtype

        self.X, self.Y = np.meshgrid(self.x_grid, self.y_grid, indexing="ij")
        self.L = self._construct_laplacian()
        self.lu_solver = None  # Will be set if time_independent

    def _flatten(self, psi):
        return psi.ravel()

    def _unflatten(self, psi_flat):
        return psi_flat.reshape((self.Nx, self.Ny))

    def _construct_laplacian(self):
        Ix = sp.eye(self.Nx, format="csr", dtype=self.dtype)
        Iy = sp.eye(self.Ny, format="csr", dtype=self.dtype)

        Dx = (
            sp.diags(
                [1, -2, 1],
                [-1, 0, 1],
                shape=(self.Nx, self.Nx),
                format="csr",
                dtype=self.dtype,
            )
            / self.dx**2
        )
        Dy = (
            sp.diags(
                [1, -2, 1],
                [-1, 0, 1],
                shape=(self.Ny, self.Ny),
                format="csr",
                dtype=self.dtype,
            )
            / self.dy**2
        )

        Lx = sp.kron(Iy, Dx, format="csr")
        Ly = sp.kron(Dy, Ix, format="csr")

        return Lx + Ly

    def _construct_cn_matrices(self, V_t):
        V_diag = sp.diags(V_t.ravel(), 0, format="csr")
        H = -0.5 * self.L + V_diag
        I = sp.eye(self.N, format="csr", dtype=self.dtype)

        A = I + 1j * self.dt / 2 * H
        B = I - 1j * self.dt / 2 * H
        return A.tocsc(), B.tocsc()

    def evolve(self):
        psi_n = self._flatten(self.psi_0.psi.copy().astype(self.dtype))
        wavefunctions = [self.psi_0]

        A, B = None, None
        if self.time_independent:
            V0 = self.V_func(self.X, self.Y, self.time_grid[0])
            A, B = self._construct_cn_matrices(V0)
            self.lu_solver = spla.splu(A)

        for n in range(1, self.Nt):
            t_n = self.time_grid[n - 1]
            V_t = self.V_func(self.X, self.Y, t_n).astype(self.dtype)

            if not self.time_independent:
                A, B = self._construct_cn_matrices(V_t)
                lu_solver = spla.splu(A)
            else:
                lu_solver = self.lu_solver

            rhs = B @ psi_n
            psi_np1 = lu_solver.solve(rhs)

            psi_n = psi_np1
            wf = QuantumWavefunction2D(
                self.x_grid, self.y_grid, self._unflatten(psi_np1)
            )
            wavefunctions.append(wf)

        return wavefunctions

    def plot_components_over_time(self, wavefunctions):
        x, y = self.x_grid, self.y_grid
        total_time = self.time_grid[-1] - self.time_grid[0]
        frame_duration = int((total_time / len(wavefunctions)) * 1000)

        zmin = min(np.min(np.real(w.psi)) for w in wavefunctions)
        zmax = max(np.max(np.real(w.psi)) for w in wavefunctions)
        izmin = min(np.min(np.imag(w.psi)) for w in wavefunctions)
        izmax = max(np.max(np.imag(w.psi)) for w in wavefunctions)

        fig = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=["Re(ψ)", "Im(ψ)"],
            specs=[[{"type": "surface"}, {"type": "surface"}]],
        )

        initial_re = np.real(wavefunctions[0].psi).T
        initial_im = np.imag(wavefunctions[0].psi).T

        fig.add_trace(
            go.Surface(
                z=initial_re,
                x=x,
                y=y,
                colorscale="Viridis",
                showscale=False,
                cmin=zmin,
                cmax=zmax,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Surface(
                z=initial_im,
                x=x,
                y=y,
                colorscale="Viridis",
                showscale=False,
                cmin=izmin,
                cmax=izmax,
            ),
            row=1,
            col=2,
        )

        frames = [
            go.Frame(
                data=[
                    go.Surface(
                        z=np.real(w.psi).T,
                        x=x,
                        y=y,
                        cmin=zmin,
                        cmax=zmax,
                        colorscale="Viridis",
                        showscale=False,
                    ),
                    go.Surface(
                        z=np.imag(w.psi).T,
                        x=x,
                        y=y,
                        cmin=izmin,
                        cmax=izmax,
                        colorscale="Viridis",
                        showscale=False,
                    ),
                ],
                name=f"t={self.time_grid[i]:.2f}",
            )
            for i, w in enumerate(wavefunctions)
        ]

        fig.frames = frames

        fig.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {
                                        "duration": frame_duration,
                                        "redraw": True,
                                    },
                                    "fromcurrent": True,
                                    "transition": {"duration": frame_duration // 2},
                                },
                            ],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [
                                [None],
                                {
                                    "mode": "immediate",
                                    "frame": {"duration": 0},
                                    "transition": {"duration": 0},
                                },
                            ],
                        },
                    ],
                }
            ],
            title="Wavefunction Components Over Time",
            height=600,
            scene=dict(
                zaxis=dict(range=[zmin, zmax]),
                xaxis=dict(range=[x.min(), x.max()]),
                yaxis=dict(range=[y.min(), y.max()]),
            ),
            scene2=dict(
                zaxis=dict(range=[izmin, izmax]),
                xaxis=dict(range=[x.min(), x.max()]),
                yaxis=dict(range=[y.min(), y.max()]),
            ),
        )

        fig.show()

    def plot_probability_density_over_time(self, wavefunctions):
        x, y = self.x_grid, self.y_grid
        total_time = self.time_grid[-1] - self.time_grid[0]
        frame_duration = int((total_time / len(wavefunctions)) * 1000)

        zmin = min(np.min(np.abs(w.psi) ** 2) for w in wavefunctions)
        zmax = max(np.max(np.abs(w.psi) ** 2) for w in wavefunctions)

        initial_prob = np.abs(wavefunctions[0].psi) ** 2

        fig = go.Figure(
            data=[
                go.Surface(
                    z=initial_prob.T,
                    x=x,
                    y=y,
                    cmin=zmin,
                    cmax=zmax,
                    colorscale="Viridis",
                    showscale=False,
                )
            ]
        )

        frames = [
            go.Frame(
                data=[
                    go.Surface(
                        z=(np.abs(w.psi) ** 2).T,
                        x=x,
                        y=y,
                        cmin=zmin,
                        cmax=zmax,
                        colorscale="Viridis",
                        showscale=False,
                    )
                ],
                name=f"t={self.time_grid[i]:.2f}",
            )
            for i, w in enumerate(wavefunctions)
        ]

        fig.frames = frames

        fig.update_layout(
            updatemenus=[
                {
                    "type": "buttons",
                    "buttons": [
                        {
                            "label": "Play",
                            "method": "animate",
                            "args": [
                                None,
                                {
                                    "frame": {
                                        "duration": frame_duration,
                                        "redraw": True,
                                    },
                                    "fromcurrent": True,
                                    "transition": {"duration": frame_duration // 2},
                                },
                            ],
                        },
                        {
                            "label": "Pause",
                            "method": "animate",
                            "args": [
                                [None],
                                {
                                    "mode": "immediate",
                                    "frame": {"duration": 0},
                                    "transition": {"duration": 0},
                                },
                            ],
                        },
                    ],
                }
            ],
            title="Probability Density Over Time",
            height=600,
            scene=dict(
                zaxis=dict(range=[zmin, zmax]),
                xaxis=dict(range=[x.min(), x.max()]),
                yaxis=dict(range=[y.min(), y.max()]),
            ),
        )

        fig.show()
