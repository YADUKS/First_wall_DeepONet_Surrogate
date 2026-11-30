"""Steady Eurofer conduction, top heat flux and per-hole helium convection."""
import json
import numpy as np
from .geometry import case_boundaries, case_sdf, area_perimeter, build_mesh
from .convection import convection


def solve_case(cfg, case):
    from ngsolve import H1, BilinearForm, LinearForm, GridFunction, grad, dx, ds, TaskManager, SetNumThreads, Integrate
    SetNumThreads(cfg.cpu_threads)
    boundaries = case_boundaries(cfg, case)
    cooling = [convection(cfg, case['mass_flow_rate'], *area_perimeter(p)) for p in boundaries]
    mesh = build_mesh(cfg, boundaries)
    fes = H1(mesh, order=cfg.order)
    u, v = fes.TnT()
    a, b = BilinearForm(fes, symmetric=True), LinearForm(fes)
    a += cfg.kappa*grad(u)*grad(v)*dx
    b += case['heat_flux']*v*ds('top')
    for index, flow in enumerate(cooling):
        a += flow['h_W_m2K']*u*v*ds(f'hole_{index}')
        b += flow['h_W_m2K']*cfg.T_inf*v*ds(f'hole_{index}')
    temperature = GridFunction(fes)
    with TaskManager():
        a.Assemble()
        b.Assemble()
        temperature.vec.data = a.mat.Inverse(freedofs=fes.FreeDofs())*b.vec
    x, y = np.meshgrid(np.linspace(0, cfg.Lx, cfg.Nx), np.linspace(0, cfg.Ly, cfg.Ny))
    sdf = case_sdf(x, y, boundaries)
    # A few grid points can fall exactly on a polygon edge; FE accepts them.
    mask = sdf >= 0
    grid_temperature = np.zeros_like(sdf)
    for row, col in zip(*np.where(mask)):
        grid_temperature[row, col] = float(temperature(mesh(x[row, col], y[row, col])))
    if not np.isfinite(grid_temperature).all() or not mask.any() or mask.all():
        raise ValueError('Invalid FE grid samples or unresolved holes.')
    incoming = case['heat_flux']*cfg.Lx  # W per metre of axial depth
    outgoing = sum(Integrate(flow['h_W_m2K']*(temperature-cfg.T_inf), mesh,
                            definedon=mesh.Boundaries(f'hole_{i}')) for i, flow in enumerate(cooling))
    balance = abs(incoming-outgoing)/incoming
    if balance > 1e-7:
        raise ValueError(f'FE heat balance failed: relative residual {balance:g}.')
    points = np.array([[vtx.point[0], vtx.point[1]] for vtx in mesh.vertices])
    triangles = np.array([[vtx.nr for vtx in element.vertices] for element in mesh.Elements()])
    vertex_temperature = np.array([float(temperature(mesh(*p))) for p in points])
    return {'sdf': (sdf/max(cfg.Lx, cfg.Ly)).ravel().astype(np.float32),
            'mask': mask.ravel().astype(np.float32), 'temp_physical': grid_temperature.ravel().astype(np.float32),
            'points': points, 'triangles': triangles, 'temperature': vertex_temperature,
            'cooling_json': np.array([json.dumps(cooling)]),
            'heat_balance_relative': np.array([float(balance)]),
            'incoming_W_per_m': np.array([float(incoming)]), 'outgoing_W_per_m': np.array([float(outgoing)])}
