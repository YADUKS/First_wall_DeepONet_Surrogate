"""Smooth-channel Darcy Colebrook + Gnielinski, for Re > 3000 only.

Mass flow is PER HOLE. Helium properties are the prescribed constants,
not temperature-dependent properties. No fluid energy equation is solved.
"""
import math


def convection(cfg, mass_flow, area, perimeter):
    if any(not math.isfinite(v) or v <= 0 for v in (mass_flow, area, perimeter)):
        raise ValueError('Mass flow, flow area and wetted perimeter must be positive.')
    Dh = 4*area/perimeter
    velocity = mass_flow/(cfg.helium_rho*area)
    Re = cfg.helium_rho*velocity*Dh/cfg.helium_mu
    Pr = cfg.helium_cp*cfg.helium_mu/cfg.helium_k
    if not 3000 < Re <= 5e6 or not 0.5 < Pr <= 2000:
        raise ValueError(f'Outside the study turbulent correlation range: Re={Re:g}, Pr={Pr:g}.')
    # Solve for g=1/sqrt(f), which is positive and avoids invalid f iterates.
    # Smooth Colebrook: g + 2*log10(2.51*g/Re) = 0.
    lo, hi = 0.01, 50.0
    for _ in range(70):
        g = (lo+hi)/2
        if g + 2*math.log10(2.51*g/Re) > 0:
            hi = g
        else:
            lo = g
    f = 1/((lo+hi)/2)**2
    Nu = (f/8)*(Re-1000)*Pr/(1+12.7*math.sqrt(f/8)*(Pr**(2/3)-1))
    return {'mass_flow_kg_s': mass_flow, 'area_m2': area, 'perimeter_m': perimeter,
            'Dh_m': Dh, 'velocity_m_s': velocity, 'Re': Re, 'Pr': Pr,
            'friction_factor_Darcy': f, 'Nu': Nu, 'h_W_m2K': Nu*cfg.helium_k/Dh}
