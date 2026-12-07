"""Exact surface-flux scaling for steady conduction with fixed properties."""

REFERENCE_HEAT_FLUX_W_M2 = 350_000.0


def normalized_reference_rise(temperature, heat_flux, normalization):
    """Convert normalized absolute temperatures to reference rises divided by the same range."""
    return (temperature - normalization['ambient_scaled']) * (
        normalization['reference_heat_flux_W_m2'] / heat_flux)


def normalized_case_temperature(output, operating, normalization):
    """Return normalized absolute temperature using each case's applied flux."""
    reference_flux = normalization.get('reference_heat_flux_W_m2')
    if reference_flux is None:
        return output
    flux_ratio = operating[:, 1:2].to(output) / reference_flux
    return normalization['ambient_scaled'] + flux_ratio * output
