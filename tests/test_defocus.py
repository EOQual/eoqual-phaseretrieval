"""Diversité de défocalisation : conversions et résolution des trois formes (§6.3.1)."""
import math

import numpy as np
import pytest

from eoqual.core.optics.pupil import annular_pupil, polar_grid, zernike_basis
from eoqual.phaseretrieval.backends.phase_diversity import PhaseDiversityConfig, diversity_phase
from eoqual.phaseretrieval.defocus import (
    DEFAULT_DEFOCUS,
    defocus_to_focal_shift,
    defocus_to_pv_waves,
    focal_shift_to_defocus,
    pv_waves_to_defocus,
    resolve_defocus,
)
from eoqual.phaseretrieval.simulation import PhaseDiversitySimulationConfig

WAVELENGTH = 550e-9


def test_pv_conversion_values_and_inverse():
    # 1 onde crête à creux : a4 = λ / (2√3)
    assert pv_waves_to_defocus(1.0, WAVELENGTH) == pytest.approx(WAVELENGTH / (2 * math.sqrt(3)))
    # valeur par défaut historique : λ/2 RMS ≈ 1,732 onde PV
    assert defocus_to_pv_waves(DEFAULT_DEFOCUS, WAVELENGTH) == pytest.approx(math.sqrt(3), rel=1e-12)
    for pv in (-2.0, 0.5, 1.0, 8.0):
        assert defocus_to_pv_waves(pv_waves_to_defocus(pv, WAVELENGTH), WAVELENGTH) == pytest.approx(pv)


def test_focal_shift_conversion_values_and_inverse():
    # W020 = Δz / (8 N²) ; 1 onde PV à 550 nm et F/10 ↔ Δz = 0,44 mm
    dz = 8 * 10.0**2 * WAVELENGTH
    assert dz == pytest.approx(0.44e-3)
    assert focal_shift_to_defocus(dz, 10.0) == pytest.approx(pv_waves_to_defocus(1.0, WAVELENGTH))
    assert defocus_to_focal_shift(focal_shift_to_defocus(-3e-4, 7.5), 7.5) == pytest.approx(-3e-4)


def test_diversity_phase_has_the_requested_peak_to_valley():
    """La phase de diversité construite depuis une valeur PV a bien cette amplitude crête à creux."""
    npix = 512
    rho, theta = polar_grid(npix)
    mask = annular_pupil(rho)
    basis = zernike_basis(4, rho=rho, theta=theta)
    pv = 1.25
    phase = diversity_phase(basis, pv_waves_to_defocus(pv, WAVELENGTH), WAVELENGTH)
    inside = mask > 0
    pv_measured = (phase[inside].max() - phase[inside].min()) / (2 * np.pi)
    assert pv_measured == pytest.approx(pv, rel=0.01)  # bord du disque discrétisé
    # signe : a4 > 0 → phase plus élevée au bord qu'au centre
    c = npix // 2
    assert phase[c, c] < phase[inside].max()


def test_resolve_rules():
    assert resolve_defocus(1e-7) == 1e-7
    assert resolve_defocus(default=DEFAULT_DEFOCUS) == DEFAULT_DEFOCUS
    a4 = resolve_defocus(defocus_pv_waves=1.0, wavelength=WAVELENGTH)
    assert resolve_defocus(focal_shift=defocus_to_focal_shift(a4, 12.0), f_number=12.0) == pytest.approx(a4)
    # plusieurs valeurs cohérentes : acceptées
    assert resolve_defocus(a4, defocus_pv_waves=1.0, wavelength=WAVELENGTH) == pytest.approx(a4)
    with pytest.raises(ValueError, match="Inconsistent"):
        resolve_defocus(a4, defocus_pv_waves=2.0, wavelength=WAVELENGTH)
    with pytest.raises(ValueError, match="needs"):
        resolve_defocus()
    with pytest.raises(ValueError, match="f_number"):
        resolve_defocus(focal_shift=1e-4)
    with pytest.raises(ValueError, match="wavelength"):
        resolve_defocus(defocus_pv_waves=1.0)


@pytest.mark.parametrize("cls", [PhaseDiversityConfig, PhaseDiversitySimulationConfig])
def test_configs_resolve_to_a4(cls):
    assert cls().defocus == DEFAULT_DEFOCUS                       # défaut inchangé
    assert cls(defocus=3e-7).defocus == 3e-7                      # comportement historique
    assert cls(defocus_pv_waves=1.0).defocus == pytest.approx(pv_waves_to_defocus(1.0, WAVELENGTH))
    assert cls(focal_shift=0.44e-3, f_number=10.0).defocus == pytest.approx(pv_waves_to_defocus(1.0, WAVELENGTH))
    with pytest.raises(ValueError):
        cls(defocus=3e-7, defocus_pv_waves=1.0)


def test_simulated_pair_identical_whatever_the_form():
    """Une paire simulée en PV ou en Δz est identique à la même paire donnée en a4."""
    from eoqual.phaseretrieval.simulation import simulate_phase_diversity_pair

    a4 = pv_waves_to_defocus(1.5, WAVELENGTH)
    coeffs = {4: 30.0, 6: -20.0, 8: 15.0}
    ref = simulate_phase_diversity_pair(coeffs, PhaseDiversitySimulationConfig(npix=128, defocus=a4))
    for kw in ({"defocus_pv_waves": 1.5}, {"focal_shift": defocus_to_focal_shift(a4, 8.0), "f_number": 8.0}):
        pair = simulate_phase_diversity_pair(coeffs, PhaseDiversitySimulationConfig(npix=128, **kw))
        assert pair["defocus"] == pytest.approx(a4)
        np.testing.assert_allclose(pair["psf_defocus"], ref["psf_defocus"], rtol=1e-9, atol=1e-15)
