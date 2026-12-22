"""
Modèle d'instrument de l'ajustement direct et de la diversité de phase :
PSF optique sur grille fine, flou hors optique, intégration sur le pixel et
décimation (``optics.detector_psf``, ``detector_oversample`` d'``OpticalConfig``
et de ``PhaseDiversityConfig``).
"""
from __future__ import annotations

import os

import numpy as np
import pytest
from eoqual.core.optics.pupil import pupil_mask

from eoqual.phaseretrieval.backends.optimization import OpticalConfig, fit_zernike_from_psf
from eoqual.phaseretrieval.backends.phase_diversity import PhaseDiversityConfig, fit_phase_diversity
from eoqual.phaseretrieval.optics import detector_psf, phase_from_coefficients, psf_from_phase
from eoqual.phaseretrieval.zernike_basis_orthogonal import resolve_zernike_basis

SEED = int(os.environ.get("EOQUAL_TEST_SEED", "0"))
WAVELENGTH = 1e-6                     # nm / 1000 = ondes
N_DET, OVERSAMPLE, D_PUPIL = 21, 3, 48   # Q = N / (D · oversample) = 1 au détecteur
N_FINE = D_PUPIL * OVERSAMPLE
ORDER = 11


def _setup():
    mask = pupil_mask((N_FINE, N_FINE), D_PUPIL / 2, center=(N_FINE // 2, N_FINE // 2), obscuration=0.3)
    basis = resolve_zernike_basis(npix=N_FINE, nterms=ORDER, mask=mask, aperture_px=D_PUPIL)
    return mask, basis


def _detector(coeffs_nm, mask, basis, **blur):
    phase = phase_from_coefficients(np.asarray(coeffs_nm) * 2 * np.pi / (WAVELENGTH * 1e9), basis, mask)
    return detector_psf(psf_from_phase(phase, mask), OVERSAMPLE, N_DET, **blur)


def test_detector_psf_identite_centre_et_somme():
    mask, basis = _setup()
    fine = psf_from_phase(np.zeros_like(mask), mask)
    assert detector_psf(fine) is fine                                  # oversample 1, sans flou : inchangée
    for n in (21, 20):                                                 # côté impair et pair
        det = detector_psf(fine, OVERSAMPLE, n, jitter=0.3)
        assert det.shape == (n, n) and det.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.unravel_index(det.argmax(), det.shape) == (n // 2, n // 2)
        c = n // 2
        k = min(c, n - 1 - c)
        core = det[c - k : c + k + 1, c - k : c + k + 1]
        np.testing.assert_allclose(core, core[::-1, ::-1], rtol=1e-10, atol=1e-15)   # centrosymétrique autour de n // 2
    # sans flou : somme des blocs du recadrage central, pixel central centré sur N // 2
    det = detector_psf(fine, OVERSAMPLE, N_DET)
    start = N_FINE // 2 - (N_DET // 2 * OVERSAMPLE + OVERSAMPLE // 2)
    crop = fine[start : start + N_DET * OVERSAMPLE, start : start + N_DET * OVERSAMPLE]
    ref = crop.reshape(N_DET, OVERSAMPLE, N_DET, OVERSAMPLE).sum(axis=(1, 3))
    np.testing.assert_allclose(det, ref / ref.sum(), rtol=1e-12)
    with pytest.raises(ValueError):
        detector_psf(fine, 2)
    with pytest.raises(ValueError):
        detector_psf(fine, OVERSAMPLE, N_FINE)


def test_detector_psf_gigue_large_egale_au_filtre_gaussien():
    """Gigue de σ ≫ pixel fin : la FTO gaussienne équivaut au filtre gaussien échantillonné."""
    from scipy.ndimage import gaussian_filter

    mask, _ = _setup()
    fine = psf_from_phase(np.zeros_like(mask), mask)
    sigma = 1.5                                                          # px du détecteur = 4,5 px fins
    det = detector_psf(fine, OVERSAMPLE, N_DET, jitter=sigma)
    ref_fine = gaussian_filter(fine, sigma * OVERSAMPLE, mode="wrap")
    ref = detector_psf(ref_fine, OVERSAMPLE, N_DET)
    # écart mesuré 9e-5 (noyau gaussien échantillonné contre FTO continue) ; cas déterministe
    assert np.linalg.norm(det - ref) / np.linalg.norm(ref) < 5e-4


def test_ajustement_d_une_psf_du_detecteur_a_q1_avec_gigue_libre():
    """
    PSF du détecteur à Q = 1 (repliée), gigue inconnue : le modèle
    d'instrument retrouve les coefficients et la gigue ; le modèle de
    diffraction seule, sur la même PSF, est biaisé.
    """
    rng = np.random.default_rng(SEED)
    mask, basis = _setup()
    truth = np.zeros(ORDER)
    truth[3] = rng.uniform(80.0, 150.0)
    truth[4:] = rng.uniform(-20.0, 20.0, ORDER - 4)
    jitter = rng.uniform(0.15, 0.6)
    psf = _detector(truth, mask, basis, jitter=jitter)
    best = None
    for a4 in (100.0, 50.0, 200.0):                       # départs sur Z4 (point-selle des modes pairs en 0)
        c, diag = fit_zernike_from_psf(psf, mask, OpticalConfig(
            wavelength=WAVELENGTH, zernike_order=ORDER, verbose=False, aperture_px=D_PUPIL,
            detector_oversample=OVERSAMPLE, fit_nonoptical=("jitter",), initial_nm={4: a4}))
        if best is None or diag["cost"] < best[1]["cost"]:
            best = (c, diag)
    coeffs, diag = best
    even = np.array([j in (4, 5, 6, 11) for j in range(1, ORDER + 1)])
    twin = np.where(even, -coeffs, coeffs)                # même PSF : signe des modes pairs indéterminé
    est = coeffs if np.abs(coeffs - truth).max() <= np.abs(twin - truth).max() else twin
    np.testing.assert_allclose(est[3:], truth[3:], atol=0.5)
    assert diag["nonoptical"]["jitter"] == pytest.approx(jitter, abs=1e-3)
    # diffraction seule sur la grille du détecteur (masque n × n, Q = 1) : biais
    mask1 = pupil_mask((N_DET, N_DET), N_DET / 2, center=(N_DET // 2, N_DET // 2), obscuration=0.3)
    c1, _ = fit_zernike_from_psf(psf, mask1, OpticalConfig(
        wavelength=WAVELENGTH, zernike_order=ORDER, verbose=False, initial_nm={4: 100.0}))
    assert np.abs(c1[3] - truth[3]) > 5.0 and np.abs(-c1[3] - truth[3]) > 5.0


def test_gigue_fixee_et_validation():
    mask, basis = _setup()
    truth = np.zeros(ORDER)
    truth[3], truth[6] = 120.0, 15.0
    psf = _detector(truth, mask, basis, jitter=0.4, smear=0.6, smear_angle=0.3)
    cfg = dict(wavelength=WAVELENGTH, zernike_order=ORDER, verbose=False, aperture_px=D_PUPIL,
               detector_oversample=OVERSAMPLE, jitter_px=0.4, smear_px=0.6, smear_angle=0.3, initial_nm={4: 100.0})
    coeffs, diag = fit_zernike_from_psf(psf, mask, OpticalConfig(**cfg))
    np.testing.assert_allclose(coeffs[3:], truth[3:], atol=0.5)
    assert diag["nonoptical"] == {"jitter": 0.4, "smear": 0.6, "diffusion": 0.0, "smear_angle": 0.3}
    for bad in (dict(detector_oversample=2), dict(fit_nonoptical=("tremblement",)),
                dict(fit_nonoptical=("jitter",), nonoptical_bounds={"jitter": (0.5, 0.2)}),
                dict(nonoptical_bounds={"smear": (0.0, 1.0)}), dict(jitter_px=-0.1)):
        with pytest.raises(ValueError):
            fit_zernike_from_psf(psf, mask, OpticalConfig(**{**cfg, **bad}))
    with pytest.raises(ValueError):                       # masque trop petit pour le champ du détecteur
        fit_zernike_from_psf(psf, mask[:60, :60], OpticalConfig(**cfg))


def test_diversite_de_phase_a_q1_leve_le_signe():
    """
    Deux PSF du détecteur à Q = 1, la seconde défocalisée d'une quantité
    connue, gigue inconnue : la diversité de phase avec modèle d'instrument
    retrouve les coefficients **avec leur signe** (défocalisation tirée des
    deux signes), en un seul départ.
    """
    rng = np.random.default_rng(SEED)
    mask, basis = _setup()
    truth = np.zeros(ORDER)
    truth[3] = rng.choice([-1.0, 1.0]) * rng.uniform(30.0, 150.0)
    truth[4:] = rng.uniform(-20.0, 20.0, ORDER - 4)
    jitter = rng.uniform(0.15, 0.6)
    div = 250.0                                           # nm RMS de Z4, soit 0,25 onde
    focus = _detector(truth, mask, basis, jitter=jitter)
    shifted = truth.copy()
    shifted[3] += div
    defocus = _detector(shifted, mask, basis, jitter=jitter)
    coeffs, diag = fit_phase_diversity(focus, defocus, mask, PhaseDiversityConfig(
        wavelength=WAVELENGTH, zernike_order=ORDER, defocus=div * 1e-9, loss="linear", poisson_weighting=False,
        verbose=False, aperture_px=D_PUPIL, detector_oversample=OVERSAMPLE, fit_nonoptical=("jitter",)))
    # sans bruit et modèle exact : écart mesuré < 0,01 nm sur 30 graines ; tolérance des autres tests
    np.testing.assert_allclose(coeffs[3:], truth[3:], atol=0.5)
    assert diag["nonoptical"]["jitter"] == pytest.approx(jitter, abs=1e-3)
    assert diag["psf_focus_rmse"] < 1e-6 and diag["psf_defocus_rmse"] < 1e-6


def test_diversite_de_phase_sans_modele_d_instrument_inchangee_et_validation():
    """``detector_oversample = 1`` sans flou : modèle de diffraction seule sur la grille de la PSF."""
    mask1 = pupil_mask((64, 64), 16, center=(32, 32), obscuration=0.3)
    basis1 = resolve_zernike_basis(npix=64, nterms=ORDER, mask=mask1, aperture_px=32)
    truth = np.zeros(ORDER)
    truth[3], truth[6] = 60.0, 25.0
    div = 250.0
    make = lambda c: psf_from_phase(phase_from_coefficients(c * 2 * np.pi / (WAVELENGTH * 1e9), basis1, mask1), mask1)
    shifted = truth.copy()
    shifted[3] += div
    cfg = dict(wavelength=WAVELENGTH, zernike_order=ORDER, defocus=div * 1e-9, loss="linear", poisson_weighting=False,
               verbose=False, aperture_px=32, roi_radius=16)
    coeffs, diag = fit_phase_diversity(make(truth), make(shifted), mask1, PhaseDiversityConfig(**cfg))
    np.testing.assert_allclose(coeffs[3:], truth[3:], atol=0.5)
    assert diag["nonoptical"] == {"jitter": 0.0, "smear": 0.0, "diffusion": 0.0, "smear_angle": 0.0}
    with pytest.raises(ValueError):                       # PSF de tailles différentes
        fit_phase_diversity(make(truth), make(shifted)[:63, :63], mask1, PhaseDiversityConfig(**cfg))
    with pytest.raises(ValueError):                       # masque de la grille fine absent
        fit_phase_diversity(make(truth), make(shifted), mask1, PhaseDiversityConfig(**cfg, detector_oversample=3))
