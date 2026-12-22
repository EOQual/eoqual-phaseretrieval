#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Récupération de phase par optimisation directe (moindres carrés non-linéaires).

Contrairement à Gerchberg-Saxton, les coefficients de Zernike sont ajustés
*directement* de façon à ce que la PSF simulée reproduise la PSF mesurée,
sans étape intermédiaire de récupération de phase pixel-à-pixel. Une seule PSF
en entrée.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from eoqual.core.optics.wavefront import phase_to_wavefront, wavefront_to_phase
from numpy.typing import NDArray
from scipy.optimize import least_squares

from ..optics import NONOPTICAL_PARAMS, detector_psf, phase_from_coefficients, psf_from_phase, wfe_map_to_phase
from ..zernike_basis_orthogonal import resolve_zernike_basis
from ..zernike_priors import build_prior_bounds, build_prior_penalty, feasible_start


@dataclass(slots=True)
class OpticalConfig:
    """
    Optical / optimisation configuration.

    Parameters
    ----------
    wavelength : float
        Wavelength [m].
    zernike_order : int
        Number of Zernike modes.
    fit_piston_tilt : bool
        If False, Z1-Z3 (piston, tip, tilt) are held at zero during the fit.
    max_nfev : int, optional
        Maximum number of residual-function evaluations passed to
        ``scipy.optimize.least_squares``. ``None`` uses scipy's default.
    verbose : bool
        Print the solver's convergence trace.
    core_weight_radius : float, optional
        If set, down-weight residual pixels away from the PSF centre with a
        Gaussian taper of this radius [px] (``weight = exp(-(r/radius)^2)``)
        — prioritises the (high-SNR) core over noisy wings. ``None``
        (default) weights every pixel equally, as before.
    l2_reg : float, default 0.0
        Tikhonov (L2) regularisation strength on the fitted coefficients
        (in radians); penalises large excursions and improves robustness
        when the fit is under-constrained (e.g. high ``zernike_order`` with
        a noisy or low-flux PSF). ``0.0`` (default) disables it, reproducing
        the original unregularised fit. Equivalent to a *zero-mean, equal-weight*
        Gaussian prior on every mode — see ``zernike_priors`` below for the
        general (per-mode, informative) case, of which this is a special
        case.
    zernike_priors : dict, optional
        Per-mode informative prior, as ``{noll_index: (mean_nm, sigma_nm)}``
        — e.g. ``{11: (0.0, 5.0)}`` for a known-small spherical aberration.
        Added to the residual vector as a per-mode L2 penalty
        (:func:`eoqual.phaseretrieval.zernike_priors.build_prior_penalty`):
        mathematically a Bayesian MAP estimate with a Gaussian prior
        ``c_k ~ N(mean_nm, sigma_nm**2)`` on each listed mode — a strict
        generalisation of ``l2_reg`` (arbitrary mean and per-mode weight,
        instead of zero and a single shared weight). Typical source: an
        as-built optical model, a prior calibration, or an error budget —
        **not** a generic assumption that high-order modes are small (see
        ``docs/technique/implementation.md`` §6.5bis for why a Kolmogorov-turbulence-style
        decreasing-with-radial-order prior is *not*, in general, justified
        for a satellite instrument's own (non-atmospheric) WFE). ``None``
        (default) disables it. Raises ``ValueError`` if a key is not among
        the modes actually being fitted (``zernike_order``/``fit_piston_tilt``).
    zernike_bounds : dict, optional
        Per-mode hard box constraint, as
        ``{noll_index: (low_nm, high_nm)}`` — the same idea as
        ``zernike_priors`` but with a *uniform* prior (zero outside the
        interval) instead of a Gaussian one, passed directly to
        ``scipy.optimize.least_squares(bounds=...)``
        (:func:`eoqual.phaseretrieval.zernike_priors.build_prior_bounds`).
        Can be combined with ``zernike_priors`` (e.g. a Gaussian prior
        truncated to a physically plausible range). ``None`` (default)
        leaves every mode unbounded.
    orthogonal_basis : bool, default False
        Fit on a Gram-Schmidt basis orthogonalised on the actual mask
        (see :class:`zernike_fit.ZernikeConfig` and §10 of
        ``docs/technique/pupilles.md``) instead of the standard Noll basis —
        recommended for an obstructed pupil (central obstruction,
        spiders). ``False`` (default) keeps the historical behaviour.
    aperture_px : int, optional
        Diameter [px] of the aperture within ``mask``, when it does not
        fill the whole ``psf``/``mask`` array — e.g. the ``N_pup_target``
        returned by ``io_utils.load_and_prepare_mask`` whenever it differs
        from ``psf.shape[0]`` (multi-resolution / oversampling, §12 of
        ``docs/technique/resolutions.md``), or a ``PupilGenerator(npix,
        aperture_px=...)`` mask built directly in memory. ``None``
        (default): **auto-detected** from ``mask`` itself (the bounding
        box of its non-zero pixels, see ``pupil.detect_aperture_px``) —
        without this, a custom ``mask`` whose aperture does not fill the
        array would silently be treated as if it did, with a bias that
        depends on ``npix`` (see §12.5 and ``optics.build_zernike_basis``).
        Give ``aperture_px`` explicitly to bypass that detection, or if it
        must match a *different* convention than ``mask``'s own content
        (e.g. ``N_pup_target`` from ``io_utils.load_and_prepare_mask``).
    known_ho_wfe_nm : NDArray, optional
        Known, **fixed** wavefront-error map [nm] — typically a high-order
        (HO) contribution beyond ``zernike_order``, measured independently
        (interferogram, as-built optical model, ground calibration) —
        added to the fitted low-order phase before computing the model PSF
        (see §11.3 of ``docs/technique/modele-systeme.md``). Same shape as the PSF/
        mask. Never optimised: only the Zernike coefficients up to
        ``zernike_order`` remain free parameters, exactly as if this
        contribution were absent from the pupil altogether — the point is
        to stop it from silently biasing those low-order coefficients.
        ``None`` (default) disables it, reproducing the original model.
    initial_nm : dict, optional
        Starting point of the fit, as ``{noll_index: wfe_nm}`` — modes not
        listed start at zero; values outside ``zernike_bounds`` are moved
        just inside. Starting every mode at zero is a **saddle point** for
        the even-azimuthal modes (defocus, astigmatism, spherical…) on a
        centrosymmetric pupil: the PSF depends on them only to second
        order around ``φ = 0``, so the solver can stall there when the
        aberration is dominated by those modes. A non-zero start on one
        even mode (e.g. ``{4: 50.0}``, the expected sign of the defocus)
        breaks the symmetry and also selects the ``sign_prior`` branch
        (§3.7 of ``docs/technique/principes.md``). ``None`` (default): all
        zero, as before. Raises ``ValueError`` if a key is not among the
        fitted modes.
    detector_oversample : int, default 1
        **Modèle d'instrument** (§11.4 de ``docs/technique/modele-systeme.md``) :
        la PSF mesurée est sur la grille du détecteur et ``mask`` sur une
        grille ``detector_oversample`` fois plus fine, d'au moins
        ``psf.shape[0] * detector_oversample`` pixels de côté (plus grande,
        elle évite que les ailes de la PSF se replient sur le champ et
        échantillonne mieux la pupille). La PSF modèle est calculée
        sur la grille fine, filtrée par le flou hors optique, intégrée sur
        le pixel et décimée (:func:`eoqual.phaseretrieval.optics.detector_psf`) :
        une PSF du détecteur peut être ajustée directement, repliement
        compris, y compris à Q ≈ 1. Impair. ``1`` (défaut) avec un flou
        nul : modèle de diffraction seul, comme avant.
    jitter_px, smear_px, smear_angle, diffusion_px : float, default 0
        Flou hors optique du modèle d'instrument [pixels du détecteur ;
        ``smear_angle`` en radians, depuis l'axe des colonnes] : valeurs
        fixées, ou points de départ des paramètres de ``fit_nonoptical``.
    fit_nonoptical : tuple of str, default ()
        Parties du flou hors optique ajustées avec les coefficients, parmi
        ``"jitter"``, ``"smear"`` et ``"diffusion"`` (longueur du filé ;
        sa direction reste fixée). Gigue et diffusion ont la même FTO
        gaussienne : les ajuster ensemble n'a pas de sens (§11.2).
    nonoptical_bounds : dict, optional
        Bornes ``{nom: (bas, haut)}`` [px] des parties ajustées ; défaut
        ``(0, 2)``. Un départ nul est remplacé par le milieu de
        l'intervalle (la FTO gaussienne dépend de ``σ²`` : dérivée nulle en
        0).
    """
    wavelength: float = 550e-9
    zernike_order: int = 36
    fit_piston_tilt: bool = False
    max_nfev: Optional[int] = None
    verbose: bool = True
    core_weight_radius: Optional[float] = None
    l2_reg: float = 0.0
    zernike_priors: Optional[Dict[int, Tuple[float, float]]] = None
    zernike_bounds: Optional[Dict[int, Tuple[float, float]]] = None
    orthogonal_basis: bool = False
    aperture_px: Optional[int] = None
    known_ho_wfe_nm: Optional[NDArray[np.float64]] = None
    initial_nm: Optional[Dict[int, float]] = None
    detector_oversample: int = 1
    jitter_px: float = 0.0
    smear_px: float = 0.0
    smear_angle: float = 0.0
    diffusion_px: float = 0.0
    fit_nonoptical: Tuple[str, ...] = ()
    nonoptical_bounds: Optional[Dict[str, Tuple[float, float]]] = None


def _core_weight(shape: Tuple[int, int], radius: float) -> NDArray[np.float64]:
    """
    Gaussian taper centred on the array, for :func:`residuals`'
    ``core_weight_radius`` option.

    Parameters
    ----------
    shape : tuple of int
        Array shape.
    radius : float
        Taper radius [px].

    Returns
    -------
    NDArray
        Weight map, shape ``shape``, values in ``(0, 1]`` (``1`` at centre).
    """
    y, x = np.indices(shape)
    cy, cx = (np.array(shape) - 1) / 2.0
    r2 = (x - cx) ** 2 + (y - cy) ** 2
    return np.exp(-r2 / radius ** 2)


def residuals(
    coeffs_rad: NDArray[np.float64],
    measured_psf: NDArray[np.float64],
    basis: NDArray[np.float64],
    mask: NDArray[np.float64],
    *,
    weight: Optional[NDArray[np.float64]] = None,
    known_phase_rad: Optional[NDArray[np.float64]] = None,
    oversample: int = 1,
    nonoptical: Optional[Dict[str, float]] = None,
) -> NDArray[np.float64]:
    """
    Least-squares residuals between a simulated and a measured PSF.

    Parameters
    ----------
    coeffs_rad : NDArray
        Zernike coefficients [rad].
    measured_psf : NDArray
        Experimental PSF.
    basis : NDArray
        Zernike basis.
    mask : NDArray
        Pupil mask.
    weight : NDArray, optional
        Optional per-pixel weight map (e.g. from ``OpticalConfig.core_weight_radius``
        via :func:`_core_weight`), same shape as ``measured_psf``. Applied as
        ``sqrt(weight)`` to keep the weighted sum of squares equal to
        ``sum(weight * (model - measured) ** 2)``. ``None`` weights every
        pixel equally (original behaviour).
    known_phase_rad : NDArray, optional
        Known, fixed phase contribution [rad] added to the modelled phase
        before computing the PSF (see ``OpticalConfig.known_ho_wfe_nm``).
        ``None`` (default) adds nothing, reproducing the original model.
    oversample : int, default 1
        Modèle d'instrument : ``mask`` est ``oversample`` fois plus fin que
        ``measured_psf`` (voir ``OpticalConfig.detector_oversample``).
    nonoptical : dict, optional
        Flou hors optique ``{"jitter", "smear", "smear_angle", "diffusion"}``
        [px du détecteur, rad] (:func:`eoqual.phaseretrieval.optics.detector_psf`).

    Returns
    -------
    NDArray
        Flattened residual vector (amplitude domain: ``sqrt`` of the PSF).

    Notes
    -----
    ``measured_psf`` is clipped to non-negative before the square root —
    a real (or realistically simulated, e.g.
    :func:`eoqual.phaseretrieval.simulation.noise.apply_detector_noise`)
    acquisition can carry slightly negative pixels (read noise, background
    subtraction) that would otherwise make ``least_squares`` fail outright
    (``sqrt`` of a negative number). Same precaution already taken in
    :func:`backends.gerchberg_saxton.gerchberg_saxton`'s target amplitude.
    ``model_psf`` needs no such clipping: it is ``|FFT|**2`` by
    construction (:func:`optics.psf_from_phase`), always non-negative.
    """
    phase = phase_from_coefficients(coeffs_rad, basis, mask)
    if known_phase_rad is not None:
        phase = phase + known_phase_rad
    model_psf = detector_psf(psf_from_phase(phase, mask), oversample, measured_psf.shape[0], **(nonoptical or {}))

    residual = np.sqrt(model_psf) - np.sqrt(np.maximum(measured_psf, 0.0))
    if weight is not None:
        residual = residual * np.sqrt(weight)

    return residual.ravel()


def fit_zernike_from_psf(
    psf: NDArray[np.float64],
    mask: NDArray[np.float64],
    cfg: OpticalConfig,
) -> Tuple[NDArray[np.float64], Dict[str, float]]:
    """
    Estimate Zernike coefficients by directly fitting a single PSF.

    Parameters
    ----------
    psf : NDArray
        Measured PSF (energy-normalised).
    mask : NDArray
        Pupil mask.
    cfg : OpticalConfig
        Configuration.

    Returns
    -------
    coeffs_nm : NDArray
        Zernike coefficients (Noll order), in nanometres of WFE.
    diagnostics : dict
        Optimisation diagnostics: final cost, number of function
        evaluations, solver status message, PSF-domain RMSE, and
        ``nonoptical`` (flou hors optique du modèle : valeurs fixées ou
        ajustées, px du détecteur).
    """
    o = int(cfg.detector_oversample)
    if o < 1 or o % 2 == 0:
        raise ValueError("detector_oversample doit être un entier impair ≥ 1.")
    n_det = psf.shape[0]
    if psf.shape != (n_det, n_det) or mask.shape[0] != mask.shape[1] or (o == 1 and mask.shape != psf.shape) \
            or mask.shape[0] < n_det * o:
        raise ValueError(f"PSF carrée, et mask carré d'au moins {n_det * o} pixels de côté (PSF × "
                         f"detector_oversample ; égal à la PSF si detector_oversample = 1) : {mask.shape} reçu.")
    fixed = {"jitter": cfg.jitter_px, "smear": cfg.smear_px, "diffusion": cfg.diffusion_px}
    if any(v < 0 for v in fixed.values()):
        raise ValueError("jitter_px, smear_px et diffusion_px doivent être positifs ou nuls.")
    free = tuple(cfg.fit_nonoptical)
    if any(k not in NONOPTICAL_PARAMS for k in free) or len(set(free)) != len(free):
        raise ValueError(f"fit_nonoptical : noms distincts parmi {NONOPTICAL_PARAMS}.")
    nb = {k: (0.0, 2.0) for k in free}
    nb.update(cfg.nonoptical_bounds or {})
    if any(k not in free for k in nb):
        raise ValueError("nonoptical_bounds : seulement des parties de fit_nonoptical.")
    if any(not 0.0 <= nb[k][0] < nb[k][1] for k in free):
        raise ValueError("nonoptical_bounds : 0 ≤ bas < haut.")

    def blur(values) -> Dict[str, float]:
        out = dict(fixed, smear_angle=cfg.smear_angle)
        out.update(zip(free, map(float, values)))
        return out

    basis = resolve_zernike_basis(
        npix=mask.shape[0], nterms=cfg.zernike_order, mask=mask,
        orthogonalize=cfg.orthogonal_basis, aperture_px=cfg.aperture_px,
    )

    known_phase_rad = None
    if cfg.known_ho_wfe_nm is not None:
        known_phase_rad = wfe_map_to_phase(cfg.known_ho_wfe_nm, cfg.wavelength, mask)

    if cfg.fit_piston_tilt:
        active = np.arange(cfg.zernike_order)
    else:
        active = np.arange(3, cfg.zernike_order)

    weight = _core_weight(psf.shape, cfg.core_weight_radius) if cfg.core_weight_radius else None

    # A priori individuels par mode (généralisation de l2_reg ci-dessus) :
    # voir zernike_priors.py pour la dérivation (MAP gaussien = pénalité L2,
    # MAP uniforme = borne dure) et docs/technique/implementation.md §6.5bis.
    # active contient des positions de tableau 0-based (coeffs[active] = x) ;
    # zernike_priors/zernike_bounds sont indexés en Noll (1-based) -> +1.
    prior_mean_rad, prior_weight = build_prior_penalty(
        cfg.zernike_priors or {}, active + 1, cfg.wavelength,
    )
    has_priors = np.any(prior_weight > 0.0)
    lower_rad, upper_rad = build_prior_bounds(
        cfg.zernike_bounds or {}, active + 1, cfg.wavelength,
    )
    x0 = feasible_start(lower_rad, upper_rad)
    if cfg.initial_nm:
        for noll, value_nm in cfg.initial_nm.items():
            pos = np.flatnonzero(active + 1 == int(noll))
            if pos.size == 0:
                raise ValueError(f"initial_nm : le mode {noll} n'est pas ajusté (modes {active[0] + 1}…"
                                 f"{active[-1] + 1}).")
            x0[pos[0]] = wavefront_to_phase(float(value_nm), cfg.wavelength * 1e9)
        span = np.where(np.isfinite(upper_rad - lower_rad), upper_rad - lower_rad, 1.0)
        x0 = np.clip(x0, lower_rad + 1e-6 * span, upper_rad - 1e-6 * span)

    # parties hors optique ajustées : après les coefficients, départ hors de 0 (dérivée nulle en σ = 0)
    n_z = x0.size
    if free:
        nx0 = []
        for k in free:
            lo, hi = nb[k]
            v = fixed[k]
            nx0.append(v if lo < v < hi else 0.5 * (lo + hi))
        x0 = np.concatenate([x0, nx0])
        lower_rad = np.concatenate([lower_rad, [nb[k][0] for k in free]])
        upper_rad = np.concatenate([upper_rad, [nb[k][1] for k in free]])

    def objective(x: NDArray[np.float64]) -> NDArray[np.float64]:
        coeffs = np.zeros(cfg.zernike_order)
        coeffs[active] = x[:n_z]
        r = residuals(coeffs, psf, basis, mask, weight=weight, known_phase_rad=known_phase_rad,
                      oversample=o, nonoptical=blur(x[n_z:]))
        x = x[:n_z]
        if cfg.l2_reg > 0.0:
            # Tikhonov (L2) regularisation embedded as extra pseudo-residuals:
            # sum(r**2) + l2_reg*sum(x**2) == sum(r**2) + sum((sqrt(l2_reg)*x)**2)
            r = np.concatenate([r, np.sqrt(cfg.l2_reg) * x])
        if has_priors:
            r = np.concatenate([r, prior_weight * (x - prior_mean_rad)])
        return r

    result = least_squares(
        objective,
        x0,
        method="trf",
        bounds=(lower_rad, upper_rad),
        max_nfev=cfg.max_nfev,
        verbose=2 if cfg.verbose else 0,
    )

    coeffs_rad = np.zeros(cfg.zernike_order)
    coeffs_rad[active] = result.x[:n_z]
    nonoptical = blur(result.x[n_z:])

    coeffs_nm = phase_to_wavefront(coeffs_rad, cfg.wavelength * 1e9)

    model_phase = phase_from_coefficients(coeffs_rad, basis, mask)
    if known_phase_rad is not None:
        model_phase = model_phase + known_phase_rad
    model_psf = detector_psf(psf_from_phase(model_phase, mask), o, n_det, **nonoptical)
    psf_rmse = float(np.sqrt(np.mean((model_psf - psf) ** 2)))

    diagnostics = {
        "cost": float(result.cost),
        "nfev": int(result.nfev),
        "status": int(result.status),
        "message": str(result.message),
        "psf_rmse": psf_rmse,
        "nonoptical": nonoptical,
    }

    return coeffs_nm, diagnostics
