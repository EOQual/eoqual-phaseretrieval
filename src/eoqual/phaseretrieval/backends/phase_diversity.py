#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Récupération de phase par diversité de phase modale.

Contrairement aux deux autres méthodes (:mod:`backends.gerchberg_saxton`,
:mod:`backends.optimization`), celle-ci nécessite **deux** PSF en entrée :
une PSF focalisée et une seconde PSF acquise avec un défocus (ou toute
autre aberration) connu et volontairement introduit. Les coefficients de
Zernike sont ajustés conjointement sur les deux images, ce qui lève
l'ambiguïté de signe inhérente à une reconstruction à partir d'une seule
PSF.

Cette contrainte de conception (deux fichiers d'entrée, une configuration
dédiée) est la raison pour laquelle cette méthode n'est *pas* fondue dans
la même fonction bas niveau que les méthodes mono-PSF : elle reste un
module à part, orchestré au même niveau que les autres par
:func:`pipeline.psf_to_wfe`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from eoqual.core.optics.wavefront import phase_to_wavefront, wavefront_to_phase
from numpy.typing import NDArray
from scipy.optimize import least_squares

from ..defocus import DEFAULT_DEFOCUS, resolve_defocus
from ..optics import (_instrument_setup, _nonoptical_start, detector_psf, phase_from_coefficients, psf_from_phase,
                      wfe_map_to_phase)
from ..zernike_basis_orthogonal import resolve_zernike_basis
from ..zernike_priors import build_prior_bounds, build_prior_penalty, feasible_start


@dataclass(slots=True)
class PhaseDiversityConfig:
    """
    Configuration parameters for the phase-diversity fit.

    Parameters
    ----------
    wavelength : float
        Wavelength [m].
    zernike_order : int
        Number of fitted Zernike modes (piston/tip/tilt excluded from the fit).
    defocus : float, optional
        Known diversity applied on the second PSF, as the **Zernike
        coefficient** ``a₄`` of the defocus mode: RMS wavefront error [m]
        (not an axial focal shift). 275e-9 m at 550 nm is λ/2 RMS, i.e.
        ≈ 1.73 waves peak-to-valley. Give this, **or** ``defocus_pv_waves``,
        **or** ``focal_shift`` with ``f_number`` (see
        :mod:`eoqual.phaseretrieval.defocus` and
        ``docs/technique/implementation.md`` §6.3.1). After construction,
        this attribute always holds the resolved ``a₄`` [m]; with none of
        the three given it defaults to 275e-9 m.
    roi_radius : int
        Half-width [px] of the square region of interest used in the cost
        function (centred on the PSF): the residual is computed only on the
        ``2*roi_radius`` × ``2*roi_radius`` central window, not the full
        frame. Almost all of the PSF's energy sits near its centre, so the
        outer pixels are mostly background/noise (and can carry edge
        artefacts — FFT wraparound, other sources in the field, hot
        pixels); including them would dilute the useful signal in the sum
        of residuals and needlessly slow down the solver. Too small a
        value instead crops part of the signal that constrains the
        higher-order Zernike modes (which spread the PSF further out) —
        see ``docs/technique/implementation.md`` §6.3 for the trade-off and
        a worked example.
    loss : str
        Robust loss function name passed to ``scipy.optimize.least_squares``
        (e.g. ``"linear"``, ``"soft_l1"``, ``"huber"``).
    poisson_weighting : bool
        If True, weight residuals by the (photon) shot-noise standard
        deviation instead of using the raw amplitude difference.
    max_nfev : int, optional
        Maximum number of residual-function evaluations. ``None`` uses
        scipy's default.
    verbose : bool
        Print the solver's convergence trace.
    orthogonal_basis : bool, default False
        Fit on a Gram-Schmidt basis orthogonalised on the actual mask
        (see :class:`zernike_fit.ZernikeConfig` and §10 of
        ``docs/technique/pupilles.md``) instead of the standard Noll basis —
        recommended for an obstructed pupil (central obstruction,
        spiders). ``False`` (default) keeps the historical behaviour.
    aperture_px : int, optional
        Diameter [px] of the aperture within ``mask``, when it does not
        fill the whole array — see
        ``backends.optimization.OpticalConfig.aperture_px`` and §12.5 of
        ``docs/technique/resolutions.md``. ``None`` (default): auto-detected from
        ``mask`` itself (``pupil.detect_aperture_px``).
    known_ho_wfe_nm : NDArray, optional
        Known, **fixed** wavefront-error map [nm] — typically a high-order
        (HO) contribution beyond ``zernike_order``, measured independently
        — added to the fitted low-order phase in **both** channels (focus
        and defocus): it is a static contribution of the optics, present
        regardless of the diversity term (see §11.3 of
        ``docs/technique/modele-systeme.md``). Same shape as the PSF/mask. Never
        optimised, exactly like ``defocus`` itself. ``None`` (default)
        disables it, reproducing the original model.
    zernike_priors : dict, optional
        Per-mode informative prior, as ``{noll_index: (mean_nm, sigma_nm)}``
        — a Bayesian MAP Gaussian prior added to the residual vector as a
        per-mode L2 penalty, exactly like
        ``backends.optimization.OpticalConfig.zernike_priors`` (same helper,
        :func:`eoqual.phaseretrieval.zernike_priors.build_prior_penalty`;
        see its docstring and ``docs/technique/implementation.md`` §6.5bis for the
        derivation). Unlike ``OpticalConfig``, there is no ``l2_reg`` here
        to generalise from — this is the only prior mechanism on this
        method. **Caveat specific to this method:** the pseudo-residuals
        encoding the prior go through the *same* robust ``loss`` as the
        data residuals (below) — the exact Gaussian-MAP equivalence holds
        only for ``loss="linear"``; with the default ``"soft_l1"`` the
        prior is effectively robustified too (large deviations from
        ``mean_nm`` are penalised less than a pure quadratic would, same
        rationale as robustifying the data term against outlier pixels).
        ``None`` (default) disables it.
    zernike_bounds : dict, optional
        Per-mode hard box constraint, as
        ``{noll_index: (low_nm, high_nm)}`` — a uniform-prior MAP,
        equivalent in spirit to ``zernike_priors`` but as a hard bound
        (:func:`eoqual.phaseretrieval.zernike_priors.build_prior_bounds`).
        ``None`` (default) leaves every mode unbounded.
    defocus_pv_waves : float, optional
        Diversity as the peak-to-valley wavefront error of the defocus
        [waves] — the usual figure in the phase-diversity literature
        (about 0.5 to 2 waves PV); converted with ``a₄ = PV · λ / (2√3)``.
    focal_shift : float, optional
        Diversity as an axial shift ``Δz`` of the detector / image plane [m]
        (typically µm to mm); needs ``f_number``. Converted with
        ``a₄ = Δz / (16√3 N²)`` (paraxial).
    f_number : float, optional
        Working f-number ``N = f / D`` (image space), for ``focal_shift``.
    detector_oversample : int, default 1
        **Modèle d'instrument** (§11.4 de ``docs/technique/modele-systeme.md``),
        comme ``backends.optimization.OpticalConfig.detector_oversample`` :
        les deux PSF sont sur la grille du détecteur et ``mask`` sur une
        grille ``detector_oversample`` fois plus fine, d'au moins
        ``psf.shape[0] * detector_oversample`` pixels de côté ; les deux PSF
        modèles passent par :func:`eoqual.phaseretrieval.optics.detector_psf`
        (flou hors optique, intégration sur le pixel, décimation,
        repliement compris). La diversité lève alors aussi l'ambiguïté de
        signe d'une PSF sous-échantillonnée (Q ≈ 1). Impair. ``1``
        (défaut) avec un flou nul : modèle de diffraction seul, comme avant.
    jitter_px, smear_px, smear_angle, diffusion_px : float, default 0
        Flou hors optique du modèle d'instrument, commun aux deux PSF
        [pixels du détecteur ; ``smear_angle`` en radians] : valeurs fixées,
        ou points de départ des parties de ``fit_nonoptical``.
    fit_nonoptical : tuple of str, default ()
        Parties du flou hors optique ajustées avec les coefficients, parmi
        ``"jitter"``, ``"smear"`` et ``"diffusion"`` (voir ``OpticalConfig``).
    nonoptical_bounds : dict, optional
        Bornes ``{nom: (bas, haut)}`` [px] des parties ajustées ; défaut
        ``(0, 2)``.

    Notes
    -----
    Several of ``defocus``, ``defocus_pv_waves`` and ``focal_shift`` may be
    given only if they agree; otherwise :class:`ValueError`. A positive
    value of any of them gives a positive ``a₄`` (pupil phase higher at the
    edge than at the centre); check once which physical direction that is
    on the instrument.
    """
    wavelength: float = 550e-9
    zernike_order: int = 36
    defocus: Optional[float] = None
    roi_radius: int = 32
    loss: str = "soft_l1"
    poisson_weighting: bool = True
    max_nfev: Optional[int] = None
    verbose: bool = True
    orthogonal_basis: bool = False
    aperture_px: Optional[int] = None
    known_ho_wfe_nm: Optional[NDArray[np.float64]] = None
    zernike_priors: Optional[Dict[int, Tuple[float, float]]] = None
    zernike_bounds: Optional[Dict[int, Tuple[float, float]]] = None
    defocus_pv_waves: Optional[float] = None
    focal_shift: Optional[float] = None
    f_number: Optional[float] = None
    detector_oversample: int = 1
    jitter_px: float = 0.0
    smear_px: float = 0.0
    smear_angle: float = 0.0
    diffusion_px: float = 0.0
    fit_nonoptical: Tuple[str, ...] = ()
    nonoptical_bounds: Optional[Dict[str, Tuple[float, float]]] = None

    def __post_init__(self) -> None:
        self.defocus = resolve_defocus(
            self.defocus, defocus_pv_waves=self.defocus_pv_waves, focal_shift=self.focal_shift,
            f_number=self.f_number, wavelength=self.wavelength, default=DEFAULT_DEFOCUS,
        )


def build_roi_mask(shape: Tuple[int, int], radius: int) -> NDArray[np.bool_]:
    """
    Crée une région d'intérêt (ROI) carrée centrée, limitée à l'image.

    Restreindre le résidu des moindres carrés (:func:`residuals`) à cette
    ROI plutôt qu'à l'image entière concentre le coût sur les pixels où se
    trouve l'essentiel de l'énergie de la PSF, plutôt que de le diluer dans
    du bruit de fond ; ça accélère aussi le solveur (moins de pixels par
    évaluation). Voir la docstring de ``roi_radius`` dans
    :class:`PhaseDiversityConfig` pour le compromis taille de ROI / ordre
    de Zernike maximal représentable.

    Parameters
    ----------
    shape : tuple of int
        Taille de l'image ``(ny, nx)``.
    radius : int
        Demi-largeur de la ROI, en pixels.

    Returns
    -------
    NDArray
        Masque booléen, ``True`` à l'intérieur de la ROI.
    """
    ny, nx = shape
    cy, cx = ny // 2, nx // 2

    roi = np.zeros(shape, dtype=bool)
    roi[max(cy - radius, 0):cy + radius, max(cx - radius, 0):cx + radius] = True

    return roi


def poisson_residual(
    model: NDArray[np.float64],
    data: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Résidu pondéré par le bruit de photon (Poisson).

    Parameters
    ----------
    model : NDArray
        PSF simulée.
    data : NDArray
        PSF mesurée.

    Returns
    -------
    NDArray
        Résidu ``(model - data) / sqrt(data)``.
    """
    eps = 1e-12
    sigma = np.sqrt(np.maximum(data, eps))
    return (model - data) / sigma


def diversity_phase(
    basis: NDArray[np.float64],
    defocus: float,
    wavelength: float,
) -> NDArray[np.float64]:
    """
    Build the known diversity phase (defocus) map to add to the fitted phase.

    Parameters
    ----------
    basis : NDArray
        Zernike basis; ``basis[3]`` is the (Noll) defocus mode.
    defocus : float
        Zernike coefficient ``a₄`` of the diversity [m RMS wavefront
        error] — see :mod:`eoqual.phaseretrieval.defocus` to convert from
        a peak-to-valley value or an axial focal shift.
    wavelength : float
        Wavelength [m], for the metres → radians conversion.

    Returns
    -------
    NDArray
        Diversity phase map ``2π a₄ / λ · Z₄`` [rad].
    """
    return wavefront_to_phase(defocus, wavelength) * basis[3]


def residuals(
    active_coeffs: NDArray[np.float64],
    psf_focus: NDArray[np.float64],
    psf_defocus: NDArray[np.float64],
    basis: NDArray[np.float64],
    mask: NDArray[np.float64],
    roi_mask: NDArray[np.bool_],
    cfg: PhaseDiversityConfig,
    nonoptical: Optional[Dict[str, float]] = None,
) -> NDArray[np.float64]:
    """
    Joint residual vector over the focused and defocused PSF.

    Parameters
    ----------
    active_coeffs : NDArray
        Zernike coefficients [rad] for modes 4..zernike_order (piston/tip/tilt
        excluded).
    psf_focus : NDArray
        Focused PSF.
    psf_defocus : NDArray
        Defocused (diversity) PSF.
    basis : NDArray
        Zernike basis.
    mask : NDArray
        Binary pupil mask.
    roi_mask : NDArray
        Region of interest over which the residuals are computed.
    cfg : PhaseDiversityConfig
        Configuration (``detector_oversample`` : modèle d'instrument).
    nonoptical : dict, optional
        Flou hors optique du modèle (``jitter``, ``smear``, ``smear_angle``,
        ``diffusion``) ; défaut : aucun.

    Returns
    -------
    NDArray
        Concatenated, flattened residual vector for both PSF.
    """
    coeffs = np.zeros(cfg.zernike_order, dtype=np.float64)
    coeffs[3:] = active_coeffs

    phase = phase_from_coefficients(coeffs, basis, mask)
    if cfg.known_ho_wfe_nm is not None:
        phase = phase + wfe_map_to_phase(cfg.known_ho_wfe_nm, cfg.wavelength, mask)

    o, n_det, blur = int(cfg.detector_oversample), psf_focus.shape[0], nonoptical or {}
    psf_model_focus = detector_psf(psf_from_phase(phase, mask), o, n_det, **blur)

    diversity = diversity_phase(basis, cfg.defocus, cfg.wavelength)
    psf_model_defocus = detector_psf(psf_from_phase(phase + diversity, mask), o, n_det, **blur)

    mf, md = psf_model_focus[roi_mask], psf_model_defocus[roi_mask]
    df, dd = psf_focus[roi_mask], psf_defocus[roi_mask]

    if cfg.poisson_weighting:
        r1 = poisson_residual(mf, df)
        r2 = poisson_residual(md, dd)
    else:
        r1 = np.sqrt(mf) - np.sqrt(df)
        r2 = np.sqrt(md) - np.sqrt(dd)

    return np.concatenate([r1.ravel(), r2.ravel()])


def fit_phase_diversity(
    psf_focus: NDArray[np.float64],
    psf_defocus: NDArray[np.float64],
    mask: NDArray[np.float64],
    cfg: PhaseDiversityConfig,
) -> Tuple[NDArray[np.float64], Dict[str, float]]:
    """
    Estimate Zernike coefficients from a focused/defocused PSF pair.

    Parameters
    ----------
    psf_focus : NDArray
        Focused PSF (energy-normalised).
    psf_defocus : NDArray
        Defocused PSF (energy-normalised), same shape.
    mask : NDArray
        Pupil mask: same shape as the PSF, or a finer grid with
        ``detector_oversample`` (instrument model).
    cfg : PhaseDiversityConfig
        Configuration.

    Returns
    -------
    coeffs_nm : NDArray
        Zernike coefficients (Noll order), in nanometres of WFE.
    diagnostics : dict
        Optimisation diagnostics: final cost, number of function
        evaluations, solver status message, PSF-domain RMSE (both
        channels) and ``nonoptical`` (flou hors optique du modèle : valeurs
        fixées ou ajustées, px du détecteur).
    """
    if psf_defocus.shape != psf_focus.shape:
        raise ValueError(f"Les deux PSF doivent avoir la même taille : {psf_focus.shape}, {psf_defocus.shape}.")
    o, fixed, free, nb = _instrument_setup(cfg, psf_focus.shape, mask.shape)

    def blur(values) -> Dict[str, float]:
        out = dict(fixed, smear_angle=cfg.smear_angle)
        out.update(zip(free, map(float, values)))
        return out

    basis = resolve_zernike_basis(
        npix=mask.shape[0], nterms=cfg.zernike_order, mask=mask,
        orthogonalize=cfg.orthogonal_basis, aperture_px=cfg.aperture_px,
    )
    roi_mask = build_roi_mask(psf_focus.shape, cfg.roi_radius)

    active = np.arange(3, cfg.zernike_order)

    # A priori individuels par mode : même mécanisme que
    # backends.optimization (voir zernike_priors.py et
    # docs/technique/implementation.md §6.5bis pour la dérivation). active contient
    # des positions de tableau 0-based -> +1 pour l'indexation Noll.
    prior_mean_rad, prior_weight = build_prior_penalty(
        cfg.zernike_priors or {}, active + 1, cfg.wavelength,
    )
    has_priors = np.any(prior_weight > 0.0)
    lower_rad, upper_rad = build_prior_bounds(
        cfg.zernike_bounds or {}, active + 1, cfg.wavelength,
    )
    x0 = feasible_start(lower_rad, upper_rad)

    # parties hors optique ajustées : après les coefficients
    n_z = x0.size
    if free:
        x0 = np.concatenate([x0, _nonoptical_start(fixed, free, nb)])
        lower_rad = np.concatenate([lower_rad, [nb[k][0] for k in free]])
        upper_rad = np.concatenate([upper_rad, [nb[k][1] for k in free]])

    def objective(x: NDArray[np.float64]) -> NDArray[np.float64]:
        r = residuals(x[:n_z], psf_focus, psf_defocus, basis, mask, roi_mask, cfg, nonoptical=blur(x[n_z:]))
        if has_priors:
            r = np.concatenate([r, prior_weight * (x[:n_z] - prior_mean_rad)])
        return r

    result = least_squares(
        objective,
        x0=x0,
        method="trf",
        loss=cfg.loss,
        f_scale=1.0,
        bounds=(lower_rad, upper_rad),
        max_nfev=cfg.max_nfev,
        verbose=2 if cfg.verbose else 0,
    )

    coeffs_rad = np.zeros(cfg.zernike_order)
    coeffs_rad[3:] = result.x[:n_z]
    nonoptical = blur(result.x[n_z:])

    coeffs_nm = phase_to_wavefront(coeffs_rad, cfg.wavelength * 1e9)

    phase = phase_from_coefficients(coeffs_rad, basis, mask)
    if cfg.known_ho_wfe_nm is not None:
        phase = phase + wfe_map_to_phase(cfg.known_ho_wfe_nm, cfg.wavelength, mask)
    diversity = diversity_phase(basis, cfg.defocus, cfg.wavelength)
    n_det = psf_focus.shape[0]
    model_focus = detector_psf(psf_from_phase(phase, mask), o, n_det, **nonoptical)
    model_defocus = detector_psf(psf_from_phase(phase + diversity, mask), o, n_det, **nonoptical)

    diagnostics = {
        "cost": float(result.cost),
        "nfev": int(result.nfev),
        "status": int(result.status),
        "message": str(result.message),
        "psf_focus_rmse": float(np.sqrt(np.mean((model_focus - psf_focus) ** 2))),
        "psf_defocus_rmse": float(np.sqrt(np.mean((model_defocus - psf_defocus) ** 2))),
        "nonoptical": nonoptical,
    }

    return coeffs_nm, diagnostics
