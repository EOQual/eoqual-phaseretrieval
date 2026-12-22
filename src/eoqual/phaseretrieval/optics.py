#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modèle optique direct : base de Zernike, synthèse de phase et PSF.

Fonctions purement numériques, partagées par les méthodes de récupération
de phase basées sur une optimisation (``backends.optimization``,
``backends.phase_diversity``). La base de Zernike, la synthèse de phase et
la PSF de Fraunhofer sont des briques d'``eoqual.core.optics.pupil`` (partagées
avec eoqual-deconvolution) ; ce module les expose sous leurs noms
historiques.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from eoqual.core.optics.mtf import nonoptical_otf
from eoqual.core.optics.pupil import phase_from_coefficients, polar_grid, psf_from_phase, zernike_basis
from eoqual.core.optics.wavefront import wavefront_to_phase
from numpy.typing import NDArray

__all__ = ["build_zernike_basis", "phase_from_coefficients", "wfe_map_to_phase", "psf_from_phase", "detector_psf",
           "NONOPTICAL_PARAMS"]

#: Flou hors optique du modèle d'instrument (:func:`detector_psf`), en pixels du détecteur.
NONOPTICAL_PARAMS = ("jitter", "smear", "diffusion")


def _instrument_setup(cfg, psf_shape, mask_shape):
    """
    Vérifie et lit les réglages du modèle d'instrument d'une configuration
    (``detector_oversample``, ``jitter_px``, ``smear_px``, ``smear_angle``,
    ``diffusion_px``, ``fit_nonoptical``, ``nonoptical_bounds``), communs à
    ``OpticalConfig`` et ``PhaseDiversityConfig``.

    Returns
    -------
    (o, fixed, free, bounds)
        Suréchantillonnage, flou hors optique donné ``{nom: px}``, noms des
        parties ajustées, bornes ``{nom: (bas, haut)}`` des parties ajustées.
    """
    o = int(cfg.detector_oversample)
    if o < 1 or o % 2 == 0:
        raise ValueError("detector_oversample doit être un entier impair ≥ 1.")
    n_det = psf_shape[0]
    if tuple(psf_shape) != (n_det, n_det) or mask_shape[0] != mask_shape[1] \
            or (o == 1 and tuple(mask_shape) != tuple(psf_shape)) or mask_shape[0] < n_det * o:
        raise ValueError(f"PSF carrée, et mask carré d'au moins {n_det * o} pixels de côté (PSF × "
                         f"detector_oversample ; égal à la PSF si detector_oversample = 1) : {mask_shape} reçu.")
    fixed = {"jitter": cfg.jitter_px, "smear": cfg.smear_px, "diffusion": cfg.diffusion_px}
    if any(v < 0 for v in fixed.values()):
        raise ValueError("jitter_px, smear_px et diffusion_px doivent être positifs ou nuls.")
    free = tuple(cfg.fit_nonoptical)
    if any(k not in NONOPTICAL_PARAMS for k in free) or len(set(free)) != len(free):
        raise ValueError(f"fit_nonoptical : noms distincts parmi {NONOPTICAL_PARAMS}.")
    bounds = {k: (0.0, 2.0) for k in free}
    bounds.update(cfg.nonoptical_bounds or {})
    if any(k not in free for k in bounds):
        raise ValueError("nonoptical_bounds : seulement des parties de fit_nonoptical.")
    if any(not 0.0 <= bounds[k][0] < bounds[k][1] for k in free):
        raise ValueError("nonoptical_bounds : 0 ≤ bas < haut.")
    return o, fixed, free, bounds


def _nonoptical_start(fixed, free, bounds):
    """Départ des parties ajustées : valeur donnée si dans les bornes, sinon milieu (dérivée nulle en σ = 0)."""
    return [fixed[k] if bounds[k][0] < fixed[k] < bounds[k][1] else 0.5 * (bounds[k][0] + bounds[k][1])
            for k in free]


def build_zernike_basis(
    npix: int,
    nterms: int,
    *,
    aperture_px: Optional[int] = None,
) -> NDArray[np.float64]:
    """
    Generate a Zernike basis (Noll ordering).

    Parameters
    ----------
    npix : int
        Size (in pixels) of the square array on which each mode is sampled.
    nterms : int
        Number of Zernike modes to generate.
    aperture_px : int, optional
        Diameter [px] of the aperture the basis is normalised to, within
        the ``npix x npix`` array — **must match** the ``aperture_px`` used
        to build the pupil mask this basis is paired with (e.g.
        ``pupil.PupilGenerator(npix, aperture_px=...)``, or the
        ``N_pup_target`` returned by ``io_utils.load_and_prepare_mask``
        when it differs from ``npix``). ``None`` (default): the aperture
        is assumed to fill the whole array (``aperture_px = npix``,
        historical behaviour) — correct only when that is actually the
        case. See §12.5 of ``docs/technique/resolutions.md`` for why this matters:
        with a smaller aperture and the default ``rho``/``theta`` (which
        always place the unit circle at the array's own edge), each
        Zernike mode would only ever be evaluated over its own innermost,
        wrongly-normalised fraction inside the true aperture — e.g.
        defocus would never reach its ``+1`` lobe, and its RMS over the
        aperture would not be 1 as the Noll normalisation requires.

    Returns
    -------
    NDArray
        Zernike basis, shape ``(nterms, npix, npix)``.
    """
    if aperture_px is None or aperture_px == npix:
        return zernike_basis(nterms, npix)
    rho, theta = polar_grid(npix, aperture_px)
    return zernike_basis(nterms, rho=rho, theta=theta)




def wfe_map_to_phase(
    wfe_nm: NDArray[np.float64],
    wavelength: float,
    mask: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Convert a WFE map [nm] to a pupil phase map [rad], restricted to the
    pupil.

    Used to inject a **known, fixed** wavefront-error contribution into the
    direct model — typically a high-order (HO) map beyond the fitted
    ``zernike_order``, measured independently (see ``known_ho_wfe_nm`` on
    :class:`backends.optimization.OpticalConfig` and
    :class:`backends.phase_diversity.PhaseDiversityConfig`, and §11.3 of
    ``docs/technique/modele-systeme.md``). Unlike :func:`phase_from_coefficients`,
    the input here is already a pixel map, not a set of modal coefficients
    — no Zernike basis involved, so any spatial pattern (not just a finite
    sum of Zernike modes) can be supplied.

    Parameters
    ----------
    wfe_nm : NDArray
        Wavefront-error map [nm], same shape as ``mask``.
    wavelength : float
        Wavelength [m], used for the nm -> rad conversion.
    mask : NDArray
        Binary pupil mask, shape ``(npix, npix)``.

    Returns
    -------
    NDArray
        Phase map [rad], restricted to the pupil.

    Raises
    ------
    ValueError
        If ``wfe_nm`` and ``mask`` shapes differ.
    """
    if wfe_nm.shape != mask.shape:
        raise ValueError(
            f"wfe_nm shape {wfe_nm.shape} != mask shape {mask.shape}"
        )
    return wavefront_to_phase(wfe_nm, wavelength * 1e9) * mask



def detector_psf(
    fine_psf: NDArray[np.float64],
    oversample: int = 1,
    size: Optional[int] = None,
    *,
    jitter: float = 0.0,
    smear: float = 0.0,
    smear_angle: float = 0.0,
    diffusion: float = 0.0,
) -> NDArray[np.float64]:
    """
    PSF du détecteur à partir d'une PSF optique sur une grille ``oversample``
    fois plus fine (modèle d'instrument, §11.4 de ``modele-systeme.md``).

    Chaîne : flou hors optique en Fourier sur toute la grille fine (gigue et
    diffusion gaussiennes d'écart-type ``jitter`` et ``diffusion``, filé de
    longueur ``smear`` dans la direction ``smear_angle`` [rad, depuis l'axe
    des colonnes] ; longueurs en pixels du détecteur ;
    :func:`eoqual.core.optics.mtf.nonoptical_otf`), valeurs négatives
    mises à 0, recadrage sur ``size × size`` pixels du détecteur, puis
    intégration sur le pixel et décimation : somme des blocs ``oversample ×
    oversample``, le pixel central (``size // 2``) contenant le centre de la
    PSF fine (``N // 2``). Le repliement des fréquences au-delà de Nyquist
    est compris.

    La grille fine ``N × N`` peut déborder du champ du détecteur
    (``N ≥ size · oversample``) : elle fixe l'échantillonnage de la pupille
    (``N / D`` = ``Q · oversample`` pour une pupille de ``D`` pixels) et
    évite que les ailes de la PSF se replient sur le champ par périodicité.

    Parameters
    ----------
    fine_psf : NDArray
        PSF optique ``N × N`` centrée en ``N // 2`` (:func:`psf_from_phase`).
    oversample : int, default 1
        Échantillons fins par pixel du détecteur et par axe, impair.
    size : int, optional
        Côté de la PSF du détecteur ; défaut ``N // oversample``.

    Returns
    -------
    NDArray
        PSF ``size × size``, somme 1. Sans flou, avec ``oversample = 1`` et
        ``size = N`` : ``fine_psf`` elle-même.
    """
    fine_psf = np.asarray(fine_psf, dtype=np.float64)
    o = int(oversample)
    if o < 1 or o % 2 == 0:
        raise ValueError("oversample doit être un entier impair ≥ 1.")
    big = fine_psf.shape[0]
    if fine_psf.ndim != 2 or fine_psf.shape[1] != big:
        raise ValueError("fine_psf doit être carrée.")
    n = big // o if size is None else int(size)
    if n < 1 or n * o > big:
        raise ValueError(f"size · oversample ({n} × {o}) doit tenir dans la grille fine ({big}).")
    blurred = jitter > 0 or smear > 0 or diffusion > 0
    if o == 1 and n == big and not blurred:
        return fine_psf
    psf = fine_psf
    if blurred:
        otf = nonoptical_otf(big, o, jitter_sigma=jitter, smear_length=smear, smear_angle=smear_angle,
                             diffusion_sigma=diffusion)
        psf = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(np.fft.ifftshift(psf)) * otf).real)
        psf = np.clip(psf, 0.0, None)
    start = big // 2 - ((n // 2) * o + o // 2)          # centre fin au centre du pixel n // 2
    crop = psf[start : start + n * o, start : start + n * o]
    det = crop.reshape(n, o, n, o).sum(axis=(1, 3))
    return det / det.sum()
