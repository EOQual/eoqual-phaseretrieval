#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Génération d'une paire focus/défocus (diversité de phase) à vérité de
Zernike connue, avec bruit détecteur réaliste.

Simule la donnée d'entrée du backend ``phase_diversity``
(:mod:`eoqual.phaseretrieval.backends.phase_diversity`) : deux images
d'étoile, une à focus nominal et une avec un défocus connu et
volontairement introduit — exactement le protocole de mesure décrit au
§5 de ``docs/technique/guide.md``. Réutilise
:func:`eoqual.phaseretrieval.backends.phase_diversity.diversity_phase`
pour construire la phase de diversité, afin que le défocus simulé ici
suive exactement la même convention (unités, signe) que celle attendue
par ``PhaseDiversityConfig.defocus`` côté récupération de phase — un
``defocus`` simulé peut donc être réinjecté tel quel dans
``fit_phase_diversity`` pour une validation de bout en bout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from eoqual.core.optics.wavefront import wavefront_to_phase
from numpy.typing import NDArray

from ..backends.phase_diversity import diversity_phase
from ..defocus import DEFAULT_DEFOCUS, resolve_defocus
from ..optics import phase_from_coefficients, psf_from_phase, wfe_map_to_phase
from ..pupil import PupilGenerator
from ..zernike_basis_orthogonal import resolve_zernike_basis
from .noise import DetectorNoiseConfig, apply_detector_noise
from .psf_simulator import CoeffsInput, coeffs_to_array


@dataclass(slots=True)
class PhaseDiversitySimulationConfig:
    """
    Paramètres de simulation d'une paire focus/défocus.

    Parameters
    ----------
    wavelength : float
        Longueur d'onde [m].
    npix : int
        Taille (pixels) de la grille PSF/pupille, carrée.
    zernike_order : int
        Nombre de modes de Zernike (ordre de Noll) de la base utilisée.
    defocus : float, optional
        Diversité connue, en **coefficient de Zernike** ``a₄`` du mode de
        défocalisation : erreur de front d'onde RMS [m], pas un déplacement
        du plan focal — même convention que
        ``backends.phase_diversity.PhaseDiversityConfig.defocus``. Donner
        ``defocus``, **ou** ``defocus_pv_waves``, **ou** ``focal_shift`` avec
        ``f_number`` (:mod:`eoqual.phaseretrieval.defocus`). Après
        construction, l'attribut contient toujours ``a₄`` [m] ; sans aucun
        des trois, 275e-9 m (λ/2 RMS à 550 nm, ≈ 1,73 onde crête à creux).
    noise : DetectorNoiseConfig, optional
        Bruit détecteur (Poisson + lecture) appliqué aux deux images.
        ``None`` (défaut) : paire idéale, sans bruit.
    orthogonal_basis : bool, default False
        Si ``True``, les coefficients (aberration statique) sont
        interprétés dans la base ré-orthogonalisée par Gram-Schmidt sur le
        masque (§10 de ``docs/technique/pupilles.md``) plutôt que la base de
        Noll standard — à utiliser pour tester
        ``PhaseDiversityConfig(orthogonal_basis=True)`` de façon cohérente
        (même remarque que pour ``simulate_psf_from_zernike``). Le terme
        de diversité (``defocus``) lui-même n'est pas affecté par ce
        réglage : ``diversity_phase`` n'utilise que ``basis[3]``, et sur
        un masque centrosymétrique la composante piston que Gram-Schmidt y
        mélange n'a aucun effet sur la PSF (un piston global n'affecte pas
        une intensité) — seul un masque *non* centrosymétrique (bras
        d'araignée asymétriques) pourrait faire apparaître un léger
        tip-tilt parasite dans ce terme, non pris en compte ici.
    known_ho_wfe_nm : NDArray, optional
        Carte de WFE haut ordre (HO) [nm] ajoutée à la phase bas ordre
        dans **les deux** canaux (focus et défocus) — une contribution
        statique de l'optique, présente indépendamment du terme de
        diversité (voir §11.3 de ``docs/technique/modele-systeme.md``) — pour tester
        ``PhaseDiversityConfig.known_ho_wfe_nm`` de bout en bout. ``None``
        (défaut) : pas de contribution HO.
    aperture_px : int, optional
        Diamètre [px] de l'ouverture à l'intérieur du cadre ``npix x
        npix`` — contrôle du suréchantillonnage, en mémoire (voir
        :class:`eoqual.phaseretrieval.pupil.PupilGenerator` et §12.5 de
        ``docs/technique/resolutions.md``). Si ``mask is None`` dans
        :func:`simulate_phase_diversity_pair`, contrôle le masque généré
        par défaut. Si un ``mask`` personnalisé est fourni, ``None``
        (défaut) auto-détecte l'ouverture réelle depuis ce masque
        (:func:`eoqual.phaseretrieval.pupil.detect_aperture_px`).
        Appliqué de façon cohérente au masque généré et à la base de
        Zernike (vérité bas ordre *et* terme de diversité, tous deux
        construits à partir de la même base).
    defocus_pv_waves : float, optional
        Diversité en front d'onde crête à creux [ondes], la grandeur
        usuelle de la littérature : ``a₄ = PV · λ / (2√3)``.
    focal_shift : float, optional
        Diversité en déplacement axial ``Δz`` du détecteur [m] ; demande
        ``f_number`` : ``a₄ = Δz / (16√3 N²)``.
    f_number : float, optional
        Nombre d'ouverture de travail ``N = f / D``, pour ``focal_shift``.
    """

    wavelength: float = 550e-9
    npix: int = 256
    zernike_order: int = 15
    defocus: Optional[float] = None
    noise: Optional[DetectorNoiseConfig] = None
    orthogonal_basis: bool = False
    known_ho_wfe_nm: Optional[NDArray[np.float64]] = None
    aperture_px: Optional[int] = None
    defocus_pv_waves: Optional[float] = None
    focal_shift: Optional[float] = None
    f_number: Optional[float] = None

    def __post_init__(self) -> None:
        self.defocus = resolve_defocus(
            self.defocus, defocus_pv_waves=self.defocus_pv_waves, focal_shift=self.focal_shift,
            f_number=self.f_number, wavelength=self.wavelength, default=DEFAULT_DEFOCUS,
        )


def simulate_phase_diversity_pair(
    coeffs_nm: CoeffsInput,
    cfg: PhaseDiversitySimulationConfig,
    *,
    mask: Optional[NDArray[np.float64]] = None,
) -> Dict[str, object]:
    """
    Simule une paire d'images d'étoile focus/défocus, à vérité de Zernike
    et de défocus connues, pour tester ``fit_phase_diversity`` de bout en
    bout (voir §6.4 de ``docs/technique/implementation.md``).

    Parameters
    ----------
    coeffs_nm : dict[int, float] or NDArray
        Coefficients de Zernike (Noll) de l'aberration statique du
        système, en nm WFE — voir
        :func:`eoqual.phaseretrieval.simulation.psf_simulator.coeffs_to_array`.
        N'inclut *pas* le défocus de diversité lui-même, ajouté séparément
        via ``cfg.defocus`` (comme sur un instrument réel : c'est un
        déplacement mécanique connu, pas un mode à estimer).
    cfg : PhaseDiversitySimulationConfig
        Paramètres de simulation (longueur d'onde, défocus, bruit...).
    mask : NDArray, optional
        Masque pupillaire binaire. Par défaut, un disque plein non
        obstrué.

    Returns
    -------
    dict
        - ``"psf_focus"``, ``"psf_defocus"`` : images bruitées (ou idéales
          si ``cfg.noise is None``), directement utilisables par
          ``fit_phase_diversity(psf_focus, psf_defocus, mask, pd_cfg)``
          (avec ``pd_cfg.defocus == cfg.defocus``).
        - ``"psf_focus_truth"``, ``"psf_defocus_truth"`` : versions
          idéales sans bruit.
        - ``"mask"`` : masque pupillaire utilisé.
        - ``"coeffs_nm"`` : coefficients réellement appliqués (tableau
          dense, longueur ``zernike_order``, dans la base choisie via
          ``cfg.orthogonal_basis``) — la vérité terrain à comparer aux
          coefficients récupérés (ajustés avec le *même* réglage).
        - ``"defocus"``, ``"wavelength"`` : rappel des paramètres utilisés.
        - ``"orthogonal_basis"`` : rappel du réglage utilisé.
        - ``"aperture_px"`` : rappel du réglage utilisé (ou ``None``).
        - ``"known_ho_wfe_nm"`` : rappel de la carte HO utilisée (ou ``None``).

    Raises
    ------
    ValueError
        Si ``cfg.orthogonal_basis=True`` et qu'au moins un mode d'indice ≤
        ``cfg.zernike_order`` est linéairement dépendant des précédents
        sur ce masque — voir :func:`resolve_zernike_basis`. Ou si
        ``cfg.known_ho_wfe_nm`` n'a pas la forme de ``mask``.
    """
    if mask is None:
        mask = PupilGenerator(cfg.npix, aperture_px=cfg.aperture_px).simple_disk()

    coeffs_arr_nm = coeffs_to_array(coeffs_nm, cfg.zernike_order)

    basis = resolve_zernike_basis(
        npix=cfg.npix, nterms=cfg.zernike_order, mask=mask,
        orthogonalize=cfg.orthogonal_basis, aperture_px=cfg.aperture_px,
    )
    coeffs_arr_rad = wavefront_to_phase(coeffs_arr_nm, cfg.wavelength * 1e9)
    phase_rad = phase_from_coefficients(coeffs_arr_rad, basis, mask)
    if cfg.known_ho_wfe_nm is not None:
        phase_rad = phase_rad + wfe_map_to_phase(cfg.known_ho_wfe_nm, cfg.wavelength, mask)
    diversity_rad = diversity_phase(basis, cfg.defocus, cfg.wavelength)

    psf_focus_truth = psf_from_phase(phase_rad, mask)
    psf_defocus_truth = psf_from_phase(phase_rad + diversity_rad, mask)

    if cfg.noise is not None:
        # seed_offset différent entre les deux images : même flux/bruit de
        # lecture *paramétrés*, mais tirages indépendants (comme deux
        # poses réelles), pas une simple copie du même bruit.
        psf_focus = apply_detector_noise(psf_focus_truth, cfg.noise, seed_offset=0)
        psf_defocus = apply_detector_noise(psf_defocus_truth, cfg.noise, seed_offset=1)
    else:
        psf_focus, psf_defocus = psf_focus_truth, psf_defocus_truth

    return {
        "psf_focus": psf_focus,
        "psf_defocus": psf_defocus,
        "psf_focus_truth": psf_focus_truth,
        "psf_defocus_truth": psf_defocus_truth,
        "mask": mask,
        "coeffs_nm": coeffs_arr_nm,
        "defocus": cfg.defocus,
        "wavelength": cfg.wavelength,
        "orthogonal_basis": cfg.orthogonal_basis,
        "aperture_px": cfg.aperture_px,
        "known_ho_wfe_nm": cfg.known_ho_wfe_nm,
    }
