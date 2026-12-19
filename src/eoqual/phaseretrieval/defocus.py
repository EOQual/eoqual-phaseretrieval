"""
Defocus diversity: the three usual ways of stating it, and conversions.

The phase-diversity model adds a known phase to the second PSF:
``φ_div = 2π · a₄ / λ · Z₄``, with ``Z₄ = √3 (2ρ² − 1)`` the Noll defocus
mode (RMS 1 on the unit disk). Internally, the diversity is therefore
always the **Zernike coefficient** ``a₄``: the RMS wavefront error of the
defocus term, in **metres** (``PhaseDiversityConfig.defocus``).

Three ways of giving it (see ``docs/technique/implementation.md`` §6.3.1):

==================  =============================  ==========================
Quantity            Typical use                    Conversion to ``a₄`` [m]
==================  =============================  ==========================
``a₄`` RMS [m]      model, Zernike coefficients    —
PV [waves]          phase-diversity literature     ``a₄ = PV · λ / (2√3)``
``Δz`` [m] + ``N``  instrument setting (detector   ``a₄ = Δz / (16√3 N²)``
                    or image-plane shift)
==================  =============================  ==========================

- PV (peak-to-valley) wavefront of a pure defocus term ``W₀₂₀ ρ²`` is
  ``W₀₂₀``; it equals the PV of ``a₄ Z₄``, i.e. ``2√3 a₄``.
- An axial shift ``Δz`` of the image plane, for a working f-number
  ``N = f / D`` (image space), produces ``W₀₂₀ = Δz / (8 N²)`` (paraxial
  approximation, Goodman, *Introduction to Fourier Optics*, §6.4.4).
  ``Δz`` is a mechanical displacement, typically tens of micrometres to
  millimetres — **not** nanometres: one wave PV at 550 nm and F/10 is
  ``Δz ≈ 0.44 mm``.

Sign: a positive value of any of the three quantities gives a positive
``a₄``, i.e. a pupil phase higher at the edge than at the centre in this
model. The physical direction that corresponds to it (detector moved
towards or away from the optics) depends on the sign conventions of the
instrument: check it once on a known case (simulation or a measured
through-focus series), because a diversity of the wrong sign biases the
even modes of the fit.

The formulas themselves are those of :mod:`eoqual.core.optics.wavefront`;
this module adds the units of the configurations (metres, waves) and
:func:`resolve_defocus`.
"""
from __future__ import annotations

import math
from typing import Optional

from eoqual.core.optics import wavefront as core_wavefront

__all__ = [
    "DEFAULT_DEFOCUS",
    "pv_waves_to_defocus",
    "defocus_to_pv_waves",
    "focal_shift_to_defocus",
    "defocus_to_focal_shift",
    "resolve_defocus",
]

#: Default diversity of the configurations, ``a₄`` [m RMS]: λ/2 RMS at
#: 550 nm, ≈ 1.73 waves PV (within the usual 0.5 to 2 waves PV).
DEFAULT_DEFOCUS = 275e-9


def pv_waves_to_defocus(pv_waves: float, wavelength: float) -> float:
    """
    Zernike coefficient ``a₄`` [m RMS] of a defocus of ``pv_waves`` waves
    peak-to-valley: ``a₄ = PV · λ / (2√3)``.

    Parameters
    ----------
    pv_waves : float
        Peak-to-valley wavefront error of the defocus [waves].
    wavelength : float
        Wavelength [m].
    """
    if wavelength <= 0:
        raise ValueError(f"wavelength must be > 0, got {wavelength}")
    return float(core_wavefront.pv_to_defocus(float(pv_waves) * wavelength))


def defocus_to_pv_waves(defocus: float, wavelength: float) -> float:
    """Inverse of :func:`pv_waves_to_defocus`: PV [waves] of a defocus ``a₄`` [m RMS]."""
    if wavelength <= 0:
        raise ValueError(f"wavelength must be > 0, got {wavelength}")
    return float(core_wavefront.defocus_to_pv(defocus)) / wavelength


def focal_shift_to_defocus(focal_shift: float, f_number: float) -> float:
    """
    Zernike coefficient ``a₄`` [m RMS] of an axial shift ``focal_shift`` of
    the image plane: ``W₀₂₀ = Δz / (8 N²)`` (PV), ``a₄ = W₀₂₀ / (2√3)``.

    Parameters
    ----------
    focal_shift : float
        Axial shift ``Δz`` of the detector / image plane [m].
    f_number : float
        Working f-number ``N = f / D`` in image space.

    Notes
    -----
    Paraxial approximation, valid for the moderate apertures of imaging
    instruments; independent of the wavelength.
    """
    if f_number <= 0:
        raise ValueError(f"f_number must be > 0, got {f_number}")
    return float(core_wavefront.focal_shift_to_defocus(focal_shift, f_number))


def defocus_to_focal_shift(defocus: float, f_number: float) -> float:
    """Inverse of :func:`focal_shift_to_defocus`: ``Δz`` [m] of a defocus ``a₄`` [m RMS]."""
    if f_number <= 0:
        raise ValueError(f"f_number must be > 0, got {f_number}")
    return float(core_wavefront.defocus_to_focal_shift(defocus, f_number))


def resolve_defocus(
    defocus: Optional[float] = None,
    *,
    defocus_pv_waves: Optional[float] = None,
    focal_shift: Optional[float] = None,
    f_number: Optional[float] = None,
    wavelength: Optional[float] = None,
    default: Optional[float] = None,
) -> float:
    """
    Diversity coefficient ``a₄`` [m RMS] from whichever of the three
    quantities is given.

    Parameters
    ----------
    defocus : float, optional
        ``a₄`` [m RMS], used as is.
    defocus_pv_waves : float, optional
        PV [waves]; needs ``wavelength``.
    focal_shift : float, optional
        ``Δz`` [m]; needs ``f_number``.
    f_number, wavelength : float, optional
        See above.
    default : float, optional
        Returned when none of the three is given; ``None`` makes that case
        an error.

    Raises
    ------
    ValueError
        If none is given and there is no default, if a needed companion
        parameter is missing, or if several are given and disagree
        (relative tolerance ``1e-9``) — giving several consistent values
        is accepted.
    """
    candidates = {}
    if defocus is not None:
        candidates["defocus"] = float(defocus)
    if defocus_pv_waves is not None:
        if wavelength is None:
            raise ValueError("defocus_pv_waves needs the wavelength.")
        candidates["defocus_pv_waves"] = pv_waves_to_defocus(defocus_pv_waves, wavelength)
    if focal_shift is not None:
        if f_number is None:
            raise ValueError("focal_shift needs f_number (working f-number f/D).")
        candidates["focal_shift"] = focal_shift_to_defocus(focal_shift, f_number)
    if not candidates:
        if default is None:
            raise ValueError(
                "Phase diversity needs the known defocus: give defocus (a4, m RMS), "
                "defocus_pv_waves (waves PV) or focal_shift (m) with f_number."
            )
        return float(default)
    values = list(candidates.values())
    ref = values[0]
    for v in values[1:]:
        if not math.isclose(v, ref, rel_tol=1e-9, abs_tol=1e-18):
            detail = ", ".join(f"{k} → a4 = {val:.6g} m" for k, val in candidates.items())
            raise ValueError(f"Inconsistent defocus values ({detail}); give only one of them.")
    return ref
