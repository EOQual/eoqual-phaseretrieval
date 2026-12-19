"""Convention de pixel des profils d'étoile empiriques.

Le pixel ``(i, j)`` couvre ``[i - 0.5, i + 0.5] × [j - 0.5, j + 0.5]`` :
une étoile de centre ``(y0, x0)`` entier a son pic au milieu de ce pixel,
quel que soit le profil.
"""

import numpy as np
import pytest

from eoqual.phaseretrieval.simulation.star_profiles import (
    integrated_star_profile,
    simulate_bayer_star,
)

PARAMS = {
    "gaussian": {"sigma": (1.2, 1.2)},
    "moffat": {"alpha": 1.5, "beta": 4.765},
    "airy": {"radius_zero": 2.0},
}


def _centroid(img):
    y, x = np.indices(img.shape)
    total = img.sum()
    return (y * img).sum() / total, (x * img).sum() / total


@pytest.mark.parametrize("profile", ["gaussian", "moffat", "airy"])
def test_peak_on_requested_pixel(profile):
    """Centre entier : pic au milieu du pixel demandé, voisins symétriques."""
    img = integrated_star_profile((21, 21), (10.0, 10.0), profile, PARAMS[profile])
    assert np.unravel_index(np.argmax(img), img.shape) == (10, 10)
    # Symétrie : les deux voisins horizontaux (et verticaux) sont égaux.
    assert img[10, 9] == pytest.approx(img[10, 11], rel=1e-5)
    assert img[9, 10] == pytest.approx(img[11, 10], rel=1e-5)


@pytest.mark.parametrize("profile", ["gaussian", "moffat", "airy"])
@pytest.mark.parametrize("center", [(20.0, 20.0), (20.3, 19.6)])
def test_centroid_matches_center(profile, center):
    """Le barycentre retrouve le centre demandé, entier ou sous-pixel."""
    # Étoile au milieu de l'image : les ailes (lentes pour Airy) sont tronquées
    # de façon presque symétrique.
    img = integrated_star_profile((41, 41), center, profile, PARAMS[profile], oversample=9)
    cy, cx = _centroid(img)
    assert cy == pytest.approx(center[0], abs=0.02)
    assert cx == pytest.approx(center[1], abs=0.02)


def test_bayer_star_centroid():
    """Même convention à travers l'assemblage Bayer RGGB."""
    params = {band: PARAMS["moffat"] for band in "RGB"}
    shifts = {"R": (0.0, 0.0), "G": (0.0, 0.0), "B": (0.0, 0.0)}
    raw = simulate_bayer_star((40, 40), (20.0, 20.0), shifts, "moffat", params)
    cy, cx = _centroid(raw)
    assert cy == pytest.approx(20.0, abs=0.05)
    assert cx == pytest.approx(20.0, abs=0.05)
