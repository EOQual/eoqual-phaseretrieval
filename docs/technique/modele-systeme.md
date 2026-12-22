# Vers un modèle système complet

## 11. Vers un modèle système complet (extensions futures)

Le modèle de base ([§4](implementation.md#4-méthodes-retenues-dans-ce-projet), [§6](implementation.md#6-implémentation-technique)) est volontairement simplifié :
pupille + phase Zernike + FFT, sans détecteur (sauf le modèle
d'instrument de la méthode `"optimization"`, §11.4), sans bruit explicite (hors
pondération Poisson optionnelle de la diversité de phase), sans WFE haut
ordre au-delà de `zernike_order`, sans filée (jitter) ni intégration
polychromatique réelle (notre simulateur Bayer, [§6](implementation.md#6-implémentation-technique) du notebook,
approxime chaque bande par une PSF monochromatique séparée plutôt que par
une intégrale sur le spectre du filtre). Cette section synthétise, à titre
de feuille de route, un modèle plus complet identifié lors de la revue de
notes internes sur la diversité de phase.

Ce modèle complet conditionne aussi l'usage du module sur des PSF qui ne
viennent pas d'une source ponctuelle reconstruite sur grille fine
([§5.0](guide.md#50-doù-vient-la-psf-dentrée-)) : une PSF estimée sur des scènes est donnée sur la grille du
détecteur et contient l'intégration sur le pixel, le jitter et le filé ;
à Q < 2, elle est en outre repliée par l'échantillonnage, ce que le
produit d'OTF ci-dessous ne représente pas : il faut y ajouter la
décimation, qui replie les fréquences au-delà de Nyquist. C'est ce que
fait le modèle d'instrument du §11.4.

### 11.1 Décomposition multiplicative en OTF

$$
\text{OTF}_k(\mathbf f) =
\text{OTF}_{\text{opt},k}(\mathbf f)\cdot
\text{OTF}_{\text{HO}}(\mathbf f)\cdot
\text{OTF}_{\text{det}}(\mathbf f)\cdot
\text{OTF}_{\text{jitter},k}(\mathbf f)\cdot
\text{OTF}_{\text{poly},k}(\mathbf f)
$$

où, pour l'image $k$ (diversité $Z_4=\alpha_k$) :
- $\text{OTF}_{\text{opt},k}$ — la seule partie non linéaire (notre modèle
  actuel, [§4](implementation.md#4-méthodes-retenues-dans-ce-projet)) ;
- $\text{OTF}_{\text{HO}}$ — le WFE haut ordre (au-delà de `zernike_order`),
  traité comme un terme **mesuré et figé** plutôt qu'estimé, ou par son
  effet statistique $\exp[-\tfrac12 D_\phi(\lambda f)]$ ($D_\phi$ = fonction
  de structure du front d'onde) si seule sa PSD est connue ;
- $\text{OTF}_{\text{det}} = \text{sinc}(\pi p f_x)\,\text{sinc}(\pi p f_y) \cdot \text{OTF}_{\text{emp}}$
  — MTF pixel (pas $p$) éventuellement complétée d'une MTF empirique
  mesurée en laboratoire ;
- $\text{OTF}_{\text{jitter},k} = \exp(-2\pi^2\sigma_k^2 f^2)$ — filée
  gaussienne isotrope de RMS $\sigma_k$, mesurée ou bornée par image ;
- $\text{OTF}_{\text{poly},k}(\mathbf f) = \dfrac{\int S(\lambda)\,\text{OTF}_{\text{opt},k}(\lambda f/\lambda_0;\lambda)\,d\lambda}{\int S(\lambda)\,d\lambda}$
  — intégration sur le spectre du filtre $S(\lambda)$ (5–9 longueurs
  d'onde suffisent en pratique ; même $\phi_{\text{HO}}$, phase $\propto 1/\lambda$).

**Ce qui change concrètement pour passer du monochromatique actuel à ce
terme $\text{OTF}_{\text{poly}}$.** Le modèle actuel (`optics.psf_from_phase`)
suppose une seule longueur d'onde $\lambda_0$ pour tout le calcul : les
coefficients de Zernike sont convertis une fois en radians,
$\varphi = 2\pi W / \lambda_0$ (`eoqual.core.optics.wavefront.wavefront_to_phase`),
puis une seule FFT donne la PSF.
L'intégration polychromatique demanderait, à chaque évaluation du modèle
direct (donc à *chaque itération du solveur* pour `"optimization"`/
`"phase_diversity"`) :

1. Reconvertir la **même** carte de phase (en mètres d'OPD, indépendante
   de $\lambda$) en radians pour *chaque* $\lambda_i$ du sous-échantillonnage
   spectral (`phase_rad_i = opd_m * 2π / λ_i`, phase $\propto 1/\lambda$) ;
2. Calculer la PSF pour chaque $\lambda_i$ — mais **pas** par un simple
   `psf_from_phase` sur la même grille : la taille de la tache de
   diffraction (en pixels) dépend de $\lambda$, donc chaque PSF
   monochromatique doit être calculée sur une grille rééchantillonnée
   avant de revenir sur la grille commune, exactement la technique déjà
   implémentée dans
   [`simulation/star_profiles.py`](https://github.com/EOQual/eoqual-phaseretrieval/blob/main/src/eoqual/phaseretrieval/simulation/star_profiles.py)
   (`psf_from_pupil_field_wavelength_scaled`, utilisée pour le simulateur
   Bayer multi-bande) — à réutiliser telle quelle plutôt qu'à réécrire ;
3. Sommer les PSF pondérées par $S(\lambda_i)$ et normaliser.

**Coût** : $N_\lambda$ FFT (+ un ré-échantillonnage) au lieu d'une seule
par évaluation du modèle — pour `"optimization"`/`"phase_diversity"`, qui
évaluent le modèle à chaque itération du solveur (`least_squares`, souvent
des dizaines à quelques centaines d'évaluations), un facteur $N_\lambda$
(5–9 dans la pratique citée en [§8.3](observation-terre.md#83-la-piste-poisson--maximum-de-vraisemblance-atelle-été-testée-)) sur le temps de calcul total.
Gerchberg-Saxton n'a pas d'équivalent naturel : son itération alterne des
contraintes d'amplitude *exactes* dans les deux plans, ce qui ne se
généralise pas directement à une somme incohérente sur plusieurs
longueurs d'onde ; l'extension polychromatique concerne donc surtout les
deux méthodes basées optimisation. Un $S(\lambda)$ mal connu ou approximé
introduit en outre une erreur de modèle difficile à distinguer, en
pratique, du WFE haut ordre ou du détecteur (voir §11.2 juste après).

### 11.2 Le problème d'identifiabilité

Point le plus important, à retenir avant d'implémenter quoi que ce soit de
cette liste : **détecteur, WFE haut ordre, filée et polychromatisme
produisent la même signature globale** — une perte de MTF aux hautes
fréquences. On ne peut pas tous les estimer simultanément avec le seul
Zernike bas ordre ; il faut en **figer** certains (mesurés indépendamment)
pour que l'estimation reste bien conditionnée. Dans les chaînes
« instrument-grade » (AO, spatial, solaire), la diversité de phase
n'estime que le bas ordre ; le reste est mesuré à part ou traité comme un
bruit multiplicatif fixé — l'objectif n'est pas de tout reconstruire, mais
de ne pas biaiser $Z_4, Z_5, Z_6$.

### 11.3 Statut

Deux cas bien différents selon ce dont on dispose réellement sur le WFE
haut ordre (HO) — seul le premier est implémenté à ce stade :

- **Carte de phase HO connue** (mesurée indépendamment — interférogramme,
  as-built optique, calibration sol) : **implémenté**, via
  `known_ho_wfe_nm` (une carte de WFE `[nm]`, même forme que le masque)
  sur `OpticalConfig`/`PhaseDiversityConfig`, ou `psf_to_wfe(...,
  known_ho_wfe_path=...)`/`--known_ho_wfe` en CLI (chemin vers une image,
  chargée comme la PSF/le masque). L'intégration est **directe et
  déterministe**, sans passer par l'OTF : la carte connue s'ajoute
  simplement, point à point en radians (conversion via
  `optics.wfe_map_to_phase`), à la phase bas ordre *avant* le calcul de la
  PSF — exactement le même principe que
  `backends.phase_diversity.diversity_phase`, qui ajoute déjà un terme de
  phase connu (le défocus de diversité) sans le faire dépendre du
  solveur :

  ```python
  phase_low_order = phase_from_coefficients(coeffs_rad, basis, mask)  # paramètres libres
  phase_total = phase_low_order + wfe_map_to_phase(known_ho_wfe_nm, wavelength, mask)  # terme fixe
  model_psf = psf_from_phase(phase_total, mask)
  ```

  Pour `"phase_diversity"`, la carte HO est ajoutée dans **les deux**
  canaux (focus et défocus) : c'est une contribution statique de
  l'optique, présente indépendamment du terme de diversité lui-même.
  Dans les deux méthodes, seuls les bas ordres restent des paramètres
  libres — c'est précisément ce qui limite le biais évoqué en §11.2
  (« ne pas biaiser $Z_4, Z_5, Z_6$ »), vérifié empiriquement
  (`tests/test_known_ho_wfe.py`) : sans la carte HO, un mode $Z_{21}$
  connu de 40 nm biaise $Z_4$ de plus de 20 nm (55 nm de vérité mesuré à
  ~26–48 nm selon la méthode) ; avec la carte fournie, la vérité est
  recouvrée exactement (coût du solveur ≈ 0). Non branché pour
  `"gerchberg_saxton"` (avertissement, valeur ignorée) : l'algorithme ne
  paramètre pas sa phase par une base modale — il faudrait plutôt
  soustraire l'effet de la carte HO connue de l'amplitude mesurée avant
  la boucle GS, une transformation plus invasive, non implémentée ici.
  Le module de simulation (`simulate_psf_from_zernike`,
  `PhaseDiversitySimulationConfig`) accepte le même paramètre pour générer
  des cas de test réalistes.
- **Seule la statistique (PSD) du HO est connue**, pas sa carte exacte
  (cas le plus courant en pratique — turbulence résiduelle, tolérances de
  fabrication non mesurées individuellement) : **non implémenté**. C'est
  le cas visé par la formule
  $\text{OTF}_{\text{HO}}\approx\exp[-\tfrac12 D_\phi(\lambda f)]$
  de §11.1. Ici, pas de carte à ajouter en phase : il faudrait multiplier,
  point à point en fréquence, l'OTF optique déjà calculée par
  `optics.psf_from_phase` (en passant par sa transformée de Fourier) par
  ce terme statistique, avant de revenir en PSF par FFT inverse — sans
  toucher au reste du modèle d'optimisation ([§6.3](implementation.md#63-détail-par-méthode)). Cette approche est
  plus approximative (un effet *moyen*, pas la vraie carte) mais
  s'appliquerait quand la carte exacte ci-dessus n'est pas disponible.

### 11.4 Modèle d'instrument de l'ajustement direct

**Implémenté** pour les méthodes `"optimization"` (`OpticalConfig`) et
`"phase_diversity"` (`PhaseDiversityConfig`, mêmes réglages) : une PSF
donnée sur la grille du détecteur est ajustée par la chaîne

1. PSF optique de Fraunhofer sur une grille fine `N × N`, `detector_oversample`
   (`o`, impair) fois plus fine que le détecteur ;
2. flou hors optique en Fourier, sur toute la grille fine :
   $\text{OTF}_{\text{jitter}}\cdot\text{OTF}_{\text{diffusion}}\cdot\text{OTF}_{\text{filé}}$
   (`eoqual.core.optics.mtf.nonoptical_otf`, noyau partagé avec
   eoqual-deconvolution) ;
3. valeurs négatives mises à 0, recadrage sur le champ du détecteur
   (`n × n`, la PSF mesurée), intégration sur le pixel et décimation :
   somme des blocs `o × o`, le pixel central `n // 2` contenant le
   centre de la PSF fine. Le repliement est donc compris.

(`optics.detector_psf`.) Le masque est donné sur la grille fine, d'au
moins `n · o` pixels de côté ; avec une pupille de `D` pixels,
`N / D = Q · o`. Une grille plus grande que le champ évite que les ailes
de la PSF se replient sur lui par périodicité et échantillonne mieux la
pupille.

**Paramètres hors optique.** `jitter_px`, `smear_px` (et `smear_angle`),
`diffusion_px` [pixels du détecteur] sont fixés, ou ajustés avec les
coefficients s'ils sont nommés dans `fit_nonoptical`, entre les bornes
`nonoptical_bounds` (défaut `(0, 2)`). Gigue et diffusion ont la même
FTO gaussienne : en ajuster une seule (§11.2). Les valeurs finales sont
dans `diagnostics["nonoptical"]`.

**Accord avec eoqual-deconvolution.** À géométrie égale (même pupille
anti-crénelée centrée en `N // 2`, `D` pair), la PSF du modèle est celle
d'`eoqual.deconvolution.psf.optical_psf` à 3e-16 près, avec ou sans
aberrations et gigue (pupille de 32 à 96 pixels, Q = 1, `o = 3`, PSF
21 × 21).

**Précision.** PSF du détecteur 21 × 21 à Q = 1, `o = 3`, obturation 0,3,
calculée par eoqual-deconvolution ; 20 tirages de la loi Z4–Z15 de son
`InstrumentPSFSampler` (Z4 dans [0 ; 0,25] onde, Z5 à Z15 dans ±0,05,
nuisance Z16 à Z36 dans ±0,01), gigue tirée dans [0 ; 0,8] px ; Z4 à Z15
ajustés, pupille de 48 pixels, 9 départs (Z4 à 0,1, 0,05 puis 0,2 onde,
autres modes tirés, écart-type 0,03 onde), meilleur coût gardé ; erreur
RMS par mode, au signe des modes pairs près :

| modèle | moyenne sur les modes | pire mode | erreur maximale | gigue |
|---|---|---|---|---|
| instrument, gigue ajustée, sans nuisance | < 1e-4 onde | < 1e-4 | < 1e-3 | < 1e-3 px |
| instrument, gigue ajustée, avec nuisance | 0,0042 onde | 0,0066 (Z4) | 0,018 | 0,019 px |
| diffraction seule (grille du détecteur, Q = 1) | 0,046 onde | 0,119 (Z6) | 0,205 | non modélisée |

Le modèle de diffraction seule attribue au front d'onde l'intégration sur
le pixel, la gigue et le repliement. Avec le modèle d'instrument, l'erreur
restante vient des modes de nuisance absents de l'ajustement. Un départ
unique depuis Z4 peut s'arrêter dans un minimum local (erreur jusqu'à
0,05 onde sur ces tirages sans nuisance, avec 3 départs sur Z4 seul) :
plusieurs départs, dont des valeurs non nulles sur les autres modes,
sont recommandés.

**Diversité de phase.** Avec `PhaseDiversityConfig`, les deux PSF
(focalisée, et défocalisée de `defocus` connu) passent par la même chaîne,
avec le même flou hors optique. Une PSF seule ne fixe pas le signe des
modes pairs ; la seconde le fixe, y compris à Q = 1. Mêmes tirages, PSF et
pupille que ci-dessus, diversité de 0,25 onde sur Z4, gigue ajustée,
nuisance comprise ; une PSF : 9 départs, comme ci-dessus ; deux PSF : un
seul départ (coefficients nuls), `loss="linear"`,
`poisson_weighting=False` ; bruit de photons de Poisson sur chaque PSF
(nombre de photons par PSF) ; erreur RMS par mode, en onde :

| photons | une PSF, au signe près | une PSF, signe non corrigé | deux PSF | gigue, deux PSF |
|---|---|---|---|---|
| sans bruit | 0,0042 | 0,0042 | 0,0025 | 0,025 px |
| 10⁵ | 0,0043 | 0,0122 (Z4 : 0,067) | 0,0025 | 0,024 px |
| 10⁴ | 0,0054 | 0,0165 (Z4 : 0,079) | 0,0030 | 0,023 px |

Avec une PSF, le départ sur Z4 positif choisit le bon signe sans bruit
sur ces tirages (Z4 vrai positif), mais plus avec du bruit : jusqu'à
0,3 onde d'erreur sur Z4. Avec deux PSF, le signe est toujours le bon et
l'erreur baisse aussi au signe près (0,0042 → 0,0025 onde sans bruit).
Sur un capteur d'observation, la seconde PSF peut venir d'un autre point
du champ, si la défocalisation relative (courbure de champ) est connue et
le reste du front d'onde commun.

**Limites.** Méthodes `"optimization"` et `"phase_diversity"` (pas
`"gerchberg_saxton"`) ; monochromatique ; avec `"optimization"`, bruit
non pondéré (résidus en amplitude, comme le reste de la méthode). Les
pixels de valeur nulle d'une PSF bruitée rendent la pondération de
Poisson de `"phase_diversity"` (`poisson_weighting=True`, écart-type
estimé sur la mesure) inutilisable (5 tirages à 10⁴ photons : 0,058 onde
d'erreur moyenne, contre 0,0027 sans bruit) : prendre
`poisson_weighting=False` (résidus en racine carrée).
