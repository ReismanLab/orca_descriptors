# Descriptors provided

Every column the two engines can write, with its spec family and its status. How the columns are produced
and aggregated is in [descriptor_pipeline.md](descriptor_pipeline.md).

Notation: `X` is an atom label from the spec, `Y` a %Vbur radius (default 2.0 to 5.0 Å in 0.5 steps),
`R` an NBO rank token relative to the highest occupied NBO (`homo`, `hm1`, `hm2`, ... below it, `lp1`,
`lp2`, ... above it; kept for the ranks in `homo_lumo_rank_range`). Every per-conformer descriptor
below appears four times in the aggregated CSV (`_min`, `_max`, `_lowE`, `_boltz`).

Site labels can carry geometry, not only identity: with the spec's `trans` block `H1` is the
hydride trans to `N2` and `H2` the one trans to `N1`, and with `hemisphere` `N2` is the bulkier
donor. Those meanings hold for the shape the `geometry` block declares (e.g. square planar,
`tau4 <= 0.3`); conformers outside it are `geometry_rejected` and their columns below are left
empty. See [descriptor_pipeline.md](descriptor_pipeline.md#geometry-gate-the-geometry-block).

:white_check_mark: implemented and covered by the regression tests. :hourglass: implemented, not
enabled in the shipped specs. :x: not implemented yet.

## ORCA descriptors

**Fragment specific geometric descriptors** (morfeus on `optimization.xyz`, `descriptors.orca.xyz`)

- %Vbur (Bondi radii × 1.17, H included, sphere radius `Y`): `%Vbur_atom_X_radius_Y` :white_check_mark:
- Atomic SASA: `SASA_X` :white_check_mark:
- Pyramidalization P and P angle: `Pyr_X`, `Pyr_angle_X` :white_check_mark:
- Sterimol (morfeus, CRC van der Waals radii; L axis from first to second label): `Sterimol_X_X_L`, `Sterimol_X_X_Bmin`, `Sterimol_X_X_Bmax` :white_check_mark: / B1 and B5 do not match DescriPyTor `B1_X-X`, `B5_X-X` (different radii and slicing)
- Bond length: `Bond_X_X` :white_check_mark: / matches DescriPyTor `dist_X-X`
- Angle: `Angle_X_X_X` :white_check_mark: / matches DescriPyTor `angle_X-X-X`
- Dihedral: `Dihed_X_X_X_X` :white_check_mark:
- Handed dihedral (`handed_dihedrals: [{atoms: [a, b, c, d], chirality: [center, p, q, r]}]`): `Dihed_X_X_X_X_handed` = the dihedral times `Handedness_X_X_X_X`, the sign of (p-center).((q-center)x(r-center)), NaN at a planar center. Use it when the dihedral runs through a stereocentre and the ensembles are not all the same enantiomer (an achiral SMILES embedded at random): the raw sign then means opposite things in different molecules. The reference hand is set by the three neighbours named, not by CIP R/S :white_check_mark:
- %Vbur quadrants and octants (`quadrants: [[metal, z1, z2, xz_plane, ...]]`): `%Vbur_X_X_X_X_quadrant_+,+`, ..., `%Vbur_X_X_X_X_octant_+,+,+`, ... :hourglass:
- Bite angle (morfeus `BiteAngle`, method present, not wired to the spec) :x: not implemented yet

**Molecular geometric descriptors**

- SASA and SASA volume: `SASA`, `SASA_Volume` :white_check_mark:

**Charges** (`singlepoint.property.json`, `descriptors.orca.charges`)

- Mulliken: `mulliken_X` :white_check_mark:
- Loewdin: `loewdin_X` :white_check_mark:
- CHELPG: `chelpG_X` :white_check_mark:
- Hirshfeld: `hirshfeld_X` :white_check_mark:
- CM5: `cm5_X` :x: not implemented yet (the current column is a stub equal to `hirshfeld_X`)
- NBO / NPA charge: `npa_X_charge` :white_check_mark: / matches DescriPyTor `charge_NBO_X`

**Orbital analysis** (NBO 7 block of `calcParam.out`, `descriptors.orca.nbo`)

Open-shell (UHF/UKS) NBO blocks hold two complete analyses, one per spin, and NBO 7 only prints the closing `$CHOOSE` after the beta set. `NBOProps` reads a single spin set per block so every NBO number occurs once: `spin: alpha` (default, the set the parsers always returned), `spin: beta`, or `spin: both` (alpha rows then beta rows, each tagged with a `spin` key; duplicate NBO numbers then get `_2` column suffixes). Closed-shell blocks ignore the option. NPA charges and NAO occupancies always come from the spin-summed tables. `nbo_block_index` selects which NBO block of the output file is read (default 0, the first).

- NPA populations: `npa_X_core`, `npa_X_valence`, `npa_X_rydberg`, `npa_X_total`, `npa_totals_*` :white_check_mark:
- Natural atomic orbital occupancies: `nao_X_Cor-1s_occupancy`, `nao_X_Val-2p_occupancy`, `nao_X_Ryd-3d_occupancy`, ... (`_2`, `_3` suffixes for degenerate sets) :white_check_mark:
The bullets below with an `R` token are the `naming: rank` columns (the default, kept so existing
libraries reproduce). `naming: chemical` replaces them with the block that follows them.

- Natural bond orbitals on labelled atoms: `nbo_R_X_X_type`, `nbo_R_X_X_bond_index`, `nbo_R_X_X_occupancy`, `nbo_R_X_X_energy` (lone pairs: `nbo_R_X_*`) :white_check_mark:
- Bond orbital composition: `bond_orbital_details_R_X_X_{bond_type,bond_index,occupancy}`, `bond_orbital_details_R_X_X_contrib_k_X_{percentage,coefficient,s_percent,p_power,p_percent}` :white_check_mark:
- NHO directionality: `nho_directionality_R_X_X_{line_theta,line_phi,hybrid_theta,hybrid_phi,deviation}` :white_check_mark: (φ/θ dropped by the optional filter)
- Second-order perturbation E(2) between labelled orbitals: `second_order_R_<donor>_to_R_<acceptor>_{donor_type,donor_index,acceptor_type,acceptor_index,e2_energy,energy_diff,fock_element}` :white_check_mark: (NBO 7 numbered rows and the legacy `->` layout; only rows whose donor and acceptor atoms are all labelled are kept; both `R` tokens are subject to `homo_lumo_rank_range`, so widen or disable it to keep these columns)

**NBOs named by what they are** (`naming: chemical`, `desc_utils/nbo_keys.py`) :white_check_mark:

A rank names a position in NBO's list, not an orbital: NBO numbers are not in energy order, the
reference NBO can be an antibond (an aromatic π* at 0.3–0.4 e in every BnCl conformer), and the
numbering changes between NBO versions. On BnCl the C1–Cl σ* is anything from `hm24` to `lp4` and
`homo_lumo_rank_range: [1..5]` keeps it in 47 of 279 conformers. A chemical key is the same in every
molecule: `nbo_<TYPE>[_<class>]_<atoms>[_any][_alpha|_beta]_<field>`.

- `TYPE`: `CR`, `LP`, `LV`, `BD`, `BDstar`, `3C`... (Rydberg orbitals dropped).
- `class`: two-centre `sigma` / `pi` (`pi` when every centre's hybrid is under 2 % s); lone pair or
  vacancy `sp` / `p` (`p` when p% − s% > 80, the rule of SIMG, Boiko et al., *Nat. Mach. Intell.*
  **2025**, [10.1038/s42256-025-01031-9](https://doi.org/10.1038/s42256-025-01031-9)) or `d` (≥ 50 %
  d), refined to `dz2`, `dxz`, `dyz`, `dx2y2`, `dxy` (≥ 60 % of the d part) when `frame` is set; cores
  have none.
- `atoms`: spec labels in spec order (`Cl_C1` whatever order NBO printed them in). Labels are
  positions, so a ring atom is the same key whether it is C or N.
- `_any`: every π NBO is also keyed per labelled atom with any partner (`BD_pi_A1_any`), which
  survives NBO choosing a different Kekulé structure in different molecules.
- A BD (BD*) with ≥ 90 % on one labelled atom is keyed as that atom's `LP` (`LV`) with
  `_from_bond` = how many: NBO turns a bond polarised beyond ~95 % into LP + LV, so a metal–ligand
  bond can be either from one complex to the next.
- Open-shell blocks key the alpha and beta sets separately: their Lewis structures can differ.

Fields: `_n` (NBOs sharing the key: the two p lone pairs of Cl, the cores of Cl...),
`_energy_{mean,min,max}` (Eh), `_occupancy_{mean,min,max}` (min/max/mean over equivalent orbitals as
in kraken, Gensch et al., *JACS* **2022**, [10.1021/jacs.1c09718](https://doi.org/10.1021/jacs.1c09718),
and Dotson et al., *JACS* **2023**, [10.1021/jacs.2c08513](https://doi.org/10.1021/jacs.2c08513)),
`_pol_X` (% of the NBO on X, two-centre), `_s_X`, `_p_X`, `_d_X` (hybrid character on X, %), and with
`frame: [M, A, B]` the d character of M's hybrid in that frame, `_dz2_M` ... `_dxy_M` (fractions; x
from M towards A, y towards B in their plane, z perpendicular, so the axes follow the labels and not
the input orientation). E(2) is summed per key pair: `nbo_e2_<donor key>_to_<acceptor key>` (kcal/mol).
NBO prints a pair only from 0.50 kcal/mol (closed shell; 0.25 per spin open shell), so a pair missing
from a conformer that has both orbitals is set to 0; it stays NaN only when one of the orbitals does not
exist there.

NLMOs (`nlmo_basename: <stem>`, chemical only) are read from `<conf>/<stem>.out`, an NBO rerun with
`$NBO NLMO $END` from the singlepoint orbitals (recipe in `configs/orca_library_example.yaml`). Each
NLMO is keyed through its parent NBO in that run (the parent's type is checked), and per key adds
`_nlmo_parent` (% of the NLMO that is the parent NBO; 100 = fully localized) and `_nlmo_on_<label>`
(% on each labelled atom outside the key, 0 when NBO prints nothing there). On LNiH2_library_002 the
N lone pairs are 89–90 % parent, with 4.5–4.7 % on Ni and 2.8 % on the trans hydride. A conformer
without the file gets `nbo_nlmo_error` and NaN in these columns.
Raw coefficients on px/py/pz or on basis functions are not reported: they depend on the input axes or
the basis set.

On LNiH2_library_002 (`frame: [Ni, N1, N2]`) the four Ni lone pairs come out as `LP_dz2_Ni`
(97 % dz²), `LP_dxy_Ni`, `LP_dyz_Ni`, `LP_dxz_Ni`; Ni–H is `BD_sigma_Ni_H1` with 97 % dx²−y² on Ni,
and `nbo_e2_LP_sp_N1_to_BDstar_sigma_Ni_H2` (53 kcal/mol) is the trans influence. The lone-pair
classes need the one-centre hybrids that `desc_utils.condense` records since this change: an older
condensed file is read from the ORCA output beside it, else re-run
`python -m desc_utils.condense --root <library_dir> --overwrite` on the cluster.

Every chemically named extraction also writes `<conf>/nbo_keys.json`: for each column stem
(`LP_p_Cl`, `BD_pi_Ca_Cipso_alpha`...) the NBO numbers, spin, energy and occupancy of the NBOs it
summarises, with the atom map it was resolved against. A viewer (the modelling app) uses it to draw the
NBO behind a column without re-deriving the naming.

#### p orbitals in a neighbour frame (`nbo.p_frames`, either naming)

NBO labels an atom's p NAOs along the input axes, so `nao_X_Val-2p` (px), `_2` (py) and `_3` (pz) are
different directions in every conformer. `p_frames: [{centre: Ca, plane: [Ha, Calk, Cipso], y_atom: Cipso}]`
re-expresses each p shell of the centre in a frame: x normal to the plane of the three `plane` atoms,
y from the centre towards `y_atom` projected into that plane, z = x × y. Columns
`nao_<centre>_<Type>-<n>p<x|y|z>_frame_occupancy` (alpha + beta) and, open shell, `..._frame_spin`
(alpha − beta). For a planar radical, `nao_Ca_Val-2px_frame_spin` is the spin in the p orbital
perpendicular to its three neighbours.

The off-diagonal px/py/pz elements are needed (occupancy along u is u·P·u), and the NAO occupancy table
does not print them. Rerun NBO on the converged singlepoint orbitals with no new SCF:

```
! <singlepoint method, basis and solvent> NBO MORead NoIter
%moinp "singlepoint_in.gbw"          # a copy of singlepoint.gbw
%nbo NBOKEYLIST = "$NBO DMNAO $END" end
* xyzfile <charge> <multiplicity> optimization.xyz
```

`python -m desc_utils.nao_frame dmnao.out` keeps the p blocks per spin, and the geometry they belong
to, in `<conf>/nao_pblocks.json`. A conformer without it gets `nbo_pframe_error`.

Checked on a benzylic radical (B3LYP-D4/def2-TZVP(-f), CPCM(THF)), against a full SCF + NBO on the
geometry rotated so the normal is x:
- **perpendicular 2p from the projection:** 0.92826 occupancy, +0.61345 spin;
- **2px NAO of the rotated run:** 0.92819 occupancy, +0.61349 spin.

These agree to the four decimals DMNAO prints. About 40 s to 2 min per conformer on 4 cores.

#### Shipping orbitals (`desc_utils.orbital_subset`)

`python -m desc_utils.orbital_subset <conf> ...` cuts `singlepoint.json` (`jsongbwfile true`) and
`singlepoint_nbo.json` (`cp singlepoint.nbo singlepoint_nbo.gbw && orca_2json singlepoint_nbo.gbw`) in
place to what a viewer draws:
- **MOs:** from 10 below the HOMO to 10 above the LUMO, per spin;
- **NBOs:** every NBO named in `nbo_keys.json`, ±1.

Each kept orbital records its position in the full list (`Index`, with `Subset: true`).
Coefficients are rounded to 6 significant figures. On nih2 wB97M-V/def2-TZVP (736 functions) the files
go from ~19 MB to ~0.4 MB each per conformer, and the cubes the modelling app draws are unchanged.

- HOMO and LUMO energies (eV, from the singlepoint MOs): `HOMO_energy`, `LUMO_energy` :white_check_mark:
- Other frontier orbital descriptors (gap, orbital coefficients) :x: not implemented yet

**Redox and conceptual DFT** (vertical `oxidation` / `reduction` steps, `descriptors.orca.redox`)

- Vertical ionization potential and electron affinity (Hartree): `Vertical_Ionization_Potential`, `Vertical_Electron_Affinity` :white_check_mark: (computed as `E(cation) − E(neutral)` and `E(neutral) − E(anion)`, positive for bound electrons)
- Hardness, electronegativity, electrophilicity: `Hardness`, `Electronegativity`, `Electrophilicity` :white_check_mark:

**Condensed Fukui functions** (`Z` = charge scheme listed in `redox.prefixes`: `nbo_charge`, `cm5`, `mulliken`, `loewdin`, `chelpG`, `hirshfeld`)

- `fplus_Z_X`, `fminus_Z_X`, `fzero_Z_X` :white_check_mark: (`Z = cm5` inherits the CM5 stub above)

**NMR** (`nmr.property.json`, GIAO)

- Isotropic shielding: `siso_X` :white_check_mark:
- Anisotropic shielding: `saniso_X` :white_check_mark: (dropped by the optional filter)

**Molecular descriptors**

- SCF energy of the singlepoint (Hartree): `SCF_energy` :white_check_mark: (aggregation weight, not a descriptor)
- Enthalpy, Gibbs free energy: `Enthalpy`, `GibbsFreeEnergy` :x: not implemented yet (read from `singlepoint.property.json`, which has no thermochemistry; needs `frequency.property.json`)
- Polarizability, molecular and atomic dipoles from `%elprop` :x: not implemented yet (computed by ORCA, not extracted)
- Level of theory (`opt_method`, `svp_theory`) :x: not implemented yet (reader exists, not wired to the spec)

## DescriPyTor descriptors

Computed by DescriPyTor `Molecules` from the per-conformer `orca_condensed.json` (`descriptors.descripytor`).
Each key takes a list of label tuples; the shipped LNiH2 spec uses the same bonds and angles as the
ORCA families.

**Fragment specific geometric descriptors**

- Sterimol (CPK radii, whole complex, metal connectivity from Alvarez covalent radii): `L_X-X`, `B1_X-X`, `B5_X-X`, `loc_B5_X-X`, `B1-B5_angle_X-X` :white_check_mark: / `L` almost matches morfeus `Sterimol_X_X_L`; `B1`, `B5` do not
- Bond length: `dist_X-X` :white_check_mark: / matches `Bond_X_X`
- Angle: `angle_X-X-X` :white_check_mark: / matches `Angle_X_X_X`
- Cube Sterimol (from a density `.cube` file) :x: not implemented yet
- Buried volume, cone angle, dispersion from DescriPyTor's morfeus suite :x: not implemented yet (covered by the ORCA side)

**Charges**

- NBO charge: `charge_NBO_X` :white_check_mark: / matches `npa_X_charge`
- NBO charge difference: `charge_NBO_diff_X-X` :white_check_mark:
- Hirshfeld / CM5 charges through DescriPyTor :x: not implemented yet (the pseudo-Gaussian log does not carry them; use the ORCA side)

**Vibrations** (frequencies and normal modes of the `frequency` step)

- Stretching mode of a bond, within `[stretch_threshold, upper_stretch_threshold]` cm⁻¹: `vib_freq_X-X`, `vib_amp_X-X` :white_check_mark:
- Bending mode of two atoms sharing a centre, above `bend_threshold` cm⁻¹: `vib_freq_bend_X-X`, `vib_amp_bend_X-X` :white_check_mark:
- Ring vibrations (`cross` / `para`) :x: not implemented yet

**Dipole** (frame defined by `[origin, y-axis atom, xy-plane atom]`)

- Norm: `dipole` (one triple) or `dipole_X-X-X` (several) :white_check_mark:
- Components in the transformed frame: `dipole_x_X-X-X`, `dipole_y_X-X-X`, `dipole_z_X-X-X` :white_check_mark:

Polarizability and IR intensities are stored in `orca_condensed.json` but no DescriPyTor family
consumes them. Enthalpy and Gibbs free energy :x: not implemented yet (they live in
`frequency.property.json`, which neither the readers nor the condenser open for thermochemistry).

## References

Software

- **ORCA 6.1.** Neese, F. *WIREs Comput. Mol. Sci.* **2012**, *2*, 73, [10.1002/wcms.81](https://doi.org/10.1002/wcms.81); Neese, F. *WIREs Comput. Mol. Sci.* **2022**, *12*, e1606, [10.1002/wcms.1606](https://doi.org/10.1002/wcms.1606).
- **GOAT** conformer search. Zivkovic, A.; de Souza, B.; Neese, F.; Bistoni, G. *Angew. Chem. Int. Ed.* **2025**, e202418338, [10.1002/anie.202418338](https://doi.org/10.1002/anie.202418338).
- **NBO 7.** Glendening, E. D.; Landis, C. R.; Weinhold, F. *J. Comput. Chem.* **2019**, *40*, 2234, [10.1002/jcc.25873](https://doi.org/10.1002/jcc.25873).
- **DescriPyTor.** Milo group, [github.com/Milo-group/DescriPyTor](https://github.com/Milo-group/DescriPyTor), modelled after *MoleculaR* ([barkais.github.io](https://barkais.github.io/)).
- **morfeus.** Jorner, K. et al., [github.com/digital-chemistry-laboratory/morfeus](https://github.com/digital-chemistry-laboratory/morfeus) (Sterimol, buried volume, SASA, pyramidalization).
- **DBSTEP.** Luchini, G.; Paton, R. S., [github.com/patonlab/DBSTEP](https://github.com/patonlab/DBSTEP) (Sterimol scans).
- **RDKit**, [rdkit.org](https://www.rdkit.org); **Open Babel.** O'Boyle, N. M. et al. *J. Cheminf.* **2011**, *3*, 33, [10.1186/1758-2946-3-33](https://doi.org/10.1186/1758-2946-3-33).
- Descriptor selection strategy after the Sigman group's [Get_Properties](https://github.com/SigmanGroup/Get_Properties).

Descriptor definitions

- **Sterimol.** Verloop, A. In *Drug Design*; Ariëns, E. J., Ed.; Academic Press, 1976; Vol. III. Conformer-dependent Sterimol: Brethomé, A. V.; Hadlington, T. J.; Paton, R. S. *ACS Catal.* **2019**, *9*, 2313, [10.1021/acscatal.8b04043](https://doi.org/10.1021/acscatal.8b04043).
- **Buried volume, quadrants, octants.** Falivene, L.; Cao, Z.; Petta, A.; Serra, L.; Poater, A.; Oliva, R.; Scarano, V.; Cavallo, L. *Nat. Chem.* **2019**, *11*, 872, [10.1038/s41557-019-0319-5](https://doi.org/10.1038/s41557-019-0319-5).
- **Pyramidalization.** P: Radhakrishnan, T. P.; Agranat, I. *Struct. Chem.* **1991**, *2*, 107; P angle: Gavrish, S. P. *J. Comput. Chem.* **2012**, *33*, 2173, [10.1002/jcc.23051](https://doi.org/10.1002/jcc.23051).
- **SASA.** Shrake, A.; Rupley, J. A. *J. Mol. Biol.* **1973**, *79*, 351, [10.1016/0022-2836(73)90011-9](https://doi.org/10.1016/0022-2836(73)90011-9).
- **Covalent radii** (metal connectivity in DescriPyTor). Cordero, B. et al. *Dalton Trans.* **2008**, 2832, [10.1039/b801115j](https://doi.org/10.1039/b801115j).
- **Hirshfeld charges.** Hirshfeld, F. L. *Theor. Chim. Acta* **1977**, *44*, 129, [10.1007/BF00549096](https://doi.org/10.1007/BF00549096).
- **CHELPG.** Breneman, C. M.; Wiberg, K. B. *J. Comput. Chem.* **1990**, *11*, 361, [10.1002/jcc.540110311](https://doi.org/10.1002/jcc.540110311).
- **CM5** (target of the not-yet-implemented column). Marenich, A. V.; Jerome, S. V.; Cramer, C. J.; Truhlar, D. G. *J. Chem. Theory Comput.* **2012**, *8*, 527, [10.1021/ct200866d](https://doi.org/10.1021/ct200866d).
- **NPA / NBO.** Reed, A. E.; Weinstock, R. B.; Weinhold, F. *J. Chem. Phys.* **1985**, *83*, 735, [10.1063/1.449486](https://doi.org/10.1063/1.449486); Reed, A. E.; Curtiss, L. A.; Weinhold, F. *Chem. Rev.* **1988**, *88*, 899, [10.1021/cr00088a005](https://doi.org/10.1021/cr00088a005).
- **Fukui functions.** Parr, R. G.; Yang, W. *J. Am. Chem. Soc.* **1984**, *106*, 4049, [10.1021/ja00326a036](https://doi.org/10.1021/ja00326a036); condensed form: Yang, W.; Mortier, W. J. *J. Am. Chem. Soc.* **1986**, *108*, 5708, [10.1021/ja00279a008](https://doi.org/10.1021/ja00279a008).
- **Hardness, electronegativity, electrophilicity.** Parr, R. G.; Pearson, R. G. *J. Am. Chem. Soc.* **1983**, *105*, 7512, [10.1021/ja00364a005](https://doi.org/10.1021/ja00364a005); Parr, R. G.; Szentpály, L. v.; Liu, S. *J. Am. Chem. Soc.* **1999**, *121*, 1922, [10.1021/ja983494x](https://doi.org/10.1021/ja983494x).
