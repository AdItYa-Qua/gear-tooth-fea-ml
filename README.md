# Gear-tooth FEA + ML surrogate + planetary optimisation

**Finite-element analysis of generated gear teeth, a Gaussian-process surrogate trained on 416 FE runs, and an NSGA-II optimisation of the planetary stage. The optimisation runs on the surrogate, and the winning designs are re-verified with full FE.**

Built on the gear stage of the [**compact QDD actuator (5010 stator + 6:1 planetary)**](https://github.com/AdItYa-Qua/qdd-actuator-5010motor): sun 15T, 3 × planet 30T and ring 75T at module 0.6. This repository asks how good that hand design really is, using computational mechanics and machine learning.

<p align="center"><img src="figures/fig1_sun_tooth_fe.png" width="820" alt="Generated sun tooth, mesh and root stress"></p>

## Results at a glance

| Question | Answer |
| --- | --- |
| How accurate is the FE model? | Converged to < 0.5 % (mesh study). For ordinary gears it sits on average 7 % (2–12 %) below ISO 6336-3 method B, so the standard is conservative there. |
| Where is ISO 6336 unsafe? | For undercut teeth (few teeth and negative profile shift), FE gives up to **10 % more** root stress than ISO. |
| How good is the surrogate? | Gaussian process with the physics built in: **0.13 % mean error, 0.64 % worst** on 84 unseen FE runs, about 40,000× faster than one FE solve. |
| What does this change for the actuator? | The Lewis factors in the hand calculation under-estimated root stress. The planet bending safety factor drops from **3.8 to 2.5** and the sun from 4.3 to 3.9. Contact stress (SF 1.78) still governs, so the design remains safe. |
| Is the hand design any good? | It sits **within 1–4 % of the optimal front**. At the same ratio the optimiser gains at most +2.4 % in safety factor or −4.3 % in mass, and only by moving to module 0.4. |
| Can the surrogate be trusted inside the optimiser? | Every design the optimiser picked was re-run in FE. The surrogate agreed to within **0.9 %**. |

---

## 1. Method

```
 rack-cutter generation ──► 2D plane-strain FE (P2) ──► 416-run DOE ──► surrogate models ──► NSGA-II ──► FE re-check
   (involute + trochoid)      (scikit-fem, triangle)     (Latin hypercube)  (GP, boosting, MLP)   (pymoo)
```

### 1.1 Geometry: teeth are generated, not drawn

A basic-rack cutter is rolled past the gear blank, exactly as a hob or a shaper cuts a gear. The cutter has a 20° pressure angle, a dedendum of 1.25 m and a tip radius ρ\* = ρ/m. The gear is the blank minus the union of 900 cutter positions. This reproduces three features automatically:

- the true involute flank
- the **trochoidal root fillet**, which sets the stress concentration
- **undercut** wherever the geometry calls for it

Profile shift is applied by moving the cutter away from the blank centre.

### 1.2 Finite-element model

| Item | Choice | Why |
| --- | --- | --- |
| Domain | 3-tooth sector with a rim 3.5 m deep, centre tooth loaded | The neighbouring teeth and the rim give realistic stiffness at the root |
| Elements | Quadratic triangles (P2), plane strain, E = 210 GPa, ν = 0.3 | Quadratic elements resolve the stress gradient in the fillet |
| Mesh | Graded: 0.015 m on the fillets, 0.06 m on the flanks, 0.3 m in the rim | ≈ 3,400 elements; 0.6 s per solve |
| Load | Normal force F<sub>n</sub> = F<sub>t</sub>/cos α at the tip of the right flank (tip load) | Same load case as Lewis and ISO Y<sub>Fa</sub> |
| Supports | Inner rim arc and both radial cut faces fixed | Standard for sector models |
| Output | Y<sub>FE</sub> = σ<sub>1,max</sub>·b·m/F<sub>t</sub> on the tension-side fillet | Dimensionless, so one result covers every module and face width |

Because the problem is linear and the geometry scales with module, Y<sub>FE</sub> depends only on three numbers: the tooth count z, the profile shift x and the cutter tip radius ρ\*.

<p align="center"><img src="figures/fig1_sun_tooth_fe.png" width="860" alt="FE model and stress field of the sun tooth"></p>

### 1.3 Verification and validation

**Mesh convergence.** Y<sub>FE</sub> changes by less than 0.5 % once the fillet element size is 0.025 m or smaller. Production runs use 0.015 m.

<p align="center"><img src="figures/fig2_mesh_convergence.png" width="560" alt="Mesh convergence"></p>

**Sensitivity to modelling choices** (20 teeth, x = 0):

| Change | Effect on Y<sub>FE</sub> |
| --- | --- |
| Cutter positions 900 → 2,500 | −0.01 % |
| Plane strain → plane stress | −0.01 % (as expected from Michell's theorem for a traction-loaded body) |
| Rim depth 3.5 m → 5 m | −0.18 % |

**Against ISO 6336-3:2006 method B.** The standard's Y<sub>Fa</sub> and Y<sub>Sa</sub> are implemented in `gearfe.iso_YF_YS`. The implementation reproduces the textbook values for 20 teeth with no shift: Y<sub>F</sub> = 2.80 and Y<sub>S</sub> = 1.55. Across all 416 FE runs:

| Subset | FE / ISO, mean ± sd | Range |
| --- | --- | --- |
| Not undercut (368 runs) | 0.930 ± 0.024 | 0.88 – 0.98 |
| Undercut (48 runs) | 0.976 | 0.93 – **1.10** |

ISO method B is about 7 % conservative for ordinary teeth. It **under-predicts** the stress for strongly undercut teeth, because its 30° tangent construction does not follow the undercut fillet.

## 2. Dataset

- **Design:** 420 Latin-hypercube points over z ∈ [12, 45], x ∈ [−0.5, 0.8] and ρ\* ∈ [0.20, 0.40]. Four points with tips thinner than 0.2 m were discarded, leaving 416 runs.
- **Run time:** 132 s on 2 cores.
- **Output:** [`results/fe_dataset.json`](results/fe_dataset.json) (z, x, ρ\*, Y<sub>FE</sub>, ISO Y<sub>F</sub>·Y<sub>S</sub>, critical radius, undercut flag).

## 3. Surrogate models

Five models were compared on the same split: 332 training runs (5-fold cross-validation) and 84 held-out test runs. The inputs are (1/z, x, ρ\*).

| Model | CV mean error | Test mean error | Test worst | Notes |
| --- | ---: | ---: | ---: | --- |
| ISO 6336 × fitted constant | 2.62 % | 2.42 % | 9.68 % | physics only |
| Gradient boosting | 1.79 % | 1.26 % | 13.7 % | steps; extrapolates poorly at the edges |
| Neural network (2 × 32, tanh, L-BFGS) | 0.21 % | 0.16 % | 0.87 % | |
| Gaussian process on Y<sub>FE</sub> | 0.15 % | 0.14 % | 0.61 % | |
| **Gaussian process on Y<sub>FE</sub>/ISO** | **0.12 %** | **0.13 %** | **0.64 %** | **chosen**: physics-informed residual model |

<p align="center"><img src="figures/fig3_parity.png" width="900" alt="Parity plots on the test set"></p>

The physics-informed GP learns only the *correction* to ISO 6336, so it needs far less data. With **20 FE runs** it is already at 0.5 % error. The plain GP needs about 40 runs to match it, and gradient boosting is still above 1 % with all 332.

<p align="center"><img src="figures/fig4_learning_curve.png" width="560" alt="Learning curves"></p>

The surrogate also makes the FE-versus-ISO comparison continuous, so it can be mapped:

<p align="center"><img src="figures/fig5_response_and_iso_map.png" width="900" alt="Response curves and FE/ISO map"></p>

## 4. What it changes for this actuator

The 15/30/75 stage was rated in Step 4 of the [design calculations](https://github.com/AdItYa-Qua/qdd-actuator-5010motor/blob/main/docs/QDD_Design_Calculations.md) with Lewis form factors. Re-rating it with the FE surrogate, using the same loads and factors (30 A peak, K = 2.73, K<sub>γ</sub> = 1.25):

| Check | Lewis (hand calc) | FE surrogate | Comment |
| --- | ---: | ---: | --- |
| Sun root factor | 3.45 (1/0.290) | 3.80 | Lewis ignores the fillet stress concentration |
| Planet root factor | 2.79 (1/0.359) | **4.18** | negative shift thins the planet root, which Lewis tables do not capture |
| Sun bending SF | 4.3 | 3.9 | |
| Planet bending SF | 3.8 | **2.5** | now the governing *bending* check |
| Sun–planet contact SF | 1.8 | 1.78 | unchanged (Hertz); **still governs overall** |
| Planet–ring contact SF | 4.0 | 3.97 | unchanged |

The design remains safe. The analysis does show that the planet, not the sun, is the gear to watch in bending.

## 5. Gear-stage optimisation

| | |
| --- | --- |
| **Variables** | module m ∈ {0.4, 0.5, 0.6, 0.7, 0.8, 1.0}; sun teeth Z<sub>s</sub> 12–30; planet teeth Z<sub>p</sub> 12–45; planets n ∈ {3, 4, 5}; sun shift x<sub>s</sub> −0.2…+0.5 (zero-sum, x<sub>p</sub> = x<sub>r</sub> = −x<sub>s</sub>); face width b 4–10 mm; cutter tip radius ρ\* 0.25–0.40 |
| **Objectives** | minimise gear-set mass · maximise the smallest safety factor (sun and planet bending, both contacts) · maximise output torque |
| **Constraints** | 5.4 ≤ i ≤ 8 · ring pitch Ø ≤ 45 mm (fits inside the Ø53 bell) · (Z<sub>s</sub> + Z<sub>r</sub>)/n an integer · planet tip gap ≥ 1 mm · no undercut · tip thickness ≥ 0.25 m · both contact ratios ≥ 1.2 · planet rim around the MR105 ≥ 2.7 m · sun root ≥ Ø6 · bending SF ≥ 1.5 · contact SF ≥ 1.2 |
| **Loads** | 0.382 N·m at 30 A, K<sub>o</sub>K<sub>v</sub>K<sub>m</sub> = 2.73, K<sub>γ</sub> = 1.25 / 1.35 / 1.45 for 3 / 4 / 5 planets |
| **Algorithm** | NSGA-II, population 200 × 200 generations = 40,000 designs in **≈ 12 s**. The same search with FE in the loop would need 80,000 tooth solves, about 14 hours on one core. |

<p align="center"><img src="figures/fig6_pareto.png" width="860" alt="Pareto front"></p>

**Is the hand design optimal?** Two constrained searches were run around it, each with 4 random seeds:
- maximise the safety factor at the same mass and the same 6:1 ratio
- minimise mass at the same safety factor and the same ratio

| Module allowed | Best SF at 69.9 g | Lightest at SF 1.78 | Design found |
| --- | --- | --- | --- |
| ≥ 0.4 | 1.82 (+2.4 %) | 66.9 g (−4.3 %) | m 0.4, 22/44/110, 3 planets |
| ≥ 0.5 | 1.81 (+1.7 %) | 67.4 g (−3.5 %) | m 0.5, 17–18/34–36, 3 planets |
| ≥ 0.6 | 1.80 (+1.2 %) | 68.3 g (−2.4 %) | m 0.6, 14/28/70, b ≈ 9.2 mm |

**Conclusion:** the hand-picked 15/30/75 stage is within 1–4 % of the Pareto front. The remaining gains come from finer modules or a wider face, which bring costs this model does not include: tighter manufacturing tolerances relative to tooth size, wear, and axial length. Contact stress on the sun–planet mesh limits every design, so the next real improvement is surface hardness or face width, not tooth geometry.

**Closing the loop.** Every design in the table was re-run with full FE (sun and planet teeth):

| Design | Worst surrogate error vs FE |
| --- | ---: |
| current 15/30/75 | 0.02 % |
| optimised, m ≥ 0.4 / 0.5 | 0.13 % |
| optimised, m ≥ 0.6 (z = 14, ρ\* ≈ 0.29) | 0.89 % |

See [`results/fe_recheck.json`](results/fe_recheck.json).

## 6. Limitations

- **2D model.** No load distribution across the face width, no helix and no shaft misalignment. Those are covered by K<sub>m</sub> from the hand calculation.
- **Tip load.** This is the conservative Lewis/ISO Y<sub>Fa</sub> case. With a contact ratio of 1.5, the real worst case (load at the highest point of single-tooth contact) gives lower stress.
- **Linear elastic, no FE contact.** Contact stress uses the Hertz/AGMA formula, which is exact enough for line contact. The FE effort goes where geometry matters most: the root fillet.
- **Ring gear not FE-modelled.** Its bending SF is 5.4 by Lewis, so it never governs.
- **Surrogate validity.** Valid only for z 12–45, x −0.5…+0.8 and ρ\* 0.20–0.40 (20° standard rack). Outside that range, add FE runs before trusting it.
- **Simplified mass model.** Gears are treated as discs at pitch diameter and the ring as an annulus with a 2.5 mm rim. This is fine for comparing designs, not for absolute mass.
- **Untested factors.** Allowable stresses and the K factors are carried over from the hand calculation, not tested.

## 7. Reproduce

```bash
pip install -r requirements.txt
python fig_validation.py      # FE of the sun tooth + mesh convergence      (≈ 1 min)
python make_dataset.py        # 416 FE runs                                 (≈ 2 min, 2 cores)
python train_surrogate.py     # 5 models, CV, learning curves, saves the GP (≈ 3 min)
python fig_surrogate.py       # parity, learning curve, FE/ISO map
python optimise.py            # NSGA-II Pareto front                        (≈ 15 s)
python dominance_check.py 0.4 && python dominance_check.py 0.5 && python dominance_check.py 0.6
python fig_optimisation.py    # FE re-check + Pareto figure
```

| File | Purpose |
| --- | --- |
| `gearfe.py` | Rack-cutter tooth generation, meshing, P2 FE solve, ISO 6336-3 method B |
| `make_dataset.py` | Latin-hypercube design of experiments over (z, x, ρ\*) |
| `train_surrogate.py` | Model comparison and the saved physics-informed GP |
| `optimise.py` | Planetary-stage model, constraints and NSGA-II |
| `dominance_check.py` | Constrained searches around the hand design |
| `fig_*.py` | Figures 1–6 |
