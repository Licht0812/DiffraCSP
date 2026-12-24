<p align="center">
  <b>DiffraCSP</b>: Asynchronous Dual-Stream Flows for Crystal Generation and Diffraction Inversion
</p>
<p align="center">
  <a href="https://licht0812.github.io/DiffraCSP/">
    <img alt="Demo" src="https://img.shields.io/badge/Interactive-Demo-38317b?style=flat-square">
  </a>
  <a href="https://github.com/Licht0812/DiffraCSP/stargazers">
    <img alt="Stars" src="https://img.shields.io/github/stars/Licht0812/DiffraCSP?style=social">
  </a>
  <a href="https://github.com/Licht0812/DiffraCSP/network/members">
    <img alt="Forks" src="https://img.shields.io/github/forks/Licht0812/DiffraCSP?style=social">
  </a>
  <a href="https://github.com/Licht0812/DiffraCSP/issues">
    <img alt="Issues" src="https://img.shields.io/github/issues/Licht0812/DiffraCSP">
  </a>
  <a href="LICENSE">
    <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-brightgreen">
  </a>
</p>
<p align="center">
  <a href="https://licht0812.github.io/DiffraCSP/">
    <img src="docs/diffracsp.svg" alt="DiffraCSP Overview — Click to open interactive demo" width="100%">
  </a>
  <br>
  <sub><i>Click the animation above to explore the <a href="https://licht0812.github.io/DiffraCSP/">interactive demo</a>.</i></sub>
</p>

## Project Overview

*De novo* generation asks which crystals **could form**. Powder X-ray diffraction (PXRD) helps identify which structure **did form**. DiffraCSP uses a continuous-flow model built around Twinnite-DiT for both tasks.

- **Crystal generation (DNG)** jointly samples element identities, the lattice and atomic positions. An asynchronous noise schedule lets the chemical identities and lattice scale stabilize before the atomic positions.
- **Diffraction inversion (PXRD-CSP)** reconstructs three-dimensional structures from a full one-dimensional PXRD profile without prior peak indexing or space-group assignment. The input can specify exact element counts or the element set and total number of atoms in the primitive cell.

Given exact element counts, DiffraCSP achieves a **51.46% Top-20 match rate** on the PXRD-Bench split with unseen structural prototypes. On MP-20, it generates **1,000 crystals in 6.4 seconds** and achieves **42.68% S.U.N.** (stable, unique and novel) under the Crystalite protocol.

---

## Pre-trained Models & Datasets

Download the pretrained weights for your task into `checkpoints/`. Both PXRD-CSP variants include the PXRD encoder. The elements + *N* variant also includes the composition predictor.

| Task | Dataset | Download |
| --- | --- | --- |
| De novo generation | MP-20 | [`mp20-dng-unconditional.pt`](https://github.com/Licht0812/DiffraCSP/releases/download/inference-weights/mp20-dng-unconditional.pt) |
| Composition prediction | MP-20 | [`mp20-pxrd-composition-elementset-n.pt`](https://github.com/Licht0812/DiffraCSP/releases/download/inference-weights/mp20-pxrd-composition-elementset-n.pt) |
| PXRD + exact counts | MP-20 | [`mp20-pxrd-csp-exact-counts.pt`](https://github.com/Licht0812/DiffraCSP/releases/download/inference-weights/mp20-pxrd-csp-exact-counts.pt) |
| PXRD + elements + N | MP-20 | [`mp20-pxrd-csp-elementset-n.pt`](https://github.com/Licht0812/DiffraCSP/releases/download/inference-weights/mp20-pxrd-csp-elementset-n.pt) |
| Composition prediction | PXRD-Bench | [`pxrd-bench-pxrd-composition-elementset-n.pt`](https://github.com/Licht0812/DiffraCSP/releases/download/inference-weights/pxrd-bench-pxrd-composition-elementset-n.pt) |
| PXRD + exact counts | PXRD-Bench | [`pxrd-bench-pxrd-csp-exact-counts.pt`](https://github.com/Licht0812/DiffraCSP/releases/download/inference-weights/pxrd-bench-pxrd-csp-exact-counts.pt) |
| PXRD + elements + N | PXRD-Bench | [`pxrd-bench-pxrd-csp-elementset-n.pt`](https://github.com/Licht0812/DiffraCSP/releases/download/inference-weights/pxrd-bench-pxrd-csp-elementset-n.pt) |

Training and evaluation use the original MP-20 splits and the official PXRD-Bench splits.

---

## Installation

Use a CUDA GPU. The Conda environment includes Python 3.12, PyTorch 2.11 with CUDA 12.8 support and the evaluation dependencies.

```bash
git clone https://github.com/Licht0812/DiffraCSP.git
cd DiffraCSP
conda env create -f environment.yaml
conda activate diffracsp
```

---

## Configuration

Run the commands below from the repository root. Training reads the YAML files in `configs/`.

| Task | Configuration |
| --- | --- |
| PXRD-CSP | [MP-20](configs/csp/mp20.yaml) · [PXRD-Bench](configs/csp/pxrd_bench.yaml) |
| Composition prediction | [MP-20](configs/csp/mp20_composition.yaml) · [PXRD-Bench](configs/csp/pxrd_bench_composition.yaml) |
| Elements + *N* fine-tuning | [MP-20](configs/csp/mp20_elementset.yaml) · [PXRD-Bench](configs/csp/pxrd_bench_elementset.yaml) |
| De novo generation | [MP-20](configs/dng/mp20.yaml) |

### Data preparation

Set the dataset paths for training and evaluation. Each processed dataset directory contains a `manifest.json` file.

```bash
MP20=/path/to/mp20
PXRD_BENCH=/path/to/pxrd_bench/processed
```

To prepare MP-20, place the original `train.csv`, `val.csv` and `test.csv` in one directory and set `$MP20` to a new or empty directory.

```bash
python -m diffracsp.scripts.prepare_mp20 \
  --csv-dir /path/to/mp20-csv --output "$MP20"
```

The script preserves the original splits, computes lattice statistics on the training set and links the input directory as `raw/`. For PXRD-Bench, point `$PXRD_BENCH` to the processed splits produced by the PXRD-Bench preparation script.

---

## Usage Guide

### 1. Inference

PXRD-CSP and DNG apply symmetry analysis during CIF export. Evaluation uses the original predictions. The tolerance is half the shortest periodic distance between distinct sites of the same element, bounded between 10⁻⁵ and 0.1 Å. It is 0.1 Å when each element occurs once. P1 structures retain the predicted cell. Higher symmetries use the refined conventional cell.

#### Generate crystals from scratch

```bash
python -m diffracsp.dng.sample \
  --checkpoint checkpoints/mp20-dng-unconditional.pt \
  --samples 5 --output output/dng/generation
```

Each row of `generated.npz` stores the lattice, atomic numbers and fractional coordinates of one prediction.

#### Recover a structure from PXRD

The Li₂O examples use a two-column `pattern.csv` with a header row. The first column gives $2\theta$ in degrees and the second gives intensity. DiffraCSP resamples the profile at 0.1° intervals from 5.0° to 89.9°.

**Exact element counts** in the primitive cell

```bash
python -m diffracsp.csp.inference \
  --checkpoint checkpoints/mp20-pxrd-csp-exact-counts.pt \
  --input pattern.csv --counts '{"Li":2,"O":1}' --candidates 5
```

**Element set and total atom count** in the primitive cell

```bash
python -m diffracsp.csp.inference \
  --checkpoint checkpoints/mp20-pxrd-csp-elementset-n.pt \
  --task elementset --input pattern.csv --elements Li O --num-atoms 3 --candidates 5
```

---

### 2. Training

#### Train the PXRD-CSP models

Train the exact-count structure model and the composition predictor for the target dataset.

```bash
python -m diffracsp.train --config configs/csp/mp20.yaml --data-root "$MP20"
python -m diffracsp.scripts.train_composition --config configs/csp/mp20_composition.yaml --data-root "$MP20"

python -m diffracsp.train --config configs/csp/pxrd_bench.yaml --data-root "$PXRD_BENCH"
python -m diffracsp.scripts.train_composition --config configs/csp/pxrd_bench_composition.yaml --data-root "$PXRD_BENCH"
```

**Fine-tuning with the element set and total atom count**

```bash
python -m diffracsp.train --config configs/csp/mp20_elementset.yaml --data-root "$MP20" --batch-size 768
python -m diffracsp.train --config configs/csp/pxrd_bench_elementset.yaml --data-root "$PXRD_BENCH"
```

#### Train the DNG model

```bash
python -m diffracsp.train --config configs/dng/mp20.yaml --data-root "$MP20"
```

Select GPUs with `--gpu-ids`. Checkpoint selection uses IID validation Top-1 match rate for PXRD-CSP, exact composition accuracy for the composition predictor and validation S.U.N. for DNG.

---

### 3. Evaluation

#### PXRD-CSP

We generate 20 candidates per test profile with 25 Heun steps each. The structure matcher uses pymatgen with `ltol=0.2`, `stol=0.3`, `angle_tol=5` and `scale=True`.

```bash
python -m diffracsp.csp.evaluate \
  --checkpoint checkpoints/pxrd-bench-pxrd-csp-exact-counts.pt \
  --data-root "$PXRD_BENCH" --split prototype_ood_test --task exact

python -m diffracsp.csp.evaluate \
  --checkpoint checkpoints/pxrd-bench-pxrd-csp-elementset-n.pt \
  --data-root "$PXRD_BENCH" --split prototype_ood_test --task elementset
```

Use `iid_test`, `polymorph_ood_test` or `composition_ood_test` for the other PXRD-Bench splits. For MP-20, use the corresponding MP-20 checkpoint with `--data-root "$MP20" --split mp20_test`.

#### MP-20 generation with Crystalite

The DNG evaluator follows Crystalite and uses its bundled routines to measure quality, uniqueness, novelty and stability.

For relaxation, provide the Materials Project phase diagram and a compiled NequIP-OAM-L model for your GPU. The benchmark uses 200 FIRE steps with a Fréchet cell filter.

```bash
PHASE_DIAGRAM=/path/to/2023-02-07-ppd-mp.pkl
NEQUIP=/path/to/nequip-oam-l.nequip.pt2
out=output/dng/benchmark

python -m diffracsp.dng.sample \
  --checkpoint checkpoints/mp20-dng-unconditional.pt \
  --samples 10000 --output "$out"

python -m diffracsp.dng.evaluate quality \
  --samples "$out/generated.npz" --data-root "$MP20" --output "$out"

python -m diffracsp.dng.evaluate relax \
  --samples "$out/generated.npz" --phase-diagram "$PHASE_DIAGRAM" \
  --nequip "$NEQUIP" --devices 0 1 2 3 --batch-size 64 --output "$out"
```

Set `--devices` to the GPUs available for relaxation.

---

## Results

### Diffraction inversion

Top-*k* is the percentage of test structures matched by at least one of the first *k* candidates.

On the PXRD-Bench Prototype OOD split with exact element counts, DiffraCSP matches **51.46%** of structures within 20 candidates, compared with 35.89% for Bragglite and 11.12% for composition-only Crystalite.

#### Compare models on MP-20 and PXRD-Bench IID

Baseline results follow PXRD-Bench, Table 1. Within each input setting, **bold** marks the highest match rate and <ins>underlining</ins> marks the second highest.

<table>
  <thead>
    <tr><th rowspan="2" scope="col">Model</th><th colspan="2" scope="colgroup">MP-20</th><th colspan="2" scope="colgroup">PXRD-Bench IID</th></tr>
    <tr><th scope="col">Top-1</th><th scope="col">Top-20</th><th scope="col">Top-1</th><th scope="col">Top-20</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="5" scope="rowgroup" align="left">Exact counts</th></tr>
    <tr><td>PXRDGen</td><td>54.75</td><td>77.99</td><td>62.50</td><td>88.90</td></tr>
    <tr><td>RealPXRD-Solver</td><td>56.35</td><td>80.61</td><td>60.45</td><td>89.50</td></tr>
    <tr><td>XRDiff</td><td>55.10</td><td>78.11</td><td>48.58</td><td>83.42</td></tr>
    <tr><td>Crystalyze</td><td>29.32</td><td>48.03</td><td>13.92</td><td>36.26</td></tr>
    <tr><td>DiffCSP (composition only)</td><td>52.17</td><td>77.28</td><td></td><td></td></tr>
    <tr><td>Crystalite (composition only)</td><td>61.42</td><td>78.64</td><td>30.54</td><td>75.49</td></tr>
    <tr><td>Bragglite</td><td><ins>70.85</ins></td><td><ins>82.59</ins></td><td><ins>76.48</ins></td><td><ins>93.81</ins></td></tr>
    <tr><td><strong>DiffraCSP</strong></td><td><strong>72.29</strong></td><td><strong>87.06</strong></td><td><strong>82.05</strong></td><td><strong>95.21</strong></td></tr>
  </tbody>
  <tbody>
    <tr><th colspan="5" scope="rowgroup" align="left">Elements + N</th></tr>
    <tr><td>XRDiff</td><td>34.29</td><td>46.13</td><td>22.45</td><td>49.78</td></tr>
    <tr><td>Bragglite</td><td><ins>47.48</ins></td><td><strong>71.51</strong></td><td><ins>56.53</ins></td><td><ins>81.59</ins></td></tr>
    <tr><td><strong>DiffraCSP</strong></td><td><strong>58.25</strong></td><td><ins>71.05</ins></td><td><strong>79.17</strong></td><td><strong>93.43</strong></td></tr>
  </tbody>
</table>

#### Compare models on the three PXRD-Bench out-of-distribution splits

Baseline results follow PXRD-Bench, Table 2. Pair OOD corresponds to `polymorph_ood_test`. Within each input setting, **bold** marks the highest match rate and <ins>underlining</ins> marks the second highest.

<table>
  <thead>
    <tr><th rowspan="2" scope="col">Model</th><th colspan="2" scope="colgroup">Pair OOD</th><th colspan="2" scope="colgroup">Prototype OOD</th><th colspan="2" scope="colgroup">Composition OOD</th></tr>
    <tr><th scope="col">Top-1</th><th scope="col">Top-20</th><th scope="col">Top-1</th><th scope="col">Top-20</th><th scope="col">Top-1</th><th scope="col">Top-20</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="7" scope="rowgroup" align="left">Exact counts</th></tr>
    <tr><td>PXRDGen</td><td>62.40</td><td>89.98</td><td>7.55</td><td>33.97</td><td>63.80</td><td>89.61</td></tr>
    <tr><td>RealPXRD-Solver</td><td>58.94</td><td>88.88</td><td>3.31</td><td>17.52</td><td>62.90</td><td>90.66</td></tr>
    <tr><td>XRDiff</td><td>47.48</td><td>83.87</td><td>2.36</td><td>18.51</td><td>50.13</td><td>84.16</td></tr>
    <tr><td>Crystalyze</td><td>16.06</td><td>39.53</td><td>0.58</td><td>3.19</td><td>14.00</td><td>36.91</td></tr>
    <tr><td>Crystalite (composition only)</td><td>16.81</td><td>69.75</td><td>1.39</td><td>11.12</td><td>27.30</td><td>73.32</td></tr>
    <tr><td>Bragglite</td><td><ins>75.26</ins></td><td><ins>94.18</ins></td><td><ins>12.37</ins></td><td><ins>35.89</ins></td><td><ins>77.27</ins></td><td><ins>94.55</ins></td></tr>
    <tr><td><strong>DiffraCSP</strong></td><td><strong>83.52</strong></td><td><strong>96.15</strong></td><td><strong>20.47</strong></td><td><strong>51.46</strong></td><td><strong>82.96</strong></td><td><strong>95.52</strong></td></tr>
  </tbody>
  <tbody>
    <tr><th colspan="7" scope="rowgroup" align="left">Elements + N</th></tr>
    <tr><td>XRDiff</td><td>21.89</td><td>49.57</td><td>0.59</td><td>4.49</td><td>24.02</td><td>51.39</td></tr>
    <tr><td>Bragglite</td><td><ins>54.46</ins></td><td><ins>80.01</ins></td><td><ins>4.08</ins></td><td><ins>13.86</ins></td><td><ins>57.27</ins></td><td><ins>82.13</ins></td></tr>
    <tr><td><strong>DiffraCSP</strong></td><td><strong>80.72</strong></td><td><strong>94.61</strong></td><td><strong>16.26</strong></td><td><strong>42.21</strong></td><td><strong>79.63</strong></td><td><strong>93.87</strong></td></tr>
  </tbody>
</table>

### De novo generation on MP-20

We sample with 25 Heun steps and follow Crystalite's evaluation and timing protocols.

#### Compare generation quality, stability and sampling time on MP-20

**Bold** marks the best value and <ins>underlining</ins> marks the runner-up.

<table>
  <thead>
    <tr><th rowspan="2" scope="col">Model</th><th colspan="5" scope="colgroup">Quality and Diversity</th><th colspan="5" scope="colgroup">Stability, Distribution, and Speed</th></tr>
    <tr><th scope="col">Struct. Val.<br>(%) ↑</th><th scope="col">Comp. Val.<br>(%) ↑</th><th scope="col">Unique<br>(%) ↑</th><th scope="col">Novel<br>(%) ↑</th><th scope="col">U.N.<br>(%) ↑</th><th scope="col">Stable<br>(%) ↑</th><th scope="col">S.U.N.<br>(%) ↑</th><th scope="col">wdist-ρ<br>↓</th><th scope="col">wdist N-ary<br>↓</th><th scope="col">Time/1k<br>(s) ↓</th></tr>
  </thead>
  <tbody>
    <tr><td>FlowMM</td><td>93.03</td><td>83.15</td><td>97.44</td><td>85.00</td><td>83.99</td><td>46.05</td><td>31.64</td><td>1.389</td><td><strong>0.075</strong></td><td>1,560</td></tr>
    <tr><td>CrystalDiT</td><td>77.82</td><td>67.28</td><td>90.88</td><td>59.33</td><td>56.86</td><td><strong>83.41</strong></td><td>41.70</td><td>0.202</td><td>0.171</td><td>73.72</td></tr>
    <tr><td>DiffCSP</td><td><strong>99.93</strong></td><td>82.10</td><td>96.90</td><td><ins>89.53</ins></td><td><ins>87.89</ins></td><td>50.28</td><td>38.60</td><td>0.192</td><td>0.344</td><td>237</td></tr>
    <tr><td>MatterGen</td><td><ins>99.78</ins></td><td><ins>83.72</ins></td><td><strong>98.10</strong></td><td><strong>91.14</strong></td><td><strong>90.26</strong></td><td>51.70</td><td>42.29</td><td>0.088</td><td>0.184</td><td>2,639</td></tr>
    <tr><td>ADiT</td><td>99.52</td><td><strong>90.15</strong></td><td>90.25</td><td>59.80</td><td>56.91</td><td><ins>76.90</ins></td><td>36.76</td><td>0.231</td><td><ins>0.089</ins></td><td>84.81</td></tr>
    <tr><td>Crystalite</td><td>99.61</td><td>81.72</td><td>95.24</td><td>79.30</td><td>77.33</td><td>69.72</td><td><strong>47.49</strong></td><td><strong>0.051</strong></td><td>0.127</td><td><ins>22.36</ins></td></tr>
    <tr><td><strong>DiffraCSP</strong></td><td>99.55</td><td>81.49</td><td><ins>97.82</ins></td><td>86.73</td><td>85.65</td><td>56.55</td><td><ins>42.68</ins></td><td><ins>0.0875</ins></td><td>0.1158</td><td><strong>6.4</strong></td></tr>
  </tbody>
</table>

---

## Repository Structure

```text
DiffraCSP/
├── configs/
│   ├── csp/                  # PXRD-CSP, encoder and composition settings
│   └── dng/                  # MP-20 generation settings
├── diffracsp/
│   ├── train.py              # PXRD-CSP and DNG training
│   ├── csp/                  # Diffraction inversion and structure matching
│   ├── dng/                  # Twinnite-DiT, generation and evaluation
│   ├── encoder/              # PXRD encoder
│   ├── src/                  # Geometry, attention and composition
│   ├── scripts/              # Data preparation and composition training
│   ├── utils/                # CIF export, training and evaluation utilities
│   └── _vendor/crystalite/   # Crystalite evaluation routines
├── environment.yaml          # Conda environment
└── pyproject.toml            # Python package and dependencies
```

---

## License

DiffraCSP is released under the [MIT License](LICENSE).
