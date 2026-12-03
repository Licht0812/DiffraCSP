# **[Crystalla](crystalla/)**

**[Crystalla](crystalla/)** generates periodic crystal structures and solves structures from powder X-ray diffraction (PXRD). The structure predictor accepts either exact primitive-cell element counts or an element set and the total number of atoms. In the latter setting a composition predictor assigns counts to each candidate before structure generation.

## Repository layout

```text
crystalla/
├── train.py             # DNG and conditional structure training
├── csp/                 # Conditional model, inference and structure matching
├── dng/                 # Möbius/GS model, sampling and benchmark entry point
│   └── validation/      # Training-time checkpoint selection
├── _vendor/crystalite/  # Official Table 2 evaluation routines
├── encoder/             # PXRD encoder
├── scripts/             # Dataset preparation and composition training
├── src/                 # Geometry, diffraction, attention and composition
└── utils/               # Training and evaluation routines
configs/
├── csp/                 # MP-20, PXRD-Bench and elements + N
└── dng/mp20.yaml
checkpoints/             # Best model weights
log/                     # Training and evaluation logs
results/                 # Benchmark measurements
environment.yaml         # Conda environment
```

## Installation

From the repository root, create the Python 3.12 environment with PyTorch 2.11, CUDA 12.8 support and the Crystalite evaluation dependencies.

```bash
conda env create -f environment.yaml
conda activate crystalla
```

Place the model weights in `checkpoints/`. Model and output paths are relative to the repository root.

## Checkpoints

| Task | Dataset | Checkpoint | Training configuration |
| --- | --- | --- | --- |
| De novo generation | MP-20 | `mp20-dng-unconditional.pt` | [Config](configs/dng/mp20.yaml) |
| Composition prediction | MP-20 | `mp20-pxrd-composition-elementset-n.pt` | [Config](configs/csp/mp20_composition.yaml) |
| PXRD + exact counts | MP-20 | `mp20-pxrd-csp-exact-counts.pt` | [Config](configs/csp/mp20.yaml) |
| PXRD + elements + N | MP-20 | `mp20-pxrd-csp-elementset-n.pt` | [Config](configs/csp/mp20_elementset.yaml) |
| Composition prediction | PXRD-Bench | `pxrd-bench-pxrd-composition-elementset-n.pt` | [Config](configs/csp/pxrd_bench_composition.yaml) |
| PXRD + exact counts | PXRD-Bench | `pxrd-bench-pxrd-csp-exact-counts.pt` | [Config](configs/csp/pxrd_bench.yaml) |
| PXRD + elements + N | PXRD-Bench | `pxrd-bench-pxrd-csp-elementset-n.pt` | [Config](configs/csp/pxrd_bench_elementset.yaml) |

Structure prediction uses the checkpoint with the highest Top-1 match rate on the IID validation set. Each fine-tuned checkpoint includes the structure model, composition predictor and frozen PXRD encoder. DNG uses validation S.U.N. (≤0.1 eV/atom) for checkpoint selection. Composition prediction uses validation exact accuracy.

## Training and inference

Place processed MP-20 splits under `data/mp20` and processed PXRD-Bench splits under `data/pxrd_bench/processed`, or pass `--data-root` to the trainer. To build MP-20 from the original train, val and test CSV files, choose a new or empty output directory. The preparation command publishes all three splits together and links the source CSV directory as `raw/`. GPU indices can be set with `--gpu-ids`.

```bash
python -m crystalla.scripts.prepare_mp20 --csv-dir data/mp20-csv --output data/mp20
python -m crystalla.train --config configs/csp/mp20.yaml
python -m crystalla.train --config configs/csp/pxrd_bench.yaml
python -m crystalla.scripts.train_composition --config configs/csp/mp20_composition.yaml
python -m crystalla.scripts.train_composition --config configs/csp/pxrd_bench_composition.yaml
python -m crystalla.train --config configs/csp/mp20_elementset.yaml --batch-size 768
python -m crystalla.train --config configs/csp/pxrd_bench_elementset.yaml
python -m crystalla.train --config configs/dng/mp20.yaml
```

DNG validation uses the 2023-02-07 MP phase diagram at `data/crystalite/2023-02-07-ppd-mp.pkl` and the NequIP model under `checkpoints/relaxation/`.

For CSP inference, supply a two-column CSV with a header, diffraction angles in degrees and intensities. Supply primitive-cell element counts for the exact-count model, or element symbols and the total atom count for the fine-tuned model.

```bash
python -m crystalla.csp.inference --checkpoint checkpoints/mp20-pxrd-csp-exact-counts.pt \
  --input pattern.csv --counts '{"Li":2,"O":1}' --candidates 5
python -m crystalla.csp.inference --checkpoint checkpoints/mp20-pxrd-csp-elementset-n.pt \
  --task elementset --input pattern.csv --elements Li O --num-atoms 3 --candidates 5
python -m crystalla.csp.evaluate --checkpoint checkpoints/mp20-pxrd-csp-exact-counts.pt \
  --data-root data/mp20 --split mp20_test --candidates 20
python -m crystalla.csp.evaluate --checkpoint checkpoints/pxrd-bench-pxrd-csp-elementset-n.pt \
  --data-root data/pxrd_bench/processed --split iid_test --task elementset
```

## PXRD-CSP

Top-1 and Top-20 are structure match rates (%). Top-1 is the percentage of test structures matched by the first candidate. Top-20 is the percentage matched by at least one of the first 20 candidates. Within each dataset and chemical input, **bold** marks the best rate and <ins>underlining</ins> marks the runner-up.

### Simulated PXRD

Results use the MP-20 test split and the PXRD-Bench IID test split. [PXRD-Bench, Table 1](https://arxiv.org/pdf/2610.16480#page=7)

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
    <tr><td><strong><a href="results/csp/pxrd_bench/exact_counts/iid_test.json">Crystalla</a></strong></td><td><strong>72.29</strong></td><td><strong>87.06</strong></td><td><strong>82.05</strong></td><td><strong>95.21</strong></td></tr>
  </tbody>
  <tbody>
    <tr><th colspan="5" scope="rowgroup" align="left">Elements + N</th></tr>
    <tr><td>XRDiff</td><td>34.29</td><td>46.13</td><td>22.45</td><td>49.78</td></tr>
    <tr><td>Bragglite</td><td><ins>47.48</ins></td><td><strong>71.51</strong></td><td><ins>56.53</ins></td><td><ins>81.59</ins></td></tr>
    <tr><td><strong><a href="results/csp/pxrd_bench/elementset_n/iid_test.json">Crystalla</a></strong></td><td><strong>58.25</strong></td><td><ins>71.05</ins></td><td><strong>79.17</strong></td><td><strong>93.43</strong></td></tr>
  </tbody>
</table>

**[Crystalla](crystalla/csp/)** uses seed 42 and 25 Heun steps per candidate. Matching uses unrefined predictions and pymatgen tolerances of 0.2 for lattice lengths, 0.3 for site positions and 5° for angles. [MP-20 exact counts](results/csp/mp20/exact.json) · [MP-20 elements + N](results/csp/mp20/elementset_n.json)

### Out-of-distribution generalization

Pair OOD corresponds to `polymorph_ood_test` in the processed dataset. [PXRD-Bench, Table 2](https://arxiv.org/pdf/2610.16480#page=8)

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
    <tr><td><strong><a href="results/csp/pxrd_bench/exact_counts/">Crystalla</a></strong></td><td><strong>83.52</strong></td><td><strong>96.15</strong></td><td><strong>20.47</strong></td><td><strong>51.46</strong></td><td><strong>82.96</strong></td><td><strong>95.52</strong></td></tr>
  </tbody>
  <tbody>
    <tr><th colspan="7" scope="rowgroup" align="left">Elements + N</th></tr>
    <tr><td>XRDiff</td><td>21.89</td><td>49.57</td><td>0.59</td><td>4.49</td><td>24.02</td><td>51.39</td></tr>
    <tr><td>Bragglite</td><td><ins>54.46</ins></td><td><ins>80.01</ins></td><td><ins>4.08</ins></td><td><ins>13.86</ins></td><td><ins>57.27</ins></td><td><ins>82.13</ins></td></tr>
    <tr><td><strong><a href="results/csp/pxrd_bench/elementset_n/">Crystalla</a></strong></td><td><strong>80.72</strong></td><td><strong>94.61</strong></td><td><strong>16.26</strong></td><td><strong>42.21</strong></td><td><strong>79.63</strong></td><td><strong>93.87</strong></td></tr>
  </tbody>
</table>

## De novo generation

### MP-20

The benchmark evaluates 10,000 generated crystals per model. The Crystalite row reports the published means. wdist-ρ and wdist N-ary are Wasserstein distances for mass density and the number of distinct elements per crystal. **Bold** marks the best value per column and <ins>underlining</ins> marks the runner-up. [Crystalite v2, Table 2](https://arxiv.org/pdf/2604.02270v2#page=10)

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
    <tr><td><strong><a href="results/dng/mp20/table2.json">Crystalla (300k)</a></strong></td><td>99.55</td><td>81.49</td><td><ins>97.82</ins></td><td>86.73</td><td>85.65</td><td>56.55</td><td><ins>42.68</ins></td><td><ins>0.0875</ins></td><td>0.1158</td><td><strong>6.4</strong></td></tr>
  </tbody>
</table>

Sampling times use standard inference. Crystalite also reports 5.14 s/1k with optimized BF16 inference. [Crystalite timing protocol](https://arxiv.org/pdf/2604.02270v2#page=9)

All 10,000 generated structures completed 200 steps of NequIP-OAM-L relaxation with FIRE and a Fréchet cell filter. [Evaluation results](results/dng/mp20/table2.json)

### Reproduce the DNG benchmark

The evaluator uses the bundled Crystalite routines and the original MP-20 CSVs under `data/mp20/raw/`. The relaxation checkpoint is in `checkpoints/relaxation/`. Set the phase diagram path for the evaluation dataset. [Crystalite evaluator revision](https://github.com/joshrosie/crystalite/tree/7a51c612038927a999115c9bbae95baf9bdfde87)

```bash
out=output/dng/benchmark
python -m crystalla.dng.sample --checkpoint checkpoints/mp20-dng-unconditional.pt \
  --output "$out" --samples 10000
python -m crystalla.dng.evaluate quality --samples "$out/generated.npz" \
  --data-root data/mp20 --output "$out"
python -m crystalla.dng.evaluate relax --samples "$out/generated.npz" \
  --phase-diagram data/crystalite/2023-02-07-ppd-mp.pkl \
  --nequip checkpoints/relaxation/nequip-oam-l-*.nequip.pt2 --devices 0 1 2 3 --batch-size 64 --output "$out"
```

### MIT License

Crystalla is distributed under the [MIT License](LICENSE).
