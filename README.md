# Conceptual Views of Neural Networks on Sleep-Debt Data

Post-hoc, **global** interpretation of a small MLP through Formal Concept Analysis (FCA), following
Hirth & Hanika, *Conceptual Views of Neural Networks: A Framework for Neuro-Symbolic Analysis*
([arXiv:2209.13517](https://arxiv.org/abs/2209.13517)).

The last hidden layer of a pretrained network is turned into a pair of objects:

- **Object View** `O` (|G|×|N|): activations of the last hidden layer for every object;
- **Class View** `W` (|C|×|N|): weights of the output layer.

Both are binarised by *dichotomic scaling* into a **symbolic conceptual view** `(O_D, W_D)`: a pair of
formal contexts with attributes `n_j` / `¬n_j`. On this symbolic view we build concept lattices, mine
implications, and relate neurons to human-readable features with subgroup discovery. No retraining
of the network is needed.

Everything lives in one notebook: [`digital_insomnia_CV.ipynb`](digital_insomnia_CV.ipynb).

## Task and data

- **Dataset:** [Digital Insomnia: Screen Habits & Sleep](https://www.kaggle.com/datasets/beamhonor0911/digital-insomnia-screen-habits-sleep)
  (Kaggle, `sleep_debt_screen_time.csv`): 8,500 rows, 21 features after dropping `user_id`
  (16 numeric, 5 categorical).
- **Target:** `sleep_debt_category`, four ordered classes. The classes are strongly imbalanced:

  | No Debt | Mild | Moderate | Severe |
  |--------:|-----:|---------:|-------:|
  | 1,721 | 4,393 | 2,361 | **25** |

  `Severe` is only 0.3% of the data (about 5 objects in the test split). It is kept on purpose: the goal is
  to cover all possible classes, so class-balanced metrics are used throughout. In practice the networks
  (almost) never predict it, see "Black-box models" below for what this means for the numbers.
- **Preprocessing:**
  - `bedtime_hour` is circular (23:00 and 01:00 are close), so it is rescaled as `(bedtime_hour + 6) % 24`.
    On the new axis `0` = 18:00 and `6` = 00:00. This removes the artificial split at midnight and made
    the data noticeably cleaner. All `bedtime_hour` conditions in the subgroup-discovery tables below
    use the rescaled axis.
  - Numeric features: median imputation + standardisation. Categorical features: one-hot (36 input dimensions).
  - Stratified 80/20 split (6,800 train / 1,700 test), `random_state = 49`.

## Pipeline

| Stage | What happens |
|---|---|
| EDA | class balance, feature distributions, Spearman correlations, bedtime rescaling |
| Black box | MLP `36 → 64 → 16 → 4`, trained for 4 last-hidden-layer activations: **tanh**, ReLU, Swish (SiLU), linear. Full-batch Adam (lr 1e-2, weight decay 1e-4, 200 epochs), seed 49 |
| Views | `O` (16 neurons) and `W` (4×16); the notebook asserts `O·Wᵀ + b` equals the network logits |
| Symbolic view | dichotomic scaling, threshold study `δ_O, δ_W ∈ {0, mean, median}` × activation |
| Quality of the view | class separation in `W_D`; SV-Fid (fidelity of 1-NN and decision-tree trained on `O_D`) plus cosine 1-NN in the many-valued view |
| Baselines | kNN, LogReg, SVM, DT, RF, XGBoost trained on the raw inputs to mimic the network; LIME for local explanations |
| Lattice | concept mining with `caspailleur`, constrained by min support and Δ-stability, then selected by purity; lattice drawn with `fcapy` |
| Stability | three axes: retraining, threshold perturbation, bootstrap of objects |
| Rules | canonical implication basis (`caspailleur`); subgroup discovery with `pysubgroup` in both directions (features→neurons, neurons→features) |

Fidelity is always measured against the **network's predictions**, not the ground truth.
*Weighted fidelity* is balanced accuracy of the surrogate w.r.t. the network's labels (every class counts
equally), and *unweighted fidelity* is plain agreement with them. Classes that the network never
predicts do not enter weighted fidelity at all.

## Reproducing the results

### 1. Environment

Python **3.12+** is required (the notebook uses nested same-type quotes inside f-strings).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data

Download the dataset with the Kaggle CLI (needs an API token in `~/.kaggle/kaggle.json`) or manually from the page above:

```bash
kaggle datasets download -d beamhonor0911/digital-insomnia-screen-habits-sleep \
       --unzip -p digital-insomnia-screen-habits-sleep
```

The notebook expects `digital-insomnia-screen-habits-sleep/sleep_debt_screen_time.csv` next to it
(`CFG["csv_path"]`).

### 3. Run

```bash
jupyter nbconvert --to notebook --execute --inplace digital_insomnia_CV.ipynb
# or open the notebook and use "Restart & Run All"
```

Runs on CPU in minutes (the 20 retrainings of the stability study took about 20 s in the original run).
Seed, split and all hyperparameters are set in the first cell (`SEED`, `CFG`, `CHOSEN`).

### 4. Outputs

```
results/class_separation_best_deltas.csv         class separation at the best thresholds
results/concept_lattice_purity_0.9.png           lattice fragment (purity >= 0.9)
results/implications.csv                         canonical implications, min support 900
results/sd_features_to_neurons.csv               subgroup discovery: features -> neurons
results/sd_neurons_to_features.csv               subgroup discovery: neurons -> features
```

The `results/` folder is created automatically.

## Main results

All numbers are on the 1,700-object test split unless stated otherwise. The chosen network for the
lattice and rule analysis is the **tanh** one (`CHOSEN = "tanh"`), with `δ_O = 0` as the paper recommends.

### Black-box models

| Last-layer activation | Train bal. acc. | Test bal. acc. | Train macro-F1 | Test macro-F1 |
|---|---:|---:|---:|---:|
| tanh | 0.750 | 0.661 | 0.748 | 0.658 |
| ReLU | 0.869 | 0.698 | 0.907 | 0.736 |
| Swish | 0.920 | 0.781 | 0.947 | 0.806 |
| linear | 0.743 | 0.642 | 0.783 | 0.681 |

Predicted classes on the test split (the network's own labels `f_te`, which all fidelity numbers refer to):

| Activation | No Debt | Mild | Moderate | Severe |
|---|---:|---:|---:|---:|
| tanh | 354 | 866 | 480 | **0** |
| ReLU | 314 | 902 | 483 | 1 |
| Swish | 342 | 887 | 468 | 3 |
| linear | 312 | 918 | 469 | 1 |

What this means for the numbers below:

- The tanh network never predicts `Severe`. Its test balanced accuracy is therefore capped at 0.75, and its
  weighted fidelity effectively averages over three classes. The `Severe` row of `W_D` belongs to an output
  that the network does not use, so "Severe is separated from the other classes" should not be read as
  a substantive result.
- For the other activations `Severe` is represented by 1 to 3 test objects, and it gets a full 1/4 weight in
  weighted fidelity. A single missed object moves such a number by up to 25 points, so the weighted
  comparison across activations is partly driven by this class. Unweighted fidelity is reported next to
  it for that reason.
- The tanh network is the least accurate of the nonlinear ones. This is not a problem for the symbolic
  analysis: fidelity is measured against the network, not against the labels.

### Object view statistics (train)

| Activation | share of `O > 0` | share of `O = 0` | mean | std |
|---|---:|---:|---:|---:|
| tanh | 0.516 | 0.000 | 0.029 | 0.872 |
| ReLU | 0.615 | 0.385 | 3.412 | 3.638 |
| Swish | 0.672 | 0.000 | 3.376 | 3.437 |
| linear | 0.585 | 0.000 | 0.966 | 3.684 |

Tanh gives an almost even positive/negative split at `δ = 0`, so `n_j` and `¬n_j` both carry information.
For ReLU, 38.5% of all activations are exactly zero, and the activations are non-negative, which makes
the negated attributes uninformative.

### Class separation and SV-Fid: activation × δ_O

Each cell shows weighted / unweighted fidelity (w.r.t. the network's predictions). Class separation was
perfect for **every** configuration (all four classes have distinct rows in `W_D`, `unique_frac = 1.0`;
minimum pairwise Hamming distance 8–16 of 32 attributes). `1-NN` (Hamming) and `DT` (depth 5) are trained on
`O_D`. `cos` is the cosine 1-NN between the raw `O` and `W`: it works on the real-valued view and never
binarises anything, so δ does not enter it and the same value repeats in every row of an activation. It is the
reference for how faithful the many-valued view is before the information loss of scaling.

| Activation | δ_O | 1-NN (w / unw) | DT (w / unw) | cos (w / unw) |
|---|---|---:|---:|---:|
| **tanh** | **0** | **0.985 / 0.978** | **0.983 / 0.981** | 0.993 / 0.996 |
| tanh | mean | 0.909 / 0.908 | 0.912 / 0.912 | 0.993 / 0.996 |
| tanh | median | 0.828 / 0.843 | 0.830 / 0.848 | 0.993 / 0.996 |
| swish | 0 | 0.579 / 0.780 | 0.590 / 0.786 | 0.931 / 0.929 |
| swish | mean | 0.636 / 0.849 | 0.643 / 0.860 | 0.931 / 0.929 |
| swish | median | 0.746 / 0.799 | 0.628 / 0.843 | 0.931 / 0.929 |
| ReLU | 0 | 0.549 / 0.321 | 0.589 / 0.613 | 0.429 / 0.734 |
| ReLU | mean | 0.562 / 0.704 | 0.607 / 0.768 | 0.429 / 0.734 |
| ReLU | median | 0.377 / 0.658 | 0.605 / 0.752 | 0.429 / 0.734 |
| linear | 0 | 0.651 / 0.789 | 0.640 / 0.825 | 0.497 / 0.785 |
| linear | mean | 0.568 / 0.719 | 0.607 / 0.708 | 0.497 / 0.785 |
| linear | median | 0.477 / 0.630 | 0.604 / 0.736 | 0.497 / 0.785 |

- Tanh with `δ_O = 0` is the clear winner on both metrics (0.985 / 0.978 for 1-NN, 0.983 / 0.981 for DT) and
  the only activation where the symbolic view is almost as faithful as the continuous one (cos 0.993 / 0.996).
- For Swish the many-valued view is faithful (cos 0.93), but binarisation loses much of it. The best
  `δ_O` depends on the metric: median by weighted 1-NN, mean by unweighted fidelity. ReLU is clearly worse
  than tanh at every threshold (best unweighted 1-NN 0.704 at the mean). It is the case where `δ = 0` is
  worst (unweighted 1-NN 0.321), as expected for non-negative activations. So `δ = 0` is **not** a universally good
  choice, and the threshold has to be studied per activation.
- For ReLU and linear the weighted and unweighted numbers differ a lot, because of the 1 object of the
  `Severe` class in their predictions (see above). Differences in the weighted columns between these
  activations should be read with that in mind.
- `δ_W` does not influence the object-based fidelities. It only changes `W_D` (class separation). For tanh,
  `δ_W = mean` and `δ_W = median` give identical metrics (same fidelity, same minimum Hamming distance 16 of 32),
  so the choice between them is arbitrary. The lattice and rule analysis uses `δ_W = median`.
- Best `δ_O` per activation (maximal mean of weighted 1-NN and DT SV-Fid): tanh 0, ReLU mean, Swish median, linear 0.

### Comparison with standard surrogates (weighted fidelity)

Surrogates are trained on the same preprocessed 36-dimensional input as the network (16 standardised numeric
features + 20 one-hot columns) to imitate the network's labels. All values are weighted
fidelity (unweighted values of the `SV-*` columns are in the table above). The `SV-*` columns use `δ_O = 0`.

| Activation | kNN | LogReg | SVM | DT | RF | XGB | SV-1NN | SV-DT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **tanh** | 0.613 | 0.795 | 0.821 | 0.874 | 0.869 | 0.876 | **0.985** | **0.983** |
| ReLU | 0.459 | 0.878 | 0.649 | 0.911 | 0.647 | 0.677 | 0.549 | 0.589 |
| Swish | 0.449 | 0.689 | 0.619 | 0.763 | 0.670 | 0.773 | 0.579 | 0.590 |
| linear | 0.484 | 0.737 | 0.704 | 0.899 | 0.634 | 0.716 | 0.651 | 0.640 |

For tanh the symbolic view beats all six standard surrogates by about 10 points. This comparison is
not entirely like-for-like: the symbolic surrogates see the network's hidden activations, while the
standard ones see only the inputs. For the other three activations the symbolic view with `δ_O = 0`
is not competitive, and a depth-5 decision tree on the raw inputs mimics ReLU and linear networks better.

### Lattice fragment (tanh, δ_O = 0)

Concepts were mined on `O_D` (6,800 objects × 32 attributes) with `caspailleur.mine_concepts`.
A small grid over `min_support ∈ {25, 500, 1000}` × `min_delta_stability ∈ {100, 200, 250, 300, 400}`
gave 17–43 concepts with mean purity 0.72–0.77 and coverage 0.95–1.00, so the fragment stays small under all of these settings.

Chosen setting: `min_support = 25`, `min_delta_stability = 250`.

| Stage | Concepts | Mean intent size | Mean purity | Coverage |
|---|---:|---:|---:|---:|
| Mined fragment | 37 | 9.65 | 0.756 | 1.000 |
| Pure concepts only (purity ≥ 0.90) | 12 | 15.33 | 1.000 | 0.889 |

Purity is w.r.t. the network's predicted class. Purity selection (α-weak selection) trades coverage for
cleanliness; the notebook sweeps α from 0.70 to 0.95:

| α | Concepts | Coverage | Mean intent size |
|---:|---:|---:|---:|
| 0.95 | 12 | 0.889 | 15.33 |
| 0.90 | 12 | 0.889 | 15.33 |
| 0.85 | 13 | 0.925 | 14.69 |
| 0.80 | 15 | 0.925 | 13.80 |
| 0.75 | 17 | 0.931 | 13.18 |
| 0.70 | 19 | 0.972 | 12.58 |

The lattice of the 12 pure concepts (plus top and bottom; nodes coloured by dominant class, labelled
with new intent, support and purity) is saved as `results/concept_lattice_purity_0.9.png`:

![Concept lattice fragment, purity >= 0.9](results/concept_lattice_purity_0.9.png)

### Implications

Canonical basis of the full context, `min_support = 900` (13.2% of objects): **177 implications**
(`results/implications.csv`). Strongest ones:

| Premise | Conclusion | Support |
|---|---|---:|
| `n3` | `¬n2` | 0.721 |
| `n13` | `¬n2` | 0.718 |
| `¬n14` | `¬n2` | 0.718 |
| `n8` | `¬n2` | 0.713 |
| `¬n12` | `¬n2` | 0.704 |
| `n5, n7, n9, ¬n10` | `¬n0` | 0.572 |

The top implications all conclude `¬n2`: whenever one of the "long-sleep" neurons `n3, n8, n13` fires, neuron 2 is silent.

### Stability

| Axis | Setting | Result |
|---|---|---|
| Training | 20 retrainings with different seeds; Pearson correlation of pairwise Hamming distances, compared to the base model | `W_D`: 0.877 ± 0.123; `O_D` (1000 random objects): 0.946 ± 0.027 |
| Threshold | `δ_O` shifted by −0.10, −0.05, +0.05, +0.10 | Jaccard of pure-concept intents: 0.800 / 0.923 / 1.000 / 1.000 (mean 0.931); \|ΔFid\| of 1-NN: 0.002–0.005 |
| Subsample | 20 random 80% subsamples of train | Jaccard of pure-concept intents: 0.833 ± 0.053 |

Neurons are not aligned across retrained networks, so the training-stability check compares
*distance structure* instead of intents.

### Subgroup discovery: neurons in human terms

Background knowledge `S_M` = 36 binary features (numeric features thresholded at the training median,
one-hot categoricals). `pysubgroup`, beam search (width 15), depth 3, WRAcc quality. Rules are mined in
both directions. Below, for every neuron the best single-feature rule is shown (Jaccard ≥ 0.55), sorted by Jaccard.

**Features → neurons**

| Rule | WRAcc | Support | Confidence | Jaccard |
|---|---:|---:|---:|---:|
| `total_sleep_hours ≤ 6.8` → `n9` active | 0.2011 | 0.500 | 0.993 | 0.835 |
| `total_sleep_hours > 6.8` → `n4` active | 0.1948 | 0.500 | 0.913 | 0.805 |
| `total_sleep_hours ≤ 6.8` → `n5` active | 0.1015 | 0.500 | 0.992 | 0.625 |
| `total_sleep_hours ≤ 6.8` → `n7` active | 0.0989 | 0.500 | 0.993 | 0.622 |
| `total_sleep_hours ≤ 6.8` → `n11` active | 0.0989 | 0.500 | 0.992 | 0.621 |
| `total_sleep_hours > 6.8` → `n3` active | 0.1020 | 0.500 | 0.925 | 0.610 |
| `total_sleep_hours > 6.8` → `n8` active | 0.1020 | 0.500 | 0.917 | 0.608 |
| `total_sleep_hours > 6.8` → `n13` active | 0.0997 | 0.500 | 0.917 | 0.604 |
| `total_sleep_hours ≤ 6.8` → `n15` active | 0.0707 | 0.500 | 0.982 | 0.578 |
| `age > 27` → `n6` active | 0.1023 | 0.538 | 0.705 | 0.563 |

**Neurons → features**

| Rule | WRAcc | Support | Confidence | Jaccard |
|---|---:|---:|---:|---:|
| `n9` inactive → `total_sleep_hours > 6.8` | 0.2011 | 0.409 | 0.991 | 0.806 |
| `n4` inactive → `age > 27` | 0.1560 | 0.476 | 0.865 | 0.685 |
| `n5 ∧ n7 ∧ n9` active → `next_day_fatigue_score > 4.5` | 0.1227 | 0.574 | 0.714 | 0.617 |

Reading the neurons:

- **Short sleep** (`≤ 6.8 h`): `n9, n5, n7, n11, n15`, with confidence 0.98–0.99.
- **Long sleep** (`> 6.8 h`): `n4, n3, n8, n13`, with confidence 0.91–0.93.
- **Age:** `n6` fires for `age > 27` (confidence 0.705, so this link is much looser than the sleep ones).
- **Weak:** `n12` and `n14` are only loosely tied to short sleep combined with high next-day fatigue
  (confidence about 0.55).
- **No clear feature:** `n0, n1, n10` (best rule: long sleep, confidence about 0.40) and `n2` (best Jaccard 0.17).

Full tables: `results/sd_features_to_neurons.csv` and `results/sd_neurons_to_features.csv`.

### Activation paths for individual objects

For each test object: input, active neurons with the feature each neuron is tied to (from the subgroup tables
above; "no clear feature" if there is none), the concepts the object falls into, and LIME on the same input.
Neuron weights `w` are the weights of the output layer for the predicted class.

**Object #5: true = predicted = *No Debt* (p = 1.00).** Sleep 8.07 h, age 32, 2 awakenings, fatigue 3.25.

- Active neurons (8 of 16): `n0, n1, n3, n4, n6, n8, n10, n13`.
- Biggest contributions to *No Debt*:

  | Neuron | w | Tied to |
  |---|---:|---|
  | `n6` | +0.83 | `age > 27` (age 32: matches) |
  | `n1` | +0.81 | no clear feature |
  | `n10` | +0.78 | no clear feature |
  | `n0` | +0.74 | no clear feature |
  | `n8` | +0.47 | `total_sleep_hours > 6.8` (8.07: matches) |

  The other active neurons `n3, n4, n13` are also long-sleep neurons, so four of the eight active neurons say
  "long sleep".
- Concepts: 2 pure concepts, both with purity 1.00 for *No Debt* (support 1,178 and 857). Their intent is the
  8 active neurons plus the inactive `¬n2, ¬n5, ¬n7, ¬n9, ¬n11, ¬n12, ¬n14`, among which `n5, n7, n9, n11` are the
  short-sleep neurons.
- LIME: `total_sleep_hours` is the top feature (+0.66), then `age` (+0.18). The agreement is partial: both
  views see sleep and age, but the heaviest single neuron is the age neuron, whereas LIME ranks sleep far above age.
  In the lattice, sleep enters through the several neurons that jointly encode it.

**Object #0: true = predicted = *Moderate* (p = 0.99).** Sleep 5.04 h, age 37, fatigue 5.37.

- Active neurons (7 of 16): `n5, n7, n9, n11, n12, n14, n15`.
- Biggest contributions to *Moderate*: `n14` (+0.89) and `n12` (+0.79), both loosely tied to short sleep with
  high fatigue (5.37 > 4.5: matches), `n9` (+0.75), `n5` (+0.48), `n11` (+0.44), all short-sleep neurons (5.04 h: matches).
- Concepts: 4 pure concepts, purity 1.00 for *Moderate* (the largest has support 1,794). Active: the 7 neurons above;
  inactive: all long-sleep neurons `¬n3, ¬n8, ¬n13` and `¬n0, ¬n1, ¬n10, ¬n6`.
- LIME: `total_sleep_hours ≤ −0.69` standardised (+0.67), `age > 0.66` against (−0.22). Here the two explanations agree.

**Object #3: true = predicted = *Mild*, but both explanations are unsure (p = 0.91).** Sleep 7.76 h, age 24,
5 awakenings.

- Active neurons (9 of 16): `n3, n4, n5, n7, n8, n10, n11, n13, n15`.
- This is a mixed signal: long-sleep neurons (`n3, n4, n8, n13`) and short-sleep neurons (`n5, n7, n11, n15`) fire
  together. Biggest contributions to *Mild*: `n13` (+0.90, long sleep), `n11` (+0.76, short sleep), `n3` (+0.71, long sleep),
  `n8` (+0.69, long sleep), `n5` (+0.61, short sleep).
- Concepts: **none**. The intent of none of the 12 pure concepts is contained in the object's attributes, because
  its mix of long-sleep and short-sleep neurons does not match any of them.
- LIME: all weights are small (the largest is −0.20, and it is `total_sleep_hours` pushing *against* *Mild*), so
  there is no dominant feature.
- This is the kind of object the lattice cannot explain, and it is also the only one of the three with
  p < 0.95.

The notebook prints the same trace for one test object of each class (indices 5, 3, 0 and 335), with LIME next to it.
Object #335 is a true *Severe* that the network classifies as *Moderate* with p = 0.975; it falls into 3 pure *Moderate* concepts.

## Limitations

- One dataset, one architecture size (`16` last-layer neurons), one seed for the main analysis.
- `Severe` has 25 examples and the tanh network never predicts it (the others 1–3 times on test), so
  its row in `W_D` is not informative, and it does not appear in the lattice, implications or purity numbers,
  which are all defined through the network's predicted classes.
- The tanh network has the lowest accuracy of the nonlinear models, and its high fidelity says nothing about it being right.
- The lattice is built on the training objects only, and implications are not evaluated on the test split.
- Subgroup rules are descriptive statistics on the training split, with numeric features cut at the training median.

## Repository layout

```
.
├── digital_insomnia_CV.ipynb   # the full pipeline
├── requirements.txt
├── results/                    # CSV tables and lattice figure (created by the notebook)
└── README.md
```

## References

1. Hirth, J., Hanika, T. *Conceptual Views of Neural Networks: A Framework for Neuro-Symbolic Analysis.* arXiv:2209.13517.
2. Ganter, B., Wille, R. *Formal Concept Analysis: Mathematical Foundations.* Springer, 1999.
3. Kuznetsov, S. O., Makhalova, T. *On interestingness measures of formal concepts.* Information Sciences, 2018.
4. Libraries: [FCApy](https://github.com/EgorDudyrev/FCApy), [caspailleur](https://github.com/smartFCA/caspailleur),
   [pysubgroup](https://github.com/flemmerich/pysubgroup), [LIME](https://github.com/marcotcr/lime).
