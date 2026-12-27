# Notes on the experiments

## Content

| File or folder | Content |
|---|---|
| `code/methods.py` | FIBiG (Algorithm 1, function `fibig`) and the compared methods, with the source of every parameter value |
| `code/problems.py` | Example 3.1, image restoration, classification, their solutions and the checks of the solutions and of assumption (A4) |
| `code/run.py` | Runs all methods on the 62 instances |
| `code/make_outputs.py` | Tables, figures and all mean values |
| `code/development.py` | The development problems and the settings of FIBiG that were compared on them |
| `code/tests/` | Tests |
| `results/runs/` | One JSON file for each instance, the images of the first run (`images_*.npz`) and the software versions |
| `results/paper/` | Output of `make_outputs.py`. `evaluations.json` has all mean values |
| `results/development.json` | Results on the development problems |
| `data/` | The two UCI data files |

## Tables and figures

`python code/make_outputs.py` writes them into `results/paper/`.

| Paper | File |
|---|---|
| Table 1 (parameters) | written by hand from `code/methods.py` |
| Table 2 (evaluations) | `tab_main.tex` |
| Table 3 (effect of the multiplier step) | `tab_ablation.tex` |
| Figures 1, 2, 3, 4 | `fig_example.pdf`, `fig_images.pdf`, `fig_restored.pdf`, `fig_classification.pdf` |

## Measure

One evaluation is one product with A and one product with its adjoint. All products are counted, their number is divided by two and rounded up. Trial steps of the backtracking are counted. Gradients of the upper level objective and proximal steps are not counted. The tables give the number of evaluations after which the relative error stays below the tolerance until the end of the run. The budget is 10000 evaluations. The means are geometric means. A run that does not reach the tolerance enters with 10000, and the mean is marked with `>`.

## Results

All numbers are from one run of the final code. No instance was left out, and no run was repeated.

### Means over the instances of a class (2, 30 and 30 instances)

| | example 1e-1 | 1e-2 | 1e-3 | images 1e-1 | 1e-2 | 1e-3 | classification 1e-1 | 1e-2 | 1e-3 |
|---|---|---|---|---|---|---|---|---|---|
| BiG-SAM | 6420 | >10000 | >10000 | 24 | 148 | 1655 | >5464 | >10000 | >10000 |
| Bi-FPG | 80 | 393 | 1772 | 13 | 93 | 459 | 1172 | 4283 | >10000 |
| IR-VFISTA | 8 | 31 | 111 | 13 | 54 | 203 | 249 | 839 | 2748 |
| Malitsky | 6 | 16 | 43 | 13 | 39 | 78 | 147 | 558 | 1809 |
| FIBiG, theta = 0 | 27 | 86 | 256 | 8.2 | 51 | 376 | 330 | 996 | 3104 |
| FIBiG | 13 | 18 | 24 | 8.5 | 27 | 69 | 131 | 208 | 344 |

FIBiG has the smallest mean in 7 of the 9 columns. In the example the method of Malitsky needs fewer evaluations for 1e-1 (6 against 13) and for 1e-2 (16 against 18), and IR-VFISTA needs fewer for 1e-1 (8 against 13). In image restoration FIBiG without the multiplier step is slightly faster than with it for 1e-1. The geometric mean of the ratios of FIBiG to the best compared method over the 9 columns is 0.69. The multiplier step reduces the geometric mean of the 9 columns by 73 % (example 79 %, images 54 %, classification 79 %).

Number of instances in which FIBiG needs the fewest evaluations of all compared methods (174 of 186 in total):

| | 1e-1 | 1e-2 | 1e-3 |
|---|---|---|---|
| example | 0 of 2 | 0 of 2 | 2 of 2 |
| images | 30 of 30 | 30 of 30 | 26 of 30 |
| classification | 26 of 30 | 30 of 30 | 30 of 30 |

### Single problems: evaluations to 1e-1 / 1e-2 / 1e-3

| | BiG-SAM | Bi-FPG | IR-VFISTA | Malitsky | FIBiG, theta = 0 | FIBiG |
|---|---|---|---|---|---|---|
| example, 1000 cells | 6432 / >10000 / >10000 | 80 / 393 / 1772 | 8 / 31 / 111 | 6 / 16 / 43 | 27 / 86 / 256 | 13 / 18 / 24 |
| example, 4000 cells | 6408 / >10000 / >10000 | 80 / 393 / 1772 | 8 / 31 / 111 | 6 / 16 / 43 | 27 / 86 / 256 | 13 / 18 / 24 |
| coins | 24 / 190 / 2007 | 13 / 94 / 462 | 13 / 63 / 224 | 13 / 38 / 77 | 8.2 / 69 / 427 | 8.5 / 26 / 64 |
| coffee | 23 / 153 / 2001 | 13 / 89 / 445 | 13 / 55 / 228 | 12 / 41 / 80 | 8.2 / 53 / 437 | 8 / 26 / 80 |
| chelsea | 23 / 111 / 1130 | 14 / 95 / 469 | 12 / 45 / 164 | 13 / 39 / 78 | 8.2 / 36 / 285 | 8.9 / 27 / 63 |
| heart | 4079 / >10000 / >10000 | 1114 / 4053 / >10000 | 224 / 750 / 2483 | 134 / 543 / 1740 | 342 / 1075 / 3423 | 132 / 201 / 363 |
| ionosphere | >9934 / >10000 / >10000 | 1255 / 4623 / >10000 | 355 / 1201 / 3922 | 204 / 769 / 2633 | 430 / 1293 / 3976 | 177 / 296 / 481 |
| digits | 4025 / >10000 / >10000 | 1152 / 4193 / >10000 | 194 / 656 / 2131 | 116 / 416 / 1291 | 243 / 711 / 2198 | 96 / 151 / 232 |

### Smaller errors, 1e-4 and 1e-5, not shown in the paper

| | example 1e-4 | 1e-5 | images 1e-4 | 1e-5 | classification 1e-4 | 1e-5 |
|---|---|---|---|---|---|---|
| BiG-SAM | >10000 | >10000 | >10000 | >10000 | >10000 | >10000 |
| Bi-FPG | 8061 | >10000 | 2075 | >9512 | >10000 | >10000 |
| IR-VFISTA | 367 | 1173 | 697 | 2345 | >8288 | >10000 |
| Malitsky | 120 | 346 | 130 | 192 | 4917 | >9286 |
| FIBiG, theta = 0 | 767 | 2375 | 1485 | 5078 | >8787 | >10000 |
| FIBiG | 37 | 56 | 153 | 279 | 561 | 941 |

In image restoration the method of Malitsky needs fewer evaluations than FIBiG for these two tolerances (130 against 153, and 192 against 279). In the other two classes FIBiG needs the fewest.

### Computing time

Seconds for 1000 evaluations, geometric means over the instances. The times were measured with 30 processes on one node, and single values vary.

| | BiG-SAM | Bi-FPG | IR-VFISTA | Malitsky | FIBiG, theta = 0 | FIBiG |
|---|---|---|---|---|---|---|
| example, 1000 cells | 0.025 | 0.023 | 0.027 | 0.034 | 0.047 | 0.044 |
| example, 4000 cells | 0.035 | 0.032 | 0.037 | 0.045 | 0.053 | 0.054 |
| coins | 2.430 | 2.678 | 2.532 | 2.546 | 3.654 | 4.518 |
| coffee | 1.694 | 2.185 | 3.282 | 2.670 | 4.561 | 5.058 |
| chelsea | 2.068 | 2.576 | 2.710 | 2.691 | 3.526 | 4.821 |
| heart | 0.107 | 0.097 | 0.093 | 0.101 | 0.160 | 0.165 |
| ionosphere | 0.116 | 0.118 | 0.119 | 0.105 | 0.169 | 0.187 |
| digits | 2.318 | 2.893 | 4.766 | 4.395 | 8.186 | 12.187 |

One evaluation of FIBiG takes 1.5 to 2.6 times as long as one of IR-VFISTA in these measurements, because the step size test needs further vector operations.

## Parameters

- **FIBiG.** delta = 0.3 and theta = 0.65 for all problems. They were chosen on ten development problems: Example 3.1 with 400 cells and a variant of it, the images camera and moon, and the breast cancer and wine data of scikit-learn. None of them is used in the paper. Three pairs with delta + theta = 0.95 and two rules for the first weight were compared by the number of columns with the smallest mean, and then by the geometric mean of the nine columns. The rule of the paper is alpha_1 = 1/(mu c_0). The other one was alpha_1 = (1-delta)/(delta mu c_0) for phi_1 = 0. Earlier versions of the method were compared on the same development problems. The results of the last comparison are below and in `results/development.json`. `python code/development.py` computes them again for the rule of the paper.
- **First weight for images.** The bound s/c_0 is active, so that alpha_1 is smaller than 1/(mu c_0).
- **IR-VFISTA.** Its paper does not print the weights of the experiments. The exponent 1.9 follows from the best rates given there. The factor 3 was chosen on development problems from 0.1, 0.3, 1, 3 and 10.
- **Method of Malitsky.** tau_0 = 1 for the function (phi+g)/sigma as in its paper, which contains no experiments. In image restoration the proximal operator of phi+g has no closed form. Then the smooth part enters with a gradient step, and 1/tau_0 has to be larger than the Lipschitz constant L_h of its gradient. We take tau_0 = 1/(2 L_h), which is our choice. Other values were compared on the development images. The geometric means for 1e-1 / 1e-2 / 1e-3 are 29 / 94 / 183 for 3/(13 L_h), 14 / 43 / 83 for 1/(2 L_h), 12 / 29 / 54 for 3/(4 L_h) and 22 / 54 / 87 for 10/(11 L_h). FIBiG needs 8.5 / 27 / 64 there. With 3/(4 L_h) the method of Malitsky needs fewer evaluations than FIBiG for 1e-3.
- **Classification.** The fourth method is the accelerated method of Chambolle and Pock with the projection onto the polar cone in the dual step and the same step size rule.
- **Bi-FPG.** The values of Section 5.2 of its paper, with the exponent 1.9 from the interval used there.
- **BiG-SAM.** The values used by Shehu, Vuong and Zemkoho (2021).

### Last comparison on the development problems

| | example 1e-1 | 1e-2 | 1e-3 | images 1e-1 | 1e-2 | 1e-3 | classification 1e-1 | 1e-2 | 1e-3 |
|---|---|---|---|---|---|---|---|---|---|
| Bi-FPG | 61 | 336 | 1620 | 13 | 94 | 461 | 630 | 2307 | - |
| BiG-SAM | 1795 | - | - | 23 | 119 | 1164 | - | - | - |
| FIBiG, delta = 0.1, theta = 0.85 | 14 | 20 | 25 | 9.7 | 24 | 66 | 112 | 166 | 200 |
| FIBiG, delta = 0.1, theta = 0.85, larger first weight | 25 | 35 | 41 | 9.7 | 24 | 66 | 156 | 217 | 254 |
| FIBiG, delta = 0.2, theta = 0.75 | 14 | 19 | 25 | 9.2 | 25 | 63 | 87 | 124 | 153 |
| FIBiG, delta = 0.2, theta = 0.75, larger first weight | 18 | 24 | 29 | 9.2 | 25 | 63 | 108 | 148 | 182 |
| FIBiG, delta = 0.3, theta = 0.65 | 14 | 19 | 26 | 8.5 | 27 | 64 | 76 | 107 | 160 |
| FIBiG, delta = 0.3, theta = 0.65, larger first weight | 15 | 20 | 27 | 8.5 | 27 | 64 | 89 | 123 | 180 |
| IR-VFISTA | 11 | 40 | 139 | 12 | 47 | 167 | 173 | 579 | 1894 |
| Malitsky | 6 | 16 | 44 | 14 | 43 | 83 | 99 | 373 | 1231 |

## Choice of the test problems

The blur, the noise, the share of missing pixels, the factor 1/20 of the quadratic term and the random features were fixed for the first version of this code after preliminary runs on small problems. The results of a former version of FIBiG and of some other methods were known at that time, so the choice of these settings may favor FIBiG. They were not changed since then. The images and data sets are those of the first version. The masks, the noise, the splits and the random features of the present results were drawn with new seeds (100 to 109).

## Checks of the instances

The solution of the example is known. For the images it is computed with the interior point solver Clarabel, and the residual of the optimality condition gives an upper bound of its relative error. For classification the bound comes from the duality gap. The largest bound is 1.2e-06. Assumption (A4) requires that A x* belongs to K. The largest relative distance is 1.4e-11. Both values are stored for every instance in `info`.

## Running the experiments again

```bash
python code/run.py new_results --only images coins 100
python code/run.py new_results --workers 8
python code/make_outputs.py --results new_results --out new_results/paper
```

The first command runs one instance. All instances took 18 minutes with 30 processes on a server under Linux. The digits data are the largest problems.

With other versions of the libraries the last digits change, and the numbers of evaluations can change by one or two. In classification the starting point is zero. Then the second trial step in the first iteration gives equality in the step size test, and the rounding error decides whether it is accepted.

## Format of the files

`stay` has the evaluations to 1e-1, 1e-2, 1e-3, 1e-4 and 1e-5 (`null`: not reached). `trace` has the rows [relative error, lower level gap, PSNR or test accuracy in percent] at the evaluation numbers in `grid`. `rejected` is the difference between evaluations and iterations of FIBiG after 30, 100 and 1000 evaluations. `chelsea` is the image Cat.

## Data

| Data | Source | License |
|---|---|---|
| Heart | UCI Machine Learning Repository, [Heart Disease](https://doi.org/10.24432/C52P4X), file `processed.cleveland.data` | CC BY 4.0 |
| Ionosphere | UCI Machine Learning Repository, [Ionosphere](https://doi.org/10.24432/C5W01B), file `ionosphere.data` | CC BY 4.0 |
| Digits, breast cancer, wine | included in scikit-learn, not copied here | see scikit-learn |
| Coins | included in scikit-image, from the Brooklyn Museum | no known copyright restrictions |
| Coffee | included in scikit-image, photograph by Rachel Michetti | CC0 |
| Cat (`chelsea`) | included in scikit-image, photograph by Stefan van der Walt | CC0 |
| Camera, moon | included in scikit-image, not copied here | see scikit-image |

The files `images_*.npz` contain the first three images, cropped and scaled to 128x128 pixels, and restored versions of them.

## Changes in version 2.0.0

The weights are computed during the iteration, a multiplier step is added, and a part of the upper level objective can enter by its proximal operator. The compared methods, the measure and the random seeds are new.
