# FIBiG

Python code for the numerical experiments of the paper

> K. Janngam and S. Suantai, *A FISTA-type inertial method with adaptive weights and a multiplier step for convex bilevel optimization*, 2026.

FIBiG is an inertial proximal gradient method for convex bilevel problems of the form

$$\min_x \ \varphi(x) \quad \text{subject to} \quad x \in \arg\min_u \ f(u) + g(u),$$

where $\varphi$ is strongly convex, $f$ is smooth and convex, and $g$ is convex with a simple proximal operator. The weight of $\varphi$ is computed during the iteration. If $f(x)=\frac12\mathrm{dist}(Ax,K)^2$ with a closed convex set $K$, the method uses a multiplier step. The method is the function `fibig` in `code/methods.py`. The same file contains the methods that it is compared with.

## Usage

The code needs Python 3.13.

```bash
pip install -r requirements.txt
python code/make_outputs.py
```

The second command makes the figures and tables of Section 6 from the stored results and writes them to `results/paper/`. It takes about 10 seconds. To run the experiments again:

```bash
python code/run.py new_results --workers 8
python code/make_outputs.py --results new_results --out new_results/paper
```

A single problem is selected with, for example, `--only images coins 100`. The tests are run with `python -m pytest code/tests`.

## Files

- `code/methods.py`: FIBiG and the other methods
- `code/problems.py`: the example in $L^2(0,1)$, image restoration and maximum margin classification
- `code/run.py`, `code/make_outputs.py`: the experiments, and the tables and figures
- `code/development.py`: the choice of the parameters of FIBiG on separate problems
- `results/`: stored results, tables and figures
- `NOTES.md`: all results, parameters, choice of the test problems and the format of the files

## Data

The images are part of scikit-image and the digits are part of scikit-learn. The [Heart Disease](https://doi.org/10.24432/C52P4X) and [Ionosphere](https://doi.org/10.24432/C5W01B) data are from the UCI Machine Learning Repository (CC BY 4.0) and are included in `data/`.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{janngam2026fibig,
  author = {Janngam, Kobkoon and Suantai, Suthep},
  title  = {A FISTA-type inertial method with adaptive weights and a multiplier step for convex bilevel optimization},
  year   = {2026},
  note   = {Manuscript}
}
```

The code is archived at https://doi.org/10.5281/zenodo.25634004.

## License

MIT, see `LICENSE`. The data keep the licenses of their sources.
