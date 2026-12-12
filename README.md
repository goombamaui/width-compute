# Provably Increasing Width Reduces Compute for Training

Code for the MIT 9.520 (Fall 2026) final project by Neil Krishnan and Aarush Vailaya.

- `width-compute-colab.ipynb`: a small reproducible experiment, runnable in Google Colab.
- `figures/width_work.py`: Figure 1 (population-flow work against width). Needs the archived run data, which is not included; set `WIDTH_ARCHIVE` to its folder.
- `figures/fresh_width.py`: Figure 2 (finite-data SGD, correlation, d=128). Run `python figures/fresh_width.py data/fresh-figure-data.csv out.pdf`.
- `figures/cifar_width.py`: Figure 3 (CIFAR-10 compute to target). Reads the raw training traces, which are not included; `data/cifar-width-endpoints.csv` holds the plotted endpoints.
