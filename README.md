# PrivacyOptimization

Simulation code for the paper "Privacy of Local Cost Parameters in Event-Triggered Zero-Gradient-Sum Optimization".

## Contents

- `Simulation/model.py`: scalar ZGS simulator, instance generation, certificate and quantization arithmetic.
- `Simulation/privacy.py`: interval computation by cuts, LP verification, and observable-data routines.
- `Simulation/run.py`: reproduces the numerical results and writes `Simulation/results/`.
- `Simulation/links.py`, `Simulation/grid.py`, `Simulation/design.py`: additional checks reported in the paper.
- `Simulation/figures.py`: builds `intervals.pdf` and `trajectory.pdf`.
- `Simulation/verify_paper.py`: checks the results against the values reported in the manuscript.
- `Simulation/results/`: reference outputs.
- `Simulation/archive/simulation_data_final.mat`: historical trace used by the archival replay check.


## Requirements

Python 3.12 or 3.13 with the packages in `Simulation/requirements.txt`.

## Reproducing

```powershell
cd Simulation
python -m pip install -r requirements.txt
python run.py
```

`run.py` writes numerical outputs to `Simulation/results/` and figures to `Simulation/paper/`. Existing reference outputs in `results/` are overwritten by a full run. `figures.py` uses Times New Roman; if it is not installed, set `TNR_DIR` to a directory containing the font files.

Reference outputs were generated with Python 3.12.16, numpy 2.3.5, scipy 1.17.0 and matplotlib 3.10.8.  The code was also checked with Python 3.13.7.

## Verification

After running `run.py`, execute

```powershell
python verify_paper.py
```

This checks the counts, final errors, interval endpoints, grid count, design threshold and link table against the manuscript, and exits nonzero if a value differs.  Open `Simulation/paper/intervals.pdf` and `Simulation/paper/trajectory.pdf` and compare them with the manuscript figures.
