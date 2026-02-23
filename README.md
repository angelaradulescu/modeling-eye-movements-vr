# Visual Search in Virtual Reality (VSVR)

This repository contains the code for the visual search reinforcement learning model described in the paper "A resource-rational account of human eye movements during immersive visual search". The codebase implements a meta-MDP framework for modeling visual search behavior in virtual reality environments.

## Overview

Project components:
- A reinforcement learning agent trained using PPO (Proximal Policy Optimization) for visual search tasks
- Baseline agents for comparison (ideal observer, etc.)
- Statistical analysis scripts in R
- Visualization and data loading utilities
- Analysis notebooks

## Reproducing Paper Figures

To reproduce the figures from the paper, use the following main analysis files:
- **`main_model-based.ipynb`**: Model-based analysis and visualizations
- **`main_model-free.ipynb`**: Model-free analysis and visualizations  
- **`main_stats.r`**: Statistical analysis in R

These notebooks and scripts contain the code used to generate all figures and statistical results reported in the paper.

## Repository Structure

```
code/
├── baseline_agents.py          # Baseline agent implementations
├── main_model-based.ipynb      # Model-based analysis notebook
├── main_model-free.ipynb       # Model-free analysis notebook
├── main_stats.r                # Statistical analysis in R
├── metamdp.py                  # Core meta-MDP environment implementation
├── metamdp_functions.py        # RL agent setup and training functions
├── r_dataframes/               # Processed data for R analysis
├── simulations/                # Simulation results
├── threshold_optimization.py   # Threshold optimization utilities
├── threshold_optimization/     # Threshold optimization results
├── train_metamdp.sh            # SLURM batch script for training
├── train_model.py              # Main training script
├── training_results/           # Training outputs
├── visual_search_load.py       # Data loading utilities
├── visual_search_viz.py        # Visualization utilities
└── xdf.py                      # XDF file loader
```

## Requirements

### Python Dependencies

Key dependencies include:
- TensorFlow (with tf-agents)
- NumPy
- Pandas
- Matplotlib
- SciPy
- OpenCV (cv2)
- Quaternion

### R Dependencies

For statistical analysis:
- lme4
- lmerTest
- nlme
- sjPlot
- emmeans
- dplyr
- ggplot2
- lattice
- car

## Installation

A virtual environment with all required dependencies is available. To use it:

```bash
# Activate the existing virtual environment
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

If you need to set up dependencies from scratch (not recommended), see `requirements.txt` for Python packages and the R Dependencies section above for R packages.

## Usage

### Running Analysis

1. **Model-based analysis**: Open and run `main_model-based.ipynb`
2. **Model-free analysis**: Open and run `main_model-free.ipynb`
3. **Statistical analysis**: Run `main_stats.r` in R (note: update paths as needed)

### Training a Model

Basic training:
```bash
python train_model.py --cost 0.01 --direc output --agent_id my_agent
```

With specific scene:
```bash
python train_model.py --cost 0.01 --scene 1 --direc output
```

For quiet mode (no verbose output):
```bash
python train_model.py --cost 0.01 --quiet
```

### Configuration Notes

**Important**: Some scripts contain hardcoded paths that need to be updated before running. 

Quick checklist:
1. **R script** (`main_stats.r`): Update the `setwd()` path on line 11
2. **Jupyter notebooks**: Update data directory paths in the notebooks
3. **Shell script** (`train_metamdp.sh`): Update the `cd` path on line 15

## Data Requirements

Analysis-related intermediary CSV files are found in `r_dataframes/`, `simulations/`, and `training_results/` directories, and JSON files are in `threshold_optimization/`. Ensure your data directory structure matches what the code expects.

The `feature_space_direc` parameter (default: current directory `.`) specifies where to find `metamdp_feature_space.csv`, which can be set via the `--feature_space_direc` command-line argument when running `train_model.py`. 

## Data Availability

The data supporting the findings of this study are not publicly available due to restrictions related to proprietary and privacy considerations, but are available from the corresponding author upon reasonable request.

## Output

Training outputs are saved to the directory specified by `--direc` (default: `out/`). Each training run creates a timestamped subdirectory containing:
- Training logs
- Model checkpoints
- Evaluation results

## Citation

If you use this code, please cite the associated paper:

```
@article{radulescu2026resource,
  title={A Resource-Rational Account of Human Eye Movements During Immersive Visual Search},
  author={Radulescu, Angela and van Opheusden, Bas and Callaway, Frederick and Griffiths, Thomas L and Hillis, James M},
  journal={Open Mind},
  volume={10},
  pages={91--117},
  year={2026},
  publisher={MIT Press 255 Main Street, 9th Floor, Cambridge, Massachusetts 02142, USA~…}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Authors

- Angela Radulescu
- Bas van Opheusden
- Frederick Callaway
- Thomas L. Griffiths
- James M. Hillis

## Contact

For questions or issues, please use GitHub issues.
