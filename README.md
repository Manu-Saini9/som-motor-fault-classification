# Self-Organizing Maps for Motor Fault Classification

Unsupervised neural network approach to motor health monitoring using FFT-based vibration data. A custom SOM implementation trained on frequency-domain signals to visually separate healthy vs. faulty motor states — no labels used during training.

---

## Overview

This project implements a **Self-Organizing Map (SOM)** from scratch in Python to classify motor conditions (Good vs. Bad) using FFT-derived vibration features. SOMs reduce high-dimensional data to a 2D grid while preserving topological relationships, making learned structure visually interpretable.

Two FFT datasets (16-bin and 32-bin) are mapped onto grids of three sizes (5×5, 6×6, 7×7), trained across 3 independent trials each — 18 total experiments. After unsupervised training, labeled samples are re-introduced to generate activation heatmaps showing which grid regions correspond to healthy vs. faulty motors.

---

## Results

Activation heatmaps (blue = Good motor, red = Bad motor) consistently separated motor classes across all grid sizes and trials. Larger grids produced cleaner boundaries.

| Grid | FFT Bins | Separation Quality |
|------|----------|--------------------|
| 5×5  | 16       | Moderate |
| 6×6  | 16 / 32  | Good |
| 7×7  | 16 / 32  | Best — clearest class boundaries |

**Sample heatmap (7×7, FFT-32):**

![Heatmap 7x7 fft32](SOM/heatmap_7x7_fft32.png) 

---

## Project Structure

```
A3/
├── SOM/
│   ├── train_som.py          # Main SOM implementation + training pipeline
│   ├── L30fft16.out          # FFT-16 motor vibration dataset
│   ├── L30fft_32.out         # FFT-32 motor vibration dataset
│   ├── heatmap_*.png         # Generated activation heatmaps (18 total)
│   ├── heatmap_*.csv         # Heatmap activation values per neuron
│   └── charvecs_*.csv        # SOM characteristic vectors (learned weights)
├── main.tex                  # LaTeX report source
└── Report_A3_COSC4P80.pdf   # Full written report
```

---

## How It Works

### 1. Data Loading & Preprocessing
Raw FFT motor signal files are parsed and z-score normalized per feature dimension for stable training.

### 2. SOM Training (Unsupervised)
```
• Toroidal grid topology (wrap-around edges)
• Competitive learning — Best Matching Unit (BMU) selected per input
• Gaussian neighborhood function for weight updates
• Exponential decay of learning rate α and neighborhood radius r
• 1000 epochs per run
```

### 3. Post-Training Heatmap Generation
Labels are re-introduced after training. Each neuron accumulates a weighted activation score:
- `+1.0` per nearby Good (label 0) sample
- `-1.0` per nearby Bad (label 1) sample

Scores are distance-weighted with linear drop-off and normalized. Results are exported as both PNG heatmaps and CSV files.

### 4. Characteristic Vector Export
Learned SOM weight vectors (one per neuron) are saved to CSV for downstream analysis.

---

## Installation & Usage

```bash
# Clone the repo
git clone https://github.com/Manu-Saini9/som-motor-fault-classification.git
cd som-motor-fault-classification/SOM

# Install dependencies
pip install numpy matplotlib

# Run all 18 experiments (3 grids × 2 FFT configs × 3 trials)
python train_som.py
```

> **Note:** Ensure `L30fft16.out` and `L30fft_32.out` are in the same directory as `train_som.py` before running.

**Outputs generated per run:**
- `heatmap_{grid}_{fft}_run{n}.png` — visual activation heatmap
- `heatmap_{grid}_{fft}_run{n}.csv` — neuron activation values
- `charvecs_{grid}_{fft}_run{n}.csv` — learned weight vectors

---

## Key Design Choices

**Toroidal topology** — Eliminates boundary effects by treating opposite edges as adjacent, allowing more uniform neuron participation during training.

**Exponential decay schedule** — Both learning rate and radius decay over epochs: coarse global organization early, fine local tuning later.

**Linear neighborhood drop-off for heatmaps** — Activation influence spreads to neighboring neurons with distance-proportional weighting, producing smoother, more interpretable heatmaps vs. hard BMU-only assignment.

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat)

---

## Author

**Manu Saini** — [GitHub](https://github.com/Manu-Saini9) · [LinkedIn](https://linkedin.com/in/manu-saini-42507b1a7) · ms20mg@brocku.ca  
B.Sc. Computer Science, Brock University (Expected May 2026)
