
"""
Author: Manu Saini
Student Number: 7092158
Course: COSC 4P80 – Artificial Neural Networks
Assignment: Self-Organizing Map (SOM) for Motor data Visualization

Description:
This script implements a Self-Organizing Map (SOM) to analyze motor data 
from FFT-based signals. It trains the SOM, generates heatmaps, exports neuron activations,
and saves characteristic vectors (weights). The SOM is trained using unsupervised learning 
with toroidal topology and supports multiple grid configurations and trials.

Resources used:
- Code logic inspired by lectures and resources from COSC 4P80 (Prof. Dave Bockus)
- Referenced code ideas from GeeksForGeeks and Towards Data Science for implementation
"""
import numpy as np 
import csv
import matplotlib.pyplot as plt
import os

# Self-Organizing Map Class
class SOM:
    def __init__(self, grid_size=(5, 5), input_dim=16, alpha=0.3, radius=None, max_epochs=2000):
        self.grid_x, self.grid_y = grid_size
        self.input_dim = input_dim
        self.alpha = alpha
        self.initial_alpha = alpha
        self.radius = radius if radius is not None else max(self.grid_x, self.grid_y) / 2
        self.initial_radius = self.radius
        self.max_epochs = max_epochs
        self.weights = np.random.rand(self.grid_x, self.grid_y, input_dim)  # Randomly initialized weights

    def _toroidal_distance(self, a, b):
        # Computes shortest wrap-around (toroidal) distance between neurons
        dx = min(abs(a[0] - b[0]), self.grid_x - abs(a[0] - b[0]))
        dy = min(abs(a[1] - b[1]), self.grid_y - abs(a[1] - b[1]))
        return np.sqrt(dx**2 + dy**2)
    
    def _neighborhood_function(self, dist, radius):
        # Gaussian neighborhood function based on distance
        return np.exp(-dist**2 / (2 * (radius**2)))
    
    def _find_bmu(self, input_vector):
        # Find Best Matching Unit (BMU) for a given input vector
        dists = np.linalg.norm(self.weights - input_vector.reshape(1, 1, -1), axis=2)
        return np.unravel_index(np.argmin(dists), (self.grid_x, self.grid_y))

    def train(self, data):
        # Unsupervised training using competitive learning
        for epoch in range(self.max_epochs):
            alpha = self.initial_alpha * np.exp(-epoch / self.max_epochs)
            radius = self.initial_radius * np.exp(-epoch / self.max_epochs)
            np.random.shuffle(data)
            for input_vector in data:
                bmu = self._find_bmu(input_vector)
                for x in range(self.grid_x):
                    for y in range(self.grid_y):
                        dist = self._toroidal_distance(bmu, (x, y))
                        if dist <= radius:
                            influence = self._neighborhood_function(dist, radius)
                            self.weights[x, y] += alpha * influence * (input_vector - self.weights[x, y])

    def get_bmu_coordinates(self, input_vector):
        return self._find_bmu(input_vector)


#  Data Loader for fft files
def load_motor_data(filepath, expected_dim):
    data = []
    labels = []
    with open(filepath, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts or len(parts[1:]) != expected_dim:
                continue
            labels.append(parts[0])  # "0" = Good, "1" = Bad
            data.append([float(p) for p in parts[1:]])
    data = np.array(data)
    data = (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-8)
    return data, labels


#  Train + Generate Heatmap + CSV Export 
def train_and_export_heatmap(data, labels, input_dim, grid_size, output_csv, output_png, output_vecs, max_epochs=1000):
    som = SOM(grid_size=grid_size, input_dim=input_dim, max_epochs=max_epochs)
    som.train(data)

    activation_grid = np.zeros(grid_size)
    count_grid = np.zeros(grid_size)

    for i, vec in enumerate(data):
        label = labels[i]
        val = 1.0 if label == "0" else -1.0 if label == "1" else 0.0
        bmu = som.get_bmu_coordinates(vec)

        for x in range(grid_size[0]):
            for y in range(grid_size[1]):
                dist = som._toroidal_distance(bmu, (x, y))
                strength = max(0.0, 1.0 - dist) # linear drop-off
                activation_grid[x, y] += val * strength
                count_grid[x, y] += strength

     # Normalize by activation strength
    normalized = np.divide(activation_grid, count_grid, out=np.zeros_like(activation_grid), where=count_grid != 0)

    # Save activation  CSV
    with open(output_csv, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "activation_value"])
        for x in range(grid_size[0]):
            for y in range(grid_size[1]):
                writer.writerow([x, y, round(normalized[x, y], 5)])
    print(f" Exported CSV: {output_csv}")

    # generate heatmap PNG
    plt.figure(figsize=(6, 5))
    plt.imshow(normalized.T, cmap='bwr_r', origin='lower')  # Blue = Good,  Red = Bad
    plt.title(f"SOM Activation Heatmap ({grid_size[0]}x{grid_size[1]})")
    plt.xlabel("Grid X")
    plt.ylabel("Grid Y")
    plt.colorbar(label="Activation\n(+Good, –Bad)")
    plt.tight_layout()
    plt.savefig(output_png)
    print(f"Saved PNG: {output_png}")
    plt.show()

    # Export characteristic vectors (weights)
    export_characteristic_vectors(som.weights, output_vecs)


# Export SOM Weights (Characteristic Vectors)
def export_characteristic_vectors(weight_grid, output_file):
    with open(output_file, "w", newline='') as f:
        writer = csv.writer(f)
        header = ["x", "y"] + [f"w{i}" for i in range(weight_grid.shape[2])]
        writer.writerow(header)
        for x in range(weight_grid.shape[0]):
            for y in range(weight_grid.shape[1]):
                row = [x, y] + list(weight_grid[x, y])
                writer.writerow(row)
    print(f"  Exported characteristic vectors: {output_file}")


#  MULTIPLE TRIALS MAIN EXECUTION
if __name__ == "__main__":
    configs = [
        ("L30fft16.out", 16),
        ("L30fft_32.out", 32)
    ]
    grids = [(5, 5), (6, 6), (7, 7)]
    num_trials = 3  

    for filename, input_dim in configs:
        data, labels = load_motor_data(filename, input_dim)

        for grid in grids:
            for trial in range(1, num_trials + 1):

                prefix = f"{grid[0]}x{grid[1]}_fft{input_dim}_run{trial}"
                csv_name = f"heatmap_{prefix}.csv"
                png_name = f"heatmap_{prefix}.png"
                vecs_name = f"charvecs_{prefix}.csv"

                print(f"\n Training SOM for {filename} with grid {grid}, Trial {trial}...")
                train_and_export_heatmap(
                    data, labels, input_dim, grid,
                    csv_name, png_name, vecs_name
                )
