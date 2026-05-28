"""
Algoritma: Particle Swarm Optimization (PSO)
Açıklama: Parçacık sürüsü mantığı ile neural architecture optimizasyonu yapar.
"""
import random
import numpy as np
import tensorflow as tf
import os
import csv
from models.network_builder import create_dynamic_model, evaluate_model, prepare_data

# --- Reproducibility ---
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

class Particle:
    def __init__(self):
        # Rastgele başlangıç pozisyonu
        self.num_layers = random.randint(1, 4)
        self.layers = [random.randint(16, 256) for _ in range(self.num_layers)]
        self.lr_idx = random.randint(0, 3) 
        self.dropout = round(random.uniform(0.1, 0.4), 2)
        
        # Hız (Velocity) - Basit bir değişim katsayısı olarak modelledik
        self.velocity_layers = [random.uniform(-10, 10) for _ in range(self.num_layers)]
        
        self.fitness = -float('inf')
        self.best_pos = {
            "layers": self.layers.copy(),
            "lr_idx": self.lr_idx,
            "dropout": self.dropout,
            "fitness": -float('inf')
        }

def run_pso(num_particles, num_iterations, data):
    print("\n[PSO] Başlatılıyor...")
    results_file = "results/simulation_history.csv"
    swarm = [Particle() for _ in range(num_particles)]
    global_best = {"fitness": -float('inf')}

    for t in range(1, num_iterations + 1):
        print(f"--- [PSO] İterasyon {t}/{num_iterations} ---")
        for i, p in enumerate(swarm):
            try:
                # 1. Evaluate
                model = create_dynamic_model(p.layers, [0.1, 0.01, 0.001, 0.0001][p.lr_idx], p.dropout)
                res = evaluate_model(model, data)
                p.fitness = res["fitness"]

                # 2. Update Personal Best
                if p.fitness > p.best_pos["fitness"]:
                    p.best_pos.update({"layers": p.layers.copy(), "lr_idx": p.lr_idx, "dropout": p.dropout, "fitness": p.fitness})

                # 3. Update Global Best
                if p.fitness > global_best["fitness"]:
                    global_best = {**res, "layers": p.layers.copy(), "lr_idx": p.lr_idx, "dropout": p.dropout}

                # 4. CSV Logging
                file_exists = os.path.isfile(results_file)
                with open(results_file, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        writer.writerow(["algorithm", "generation", "iteration", "layer_structure", "learning_rate", "dropout_rate", "accuracy", "parameters", "training_time", "fitness"])
                        file_exists = True
                    writer.writerow(["PSO", t, i+1, str(p.layers), [0.1, 0.01, 0.001, 0.0001][p.lr_idx], p.dropout, res["accuracy"], res["parameters"], res["training_time"], res["fitness"]])

                # 5. Velocity & Position Update (Basitleştirilmiş PSO mantığı)
                w, c1, c2 = 0.5, 1.5, 1.5
                for j in range(len(p.layers)):
                    r1, r2 = random.random(), random.random()
                    # Katman nöron sayısı güncelleme
                    p.layers[j] = int(p.layers[j] + w * random.uniform(-5, 5) + 
                                     c1 * r1 * (p.best_pos["layers"][j] if j < len(p.best_pos["layers"]) else p.layers[j] - p.layers[j]) +
                                     c2 * r2 * (global_best["layers"][j] if j < len(global_best["layers"]) else p.layers[j] - p.layers[j]))
                    p.layers[j] = max(16, min(256, p.layers[j])) # Sınırla
                
                print(f"  > Particle {i+1} | Fitness: {p.fitness:.4f}")

            except Exception as e:
                print(f"!!! PSO Hatası: {e}")
                continue

    return global_best
