"""
Algoritma: Simulated Annealing (SA)
Açıklama: Isıl işlem benzetimi ile tekil çözüm üzerinden optimizasyon yapar.
"""
import random
import numpy as np
import tensorflow as tf
import os
import csv
import math
from models.network_builder import create_dynamic_model, evaluate_model

# --- Reproducibility ---
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

def run_simulated_annealing(max_iterations, data):
    print("\n[SA] Başlatılıyor...")
    results_file = "results/simulation_history.csv"
    
    # 1. Başlangıç Çözümü
    current_layers = [128, 64]
    current_lr = 0.001
    current_dropout = 0.2
    
    model = create_dynamic_model(current_layers, current_lr, current_dropout)
    current_res = evaluate_model(model, data)
    current_fitness = current_res["fitness"]
    
    best_solution = {**current_res, "layers": current_layers, "lr": current_lr, "dropout": current_dropout}
    
    # Parametreler
    T = 1.0        # Başlangıç sıcaklığı
    T_min = 0.01   # Minimum sıcaklık
    alpha = 0.9    # Soğuma hızı

    for i in range(1, max_iterations + 1):
        if T < T_min: break
        
        print(f"--- [SA] İterasyon {i}/{max_iterations} (Sıcaklık: {T:.4f}) ---")
        
        try:
            # 2. Komşu Çözüm Üret (Neighbor)
            new_layers = current_layers.copy()
            change_type = random.random()
            if change_type < 0.3: # Nöron değiştir
                idx = random.randint(0, len(new_layers)-1)
                new_layers[idx] = max(16, min(256, new_layers[idx] + random.randint(-20, 20)))
            elif change_type < 0.6: # Katman ekle/çıkar
                if len(new_layers) > 1 and random.random() > 0.5: new_layers.pop()
                else: new_layers.append(random.randint(16, 128))
            
            new_lr = random.choice([0.01, 0.001, 0.0001])
            new_dropout = round(max(0.1, min(0.5, current_dropout + random.uniform(-0.1, 0.1))), 2)

            # 3. Evaluate New Solution
            new_model = create_dynamic_model(new_layers, new_lr, new_dropout)
            new_res = evaluate_model(new_model, data)
            new_fitness = new_res["fitness"]

            # 4. Acceptance Probability
            delta = new_fitness - current_fitness
            
            if delta > 0 or random.random() < math.exp(delta / T):
                current_layers = new_layers
                current_lr = new_lr
                current_dropout = new_dropout
                current_fitness = new_fitness
                print(f"  [KABUL] Yeni Fitness: {new_fitness:.4f}")
                
                if new_fitness > best_solution["fitness"]:
                    best_solution = {**new_res, "layers": new_layers, "lr": new_lr, "dropout": new_dropout}
            else:
                print(f"  [RED] Yeni Fitness: {new_fitness:.4f}")

            # 5. CSV Logging
            file_exists = os.path.isfile(results_file)
            with open(results_file, mode='a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["algorithm", "generation", "iteration", "layer_structure", "learning_rate", "dropout_rate", "accuracy", "parameters", "training_time", "fitness"])
                    file_exists = True
                writer.writerow(["Simulated Annealing", "None", i, str(new_layers), new_lr, new_dropout, new_res["accuracy"], new_res["parameters"], new_res["training_time"], new_res["fitness"]])

            # 6. Cooling
            T *= alpha

        except Exception as e:
            print(f"!!! SA Hatası: {e}")
            continue

    return best_solution
