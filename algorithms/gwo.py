"""
Algoritma: Grey Wolf Optimizer (GWO)
Açıklama: Alfa, Beta ve Delta kurtların prey (av) etrafındaki hareketlerine dayanır.
"""
import random
import numpy as np
import tensorflow as tf
import os
import csv
from models.network_builder import create_dynamic_model, evaluate_model

# --- Reproducibility ---
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

def run_gwo(num_wolves, num_iterations, data):
    print("\n[GWO] Başlatılıyor...")
    results_file = "results/simulation_history.csv"
    
    # Başlangıç popülasyonu
    wolves = []
    for _ in range(num_wolves):
        num_layers = random.randint(1, 4)
        wolves.append({
            "layers": [random.randint(16, 256) for _ in range(num_layers)],
            "lr": random.choice([0.01, 0.001, 0.0001]),
            "dropout": round(random.uniform(0.1, 0.4), 2),
            "fitness": -float('inf')
        })

    alpha, beta, delta = None, None, None

    for t in range(1, num_iterations + 1):
        print(f"--- [GWO] İterasyon {t}/{num_iterations} ---")
        
        for i, wolf in enumerate(wolves):
            try:
                # 1. Evaluate
                model = create_dynamic_model(wolf["layers"], wolf["lr"], wolf["dropout"])
                res = evaluate_model(model, data)
                wolf["fitness"] = res["fitness"]
                wolf["accuracy"] = res["accuracy"]

                # 2. Update Hierarchy
                if alpha is None or wolf["fitness"] > alpha["fitness"]:
                    delta = beta
                    beta = alpha
                    alpha = wolf.copy()
                elif beta is None or wolf["fitness"] > beta["fitness"]:
                    delta = beta
                    beta = wolf.copy()
                elif delta is None or wolf["fitness"] > delta["fitness"]:
                    delta = wolf.copy()

                # 3. CSV Logging
                file_exists = os.path.isfile(results_file)
                with open(results_file, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    if not file_exists:
                        writer.writerow(["algorithm", "generation", "iteration", "layer_structure", "learning_rate", "dropout_rate", "accuracy", "parameters", "training_time", "fitness"])
                        file_exists = True
                    writer.writerow(["GWO", t, i+1, str(wolf["layers"]), wolf["lr"], wolf["dropout"], res["accuracy"], res["parameters"], res["training_time"], res["fitness"]])

                print(f"  > Wolf {i+1} | Fitness: {wolf['fitness']:.4f}")

                # 4. Wolf Position Update (GWO basitleştirilmiş NAS adaptasyonu)
                # Yeni nesilde Alfa, Beta ve Delta'ya göre küçük mutasyonlar/yakınsamalar yapılır
                if alpha:
                    # Rastgele bir katmanı Alfa'ya yaklaştır
                    idx = random.randint(0, len(wolf["layers"]) - 1)
                    a_idx = random.randint(0, len(alpha["layers"]) - 1)
                    wolf["layers"][idx] = int((wolf["layers"][idx] + alpha["layers"][a_idx]) / 2)
                    wolf["lr"] = random.choice([wolf["lr"], alpha["lr"]])

            except Exception as e:
                print(f"!!! GWO Hatası: {e}")
                continue

    return alpha
