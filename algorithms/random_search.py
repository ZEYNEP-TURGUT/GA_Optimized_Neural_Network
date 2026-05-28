"""
Algoritma: Random Search (Standardize Edilmiş)
"""
import random
import csv
import os
from models.network_builder import create_dynamic_model, evaluate_model

class RandomSearchNAS:
    def __init__(self, data, iterations=10):
        self.data = data
        self.iterations = iterations
        self.results_file = "results/simulation_history.csv"

    def write_to_csv(self, row):
        file_exists = os.path.isfile(self.results_file)
        with open(self.results_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "algorithm", "generation", "iteration", "layer_structure", 
                    "learning_rate", "dropout_rate", "accuracy", "parameters", 
                    "training_time", "fitness"
                ])
            writer.writerow(row)

    def run(self):
        print(f"\n[RANDOM SEARCH] {self.iterations} deneme başlatılıyor...")
        for i in range(1, self.iterations + 1):
            try:
                num_layers = random.randint(1, 3)
                layers = [random.randint(16, 256) for _ in range(num_layers)]
                lr = random.choice([0.1, 0.01, 0.001, 0.0001])
                dropout = round(random.uniform(0.0, 0.5), 2)
                
                model = create_dynamic_model(layers, lr, dropout)
                res = evaluate_model(model, self.data)
                
                # CSV Kaydı (Generation sütunu Random Search için 'None' bırakıldı)
                self.write_to_csv([
                    "Random Search", "None", i, str(layers), lr, dropout,
                    res["accuracy"], res["parameters"], res["training_time"], res["fitness"]
                ])
                print(f"Random Search {i}/{self.iterations} | Fitness: {res['fitness']:.4f}")
            except Exception as e:
                print(f"!!! Error: {e}")
