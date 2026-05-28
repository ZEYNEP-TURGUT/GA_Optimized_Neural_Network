"""
Algoritma: Differential Evolution (DE)
Açıklama: Fark gelişimsel algoritma ile neural architecture optimizasyonu.
           Vektör tabanlı mutasyon ve çaprazlama kullanır.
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

class DifferentialEvolutionNAS:
    def __init__(self, data, pop_size=10, generations=5, F=0.8, CR=0.7):
        self.data = data
        self.pop_size = pop_size
        self.generations = generations
        self.F = F  # Mutasyon ölçeği
        self.CR = CR # Çaprazlama oranı
        self.results_file = "results/simulation_history.csv"
        os.makedirs("results", exist_ok=True)

    def write_to_csv(self, row):
        file_exists = os.path.isfile(self.results_file)
        with open(self.results_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["algorithm", "generation", "iteration", "layer_structure", "learning_rate", "dropout_rate", "accuracy", "parameters", "training_time", "fitness"])
            writer.writerow(row)

    def generate_random_individual(self):
        num_layers = random.randint(1, 5)
        # DE için parametreleri vektör olarak tutuyoruz: [num_layers, n1, n2, n3, n4, n5, lr_idx, dropout]
        vector = [float(num_layers)]
        for _ in range(5): vector.append(float(random.randint(16, 256)))
        vector.append(float(random.randint(0, 3))) # LR index
        vector.append(random.uniform(0.0, 0.5))    # Dropout
        return np.array(vector)

    def vector_to_arch(self, vector):
        """Vektörü gerçek mimari parametrelerine dönüştürür."""
        num_layers = int(np.clip(round(vector[0]), 1, 5))
        layers = [int(np.clip(round(n), 16, 256)) for n in vector[1:num_layers+1]]
        lr_idx = int(np.clip(round(vector[6]), 0, 3))
        lr = [0.1, 0.01, 0.001, 0.0001][lr_idx]
        dropout = float(np.clip(vector[7], 0.0, 0.5))
        return layers, lr, dropout

    def run(self):
        print("\n[DE] Başlatılıyor...")
        population = [self.generate_random_individual() for _ in range(self.pop_size)]
        fitness_scores = [-float('inf')] * self.pop_size
        
        # İlk popülasyonu değerlendir
        for i in range(self.pop_size):
            layers, lr, dropout = self.vector_to_arch(population[i])
            model = create_dynamic_model(layers, lr, dropout)
            res = evaluate_model(model, self.data)
            fitness_scores[i] = res["fitness"]
            self.write_to_csv(["DE", 1, i+1, str(layers), lr, dropout, res["accuracy"], res["parameters"], res["training_time"], res["fitness"]])

        for gen in range(2, self.generations + 1):
            best_gen_fitness = max(fitness_scores)
            print(f"[DE] Generation {gen}/{self.generations} | Best Fitness: {best_gen_fitness:.4f}")
            
            for i in range(self.pop_size):
                # Mutasyon: v = x1 + F * (x2 - x3)
                idxs = [idx for idx in range(self.pop_size) if idx != i]
                a_idx, b_idx, c_idx = random.sample(idxs, 3)
                a, b, c = population[a_idx], population[b_idx], population[c_idx]
                mutant = a + self.F * (b - c)
                
                # Çaprazlama (Crossover)
                trial = np.copy(population[i])
                j_rand = random.randint(0, len(trial)-1)
                for j in range(len(trial)):
                    if random.random() < self.CR or j == j_rand:
                        trial[j] = mutant[j]
                
                # Değerlendirme ve Seçilim
                t_layers, t_lr, t_dropout = self.vector_to_arch(trial)
                try:
                    t_model = create_dynamic_model(t_layers, t_lr, t_dropout)
                    t_res = evaluate_model(t_model, self.data)
                    
                    if t_res["fitness"] > fitness_scores[i]:
                        population[i] = trial
                        fitness_scores[i] = t_res["fitness"]
                    
                    self.write_to_csv(["DE", gen, i+1, str(t_layers), t_lr, t_dropout, t_res["accuracy"], t_res["parameters"], t_res["training_time"], t_res["fitness"]])
                except Exception as e:
                    print(f"!!! DE Error at Gen {gen}, Ind {i}: {e}")
