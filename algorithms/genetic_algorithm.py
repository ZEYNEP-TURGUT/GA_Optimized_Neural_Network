"""
Algoritma: Genetik Algoritma (NAS)
Açıklama: Evrimsel yöntemlerle en iyi mimariyi arar ve sonuçları ortak CSV'ye yazar.
"""
import random
import csv
import os
from models.network_builder import create_dynamic_model, evaluate_model

class GeneticNAS:
    def __init__(self, data, pop_size=10, generations=5):
        self.data = data
        self.pop_size = pop_size
        self.generations = generations
        self.results_file = "results/simulation_history.csv"
        os.makedirs("results", exist_ok=True)

    def write_to_csv(self, row):
        """Ortak CSV dosyasına satır ekler."""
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

    def generate_random_individual(self):
        num_layers = random.randint(1, 4)
        return {
            "layer_structure": [random.randint(16, 256) for _ in range(num_layers)],
            "learning_rate": random.choice([0.01, 0.001, 0.0001]),
            "dropout_rate": round(random.uniform(0.1, 0.4), 2)
        }

    def crossover(self, p1, p2):
        split = random.randint(0, min(len(p1["layer_structure"]), len(p2["layer_structure"])))
        child_ls = p1["layer_structure"][:split] + p2["layer_structure"][split:]
        if not child_ls: child_ls = [64]
        return {
            "layer_structure": child_ls,
            "learning_rate": random.choice([p1["learning_rate"], p2["learning_rate"]]),
            "dropout_rate": random.choice([p1["dropout_rate"], p2["dropout_rate"]])
        }

    def mutate(self, ind):
        if random.random() < 0.2:
            ind["layer_structure"].append(random.randint(16, 256))
        return ind

    def run(self):
        print("\n[GA] Başlatılıyor...")
        population = [self.generate_random_individual() for _ in range(self.pop_size)]
        
        for gen in range(1, self.generations + 1):
            print(f"--- NESİL {gen} ---")
            gen_results = []
            for i, ind in enumerate(population):
                try:
                    model = create_dynamic_model(ind["layer_structure"], ind["learning_rate"], ind["dropout_rate"])
                    res = evaluate_model(model, self.data)
                    
                    # CSV Kaydı
                    self.write_to_csv([
                        "GA", gen, i+1, str(ind["layer_structure"]), 
                        ind["learning_rate"], ind["dropout_rate"], 
                        res["accuracy"], res["parameters"], res["training_time"], res["fitness"]
                    ])
                    
                    ind.update(res)
                    gen_results.append(ind.copy())
                except Exception as e:
                    print(f"!!! GA Hatası: {e}")

            # Seçilim ve yeni nesil
            population = sorted(gen_results, key=lambda x: x["fitness"], reverse=True)
            new_pop = population[:2]
            while len(new_pop) < self.pop_size:
                p1, p2 = random.sample(population[:5], 2)
                child = self.crossover(p1, p2)
                new_pop.append(self.mutate(child))
            population = new_pop
