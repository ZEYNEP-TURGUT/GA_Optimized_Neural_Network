"""
Algoritma: Zebra Optimization Algorithm (ZOA)
Açıklama: Zebra Optimization Algorithm (ZOA) is a modern swarm intelligence optimization method introduced in 2022/2023 and inspired by zebra herd foraging and predator avoidance behaviors.
          Bu algoritma neural network mimarisi (NAS) optimizasyonunu gerçekleştirmek için uyarlanmıştır.
"""
import random
import csv
import os
import numpy as np
import tensorflow as tf
from models.network_builder import create_dynamic_model, evaluate_model

# --- Reproducibility ---
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

class ZebraNAS:
    def __init__(self, data, pop_size=6, generations=3):
        """
        Zebra Optimization Algorithm NAS Sınıfı.
        
        Args:
            data: MNIST veri seti (prepare_data() çıktısı).
            pop_size: Popülasyon boyutu (Zebra sayısı).
            generations: Toplam nesil sayısı (T_max).
        """
        self.data = data
        self.pop_size = pop_size
        self.generations = generations
        self.results_file = "results/simulation_history.csv"
        os.makedirs("results", exist_ok=True)
        
        # Arama uzayı sınırları (Lower Bound & Upper Bound)
        # Vektör yapısı: [num_layers, n1, n2, n3, n4, n5, lr_idx, dropout]
        self.LB = np.array([1.0, 16.0, 16.0, 16.0, 16.0, 16.0, 0.0, 0.0])
        self.UB = np.array([5.0, 256.0, 256.0, 256.0, 256.0, 256.0, 3.0, 0.5])
        
    def write_to_csv(self, row):
        """Ortak CSV dosyasına yeni bir simülasyon satırı ekler."""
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
        """Arama uzayında rastgele bir zebra vektörü oluşturur."""
        num_layers = random.randint(1, 5)
        vector = [float(num_layers)]
        # 5 katman için rastgele nöron sayıları
        for _ in range(5):
            vector.append(float(random.randint(16, 256)))
        vector.append(float(random.randint(0, 3)))      # lr_idx
        vector.append(round(random.uniform(0.0, 0.5), 2)) # dropout
        return np.array(vector)

    def vector_to_arch(self, vector):
        """Vektörü gerçek neural network hiperparametrelerine dönüştürür (DE/DBO ile tam uyumlu)."""
        # Değerleri güvenli sınırlarda tutmak için clip uygula
        clipped = np.clip(vector, self.LB, self.UB)
        
        num_layers = int(np.round(clipped[0]))
        layers = [int(np.round(n)) for n in clipped[1:num_layers+1]]
        
        # Olası boş katman veya invalid durum kontrolü
        if not layers:
            layers = [64]
            
        lr_idx = int(np.round(clipped[6]))
        lr = [0.1, 0.01, 0.001, 0.0001][lr_idx]
        dropout = float(clipped[7])
        
        # NaN ve sonsuz değer kontrolleri
        if np.isnan(dropout) or np.isinf(dropout):
            dropout = 0.2
            
        return layers, lr, dropout

    def run(self):
        print("\n[ZOA] Başlatılıyor...")
        
        # 1. Başlangıç Popülasyonunun Oluşturulması
        population = [self.generate_random_individual() for _ in range(self.pop_size)]
        fitness_scores = [-float('inf')] * self.pop_size
        best_overall_res = None
        
        # En iyi ve en kötü bireyleri tutacak yapılar
        X_best = None
        best_fitness = -float('inf')
        
        # İlk popülasyonu değerlendir
        for i in range(self.pop_size):
            layers, lr, dropout = self.vector_to_arch(population[i])
            try:
                model = create_dynamic_model(layers, lr, dropout)
                res = evaluate_model(model, self.data)
                fitness_scores[i] = res["fitness"]
                
                # CSV Kaydı
                self.write_to_csv([
                    "ZOA", 1, i + 1, str(layers), lr, dropout, 
                    res["accuracy"], res["parameters"], res["training_time"], res["fitness"]
                ])
                
                # En iyi güncellemesi
                if res["fitness"] > best_fitness:
                    best_fitness = res["fitness"]
                    X_best = np.copy(population[i])
                    best_overall_res = res.copy()
                    
            except Exception as e:
                print(f"!!! ZOA Başlangıç Hatası (Zebra {i+1} atlandı): {e}")
                fitness_scores[i] = -1000.0  # Cezalandırıcı fitness skoru
                
        print(f"[ZOA] Generation 1/{self.generations} | Best Fitness: {best_fitness:.2f}")

        # Ana Optimizasyon Döngüsü
        for t in range(2, self.generations + 1):
            
            # Nesildeki en iyi lider zebranın tespiti (bir önceki nesilden)
            current_best_idx = np.argmax(fitness_scores)
            X_best = np.copy(population[current_best_idx])
            best_fitness = fitness_scores[current_best_idx]
            
            # Her bir zebranın güncellenmesi
            for i in range(self.pop_size):
                X_i = population[i]
                
                # ------------------- PHASE 1: FORAGING BEHAVIOR (Exploration) -------------------
                # Zebralar lider zebranın etrafında ve genel sahada yiyecek arar
                r1 = np.random.uniform(0, 1, size=8)
                I = random.choice([1, 2])  # Bilişsel yönelim faktörü (Cognitive factor)
                X_new_1 = X_i + r1 * (X_best - I * X_i)
                
                # Sınır kontrolü (Clip)
                X_new_1 = np.clip(X_new_1, self.LB, self.UB)
                
                # Değerlendirme
                t_layers, t_lr, t_dropout = self.vector_to_arch(X_new_1)
                try:
                    t_model = create_dynamic_model(t_layers, t_lr, t_dropout)
                    t_res = evaluate_model(t_model, self.data)
                    
                    # Eğer yeni pozisyon daha iyi fitness veriyorsa kabul et (Graze/Move)
                    if t_res["fitness"] > fitness_scores[i]:
                        population[i] = np.copy(X_new_1)
                        fitness_scores[i] = t_res["fitness"]
                        
                        # CSV Kaydı
                        self.write_to_csv([
                            "ZOA", t, i + 1, str(t_layers), t_lr, t_dropout, 
                            t_res["accuracy"], t_res["parameters"], t_res["training_time"], t_res["fitness"]
                        ])
                        
                        if t_res["fitness"] > best_fitness:
                            best_fitness = t_res["fitness"]
                            X_best = np.copy(X_new_1)
                            best_overall_res = t_res.copy()
                except Exception as e:
                    # Hata durumunda bu ara adımı atla
                    pass

                # ------------------- PHASE 2: DEFENSE / ESCAPE BEHAVIOR (Exploitation) -------------------
                # Zebralar yırtıcı saldırısı (predator) durumuna göre savunma veya kaçış stratejisi uygular
                X_i = population[i]  # Foraging sonrasındaki güncel pozisyon
                
                # Saldırı durumunun simülasyonu (Escape vs defensive maneuvers)
                if random.random() < 0.5:
                    # Strategy 1 (Predator Escape - Local Optima'dan Kaçış)
                    # Yırtıcıdan kaçmak için daralan bir yarıçapta yön değiştirme hareketi
                    R_val = 0.05 * (1.0 - (float(t) / self.generations))  # Daralan arama yarıçapı
                    r_rand = np.random.uniform(0, 1, size=8)
                    X_new_2 = X_i + R_val * (2.0 * r_rand - 1.0) * X_i
                else:
                    # Strategy 2 (Herd Avoidance/Grouping - Exploitation)
                    # Lidere yaklaşarak sürü savunması yapma
                    r2 = np.random.uniform(0, 1, size=8)
                    X_new_2 = X_i + r2 * (X_best - X_i)
                
                # Sınır kontrolü (Clip)
                X_new_2 = np.clip(X_new_2, self.LB, self.UB)
                
                # Değerlendirme
                t_layers_2, t_lr_2, t_dropout_2 = self.vector_to_arch(X_new_2)
                try:
                    t_model_2 = create_dynamic_model(t_layers_2, t_lr_2, t_dropout_2)
                    t_res_2 = evaluate_model(t_model_2, self.data)
                    
                    # Eğer yeni pozisyon daha iyi fitness veriyorsa kabul et
                    if t_res_2["fitness"] > fitness_scores[i]:
                        population[i] = np.copy(X_new_2)
                        fitness_scores[i] = t_res_2["fitness"]
                        
                        # CSV Kaydı
                        self.write_to_csv([
                            "ZOA", t, i + 1, str(t_layers_2), t_lr_2, t_dropout_2, 
                            t_res_2["accuracy"], t_res_2["parameters"], t_res_2["training_time"], t_res_2["fitness"]
                        ])
                        
                        if t_res_2["fitness"] > best_fitness:
                            best_fitness = t_res_2["fitness"]
                            X_best = np.copy(X_new_2)
                            best_overall_res = t_res_2.copy()
                except Exception as e:
                    # Hata durumunda bu adımı atla
                    pass

            print(f"[ZOA] Generation {t}/{self.generations} | Best Fitness: {best_fitness:.2f}")
            
        return best_overall_res
