"""
Algoritma: Dung Beetle Optimizer (DBO)
Açıklama: Dung Beetle Optimizer (DBO) is a modern swarm intelligence algorithm introduced in 2022/2023 and inspired by dung beetle behavioral strategies such as rolling, dancing, foraging, and stealing.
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

class DungBeetleOptimizerNAS:
    def __init__(self, data, pop_size=6, generations=3):
        """
        Dung Beetle Optimizer NAS Sınıfı.
        
        Args:
            data: MNIST veri seti (prepare_data() çıktısı).
            pop_size: Popülasyon boyutu (Beetle sayısı).
            generations: Toplam nesil sayısı (T_max).
        """
        self.data = data
        self.pop_size = max(4, pop_size)  # En az 4 beetle olmalı (her fazda en az 1 beetle)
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
        """Arama uzayında rastgele bir beetle vektörü oluşturur."""
        num_layers = random.randint(1, 5)
        vector = [float(num_layers)]
        # 5 katman için rastgele nöron sayıları
        for _ in range(5):
            vector.append(float(random.randint(16, 256)))
        vector.append(float(random.randint(0, 3)))      # lr_idx
        vector.append(round(random.uniform(0.0, 0.5), 2)) # dropout
        return np.array(vector)

    def vector_to_arch(self, vector):
        """Vektörü gerçek neural network hiperparametrelerine dönüştürür."""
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
        print("\n[DBO] Başlatılıyor...")
        
        # 1. Başlangıç Popülasyonunun Oluşturulması
        population = [self.generate_random_individual() for _ in range(self.pop_size)]
        prev_population = [np.copy(p) for p in population]
        fitness_scores = [-float('inf')] * self.pop_size
        best_overall_res = None
        
        # En iyi ve en kötü bireyleri tutacak yapılar
        X_best = None
        best_fitness = -float('inf')
        X_worst = None
        worst_fitness = float('inf')
        
        # İlk popülasyonu değerlendir
        for i in range(self.pop_size):
            layers, lr, dropout = self.vector_to_arch(population[i])
            try:
                model = create_dynamic_model(layers, lr, dropout)
                res = evaluate_model(model, self.data)
                fitness_scores[i] = res["fitness"]
                
                # CSV Kaydı
                self.write_to_csv([
                    "DBO", 1, i + 1, str(layers), lr, dropout, 
                    res["accuracy"], res["parameters"], res["training_time"], res["fitness"]
                ])
                
                # En iyi güncellemesi
                if res["fitness"] > best_fitness:
                    best_fitness = res["fitness"]
                    X_best = np.copy(population[i])
                    best_overall_res = res.copy()
                    
                # En kötü güncellemesi
                if res["fitness"] < worst_fitness:
                    worst_fitness = res["fitness"]
                    X_worst = np.copy(population[i])
                    
            except Exception as e:
                print(f"!!! DBO Başlangıç Hatası (Beetle {i+1} atlandı): {e}")
                fitness_scores[i] = -1000.0  # Cezalandırıcı fitness skoru
                
        print(f"[DBO] Generation 1/{self.generations} | Best Fitness: {best_fitness:.2f}")

        # Beetlelara düşen grup sayıları
        n_roll = max(1, int(self.pop_size * 0.3))
        n_breed = max(1, int(self.pop_size * 0.2))
        n_forage = max(1, int(self.pop_size * 0.25))
        n_steal = max(1, self.pop_size - (n_roll + n_breed + n_forage))

        # Ana Optimizasyon Döngüsü
        for t in range(2, self.generations + 1):
            R = 1.0 - (float(t) / self.generations)  # Azalan katsayı
            
            # Nesildeki en iyi ve en kötülerin tespiti (bir önceki nesilden)
            current_best_idx = np.argmax(fitness_scores)
            X_best = np.copy(population[current_best_idx])
            best_fitness = fitness_scores[current_best_idx]
            
            current_worst_idx = np.argmin(fitness_scores)
            X_worst = np.copy(population[current_worst_idx])
            
            # Yeni pozisyonları tutacak geçici liste
            new_population = [np.copy(p) for p in population]

            for i in range(self.pop_size):
                X_i = population[i]
                X_prev = prev_population[i]
                
                # ------------------- 1. ROLLING & DANCING PHASE -------------------
                if i < n_roll:
                    # Engel durumunu simüle eden olasılık (Dancing)
                    if random.random() < 0.2:
                        # DANCING PHASE (Local Optima'dan Kaçış)
                        # Singularity (pi/2) engellenmiş güvenli rastgele açı
                        theta = random.uniform(0, np.pi)
                        while abs(theta - np.pi/2) < 0.1:
                            theta = random.uniform(0, np.pi)
                        
                        # Pozisyon güncelleme
                        new_population[i] = X_i + np.tan(theta) * np.abs(X_i - X_prev)
                    else:
                        # ROLLING PHASE (Global Exploration)
                        alpha = 1.0 if random.random() > 0.5 else -1.0
                        k = 0.1
                        b = random.random()
                        new_population[i] = X_i + alpha * k * X_prev + b * np.abs(X_i - X_worst)
                
                # ------------------- 2. BREEDING PHASE -------------------
                elif i < n_roll + n_breed:
                    # Breeding sınırları (Güvenli Bölge)
                    LB_star = np.maximum(X_best * (1.0 - R), self.LB)
                    UB_star = np.minimum(X_best * (1.0 + R), self.UB)
                    
                    b1 = np.random.uniform(0, 1, size=8)
                    b2 = np.random.uniform(0, 1, size=8)
                    new_population[i] = X_best + b1 * (X_i - LB_star) + b2 * (X_i - UB_star)
                
                # ------------------- 3. FORAGING PHASE -------------------
                elif i < n_roll + n_breed + n_forage:
                    # Foraging sınırları (Yiyecek Arama Bölgesi)
                    LB_f = np.maximum(X_best * (1.0 - R), self.LB)
                    UB_f = np.minimum(X_best * (1.0 + R), self.UB)
                    
                    C1 = random.random()
                    C2 = np.random.uniform(0, 1, size=8)
                    new_population[i] = X_i + C1 * (X_i - LB_f) + C2 * (X_i - UB_f)
                
                # ------------------- 4. STEALING PHASE -------------------
                else:
                    # En başarılı bireylerin parametrelerini kopyalayarak çalma fazı (Exploitation)
                    S = 0.5
                    g = np.random.normal(0, 1, size=8)
                    new_population[i] = X_best + S * g * (np.abs(X_i - X_best) + np.abs(X_i - X_worst))
                
                # Sınır kontrolü (Clip) ve filtreleme
                new_population[i] = np.clip(new_population[i], self.LB, self.UB)

            # Geçmiş pozisyonları güncelle
            prev_population = [np.copy(p) for p in population]
            population = new_population

            # Yeni pozisyonları değerlendir ve sonuçları kaydet
            for i in range(self.pop_size):
                layers, lr, dropout = self.vector_to_arch(population[i])
                try:
                    model = create_dynamic_model(layers, lr, dropout)
                    res = evaluate_model(model, self.data)
                    
                    # Eğer yeni fitness eskisinden veya başlangıç değerinden iyiyse güncelle
                    if res["fitness"] > fitness_scores[i] or fitness_scores[i] == -1000.0:
                        fitness_scores[i] = res["fitness"]
                        
                    # CSV Kaydı
                    self.write_to_csv([
                        "DBO", t, i + 1, str(layers), lr, dropout, 
                        res["accuracy"], res["parameters"], res["training_time"], res["fitness"]
                    ])
                    
                    if res["fitness"] > best_fitness:
                        best_fitness = res["fitness"]
                        X_best = np.copy(population[i])
                        best_overall_res = res.copy()
                        
                except Exception as e:
                    print(f"!!! DBO Gen {t} Hatası (Beetle {i+1} atlandı): {e}")
                    # Hata durumunda bireyin pozisyonunu eski başarılı pozisyona geri döndür
                    population[i] = np.copy(prev_population[i])
                    continue
            
            print(f"[DBO] Generation {t}/{self.generations} | Best Fitness: {best_fitness:.2f}")
            
        return best_overall_res
