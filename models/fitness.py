"""
Fitness Fonksiyonu Modülü
Amaç: Modelleri doğruluk, hız ve hafiflik kriterlerine göre puanlar.
"""

def calculate_fitness(accuracy, parameters, training_time):
    """
    Fitness = (Accuracy * 100) - (Parameters * 0.000001) - (Time * 0.01)
    """
    # Doğruluğu 100 üzerinden değerlendiriyoruz
    acc_score = accuracy * 100
    
    # Parametre cezası (Daha hafif modeller için)
    param_penalty = parameters * 0.000001
    
    # Zaman cezası (Daha hızlı modeller için)
    time_penalty = training_time * 0.01
    
    fitness_score = acc_score - param_penalty - time_penalty
    
    return float(fitness_score)
