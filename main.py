"""
Ana Kontrol Merkezi (Main)
Tüm Metaheuristic NAS algoritmalarını tetikler.
"""
from models.network_builder import prepare_data
from algorithms.genetic_algorithm import GeneticNAS
from algorithms.random_search import RandomSearchNAS
from algorithms.pso import run_pso
from algorithms.gwo import run_gwo
from algorithms.simulated_annealing import run_simulated_annealing
from algorithms.differential_evolution import DifferentialEvolutionNAS
import os

def main():
    print("[SİSTEM] Başlatılıyor...")
    data = prepare_data()
    
    # --- BASELINE METHOD ---
    print("\n" + "="*40 + "\n   BASELINE: RANDOM SEARCH\n" + "="*40)
    rs = RandomSearchNAS(data, iterations=6)
    rs.run()

    # --- OPTIMIZATION METHODS ---
    print("\n" + "="*40 + "\n   1. GENETIC ALGORITHM\n" + "="*40)
    ga = GeneticNAS(data, pop_size=6, generations=3)
    ga.run()
    
    print("\n" + "="*40 + "\n   2. DIFFERENTIAL EVOLUTION\n" + "="*40)
    de = DifferentialEvolutionNAS(data, pop_size=6, generations=3)
    de.run()

    print("\n" + "="*40 + "\n   3. PSO\n" + "="*40)
    run_pso(num_particles=4, num_iterations=3, data=data)

    print("\n" + "="*40 + "\n   4. GWO\n" + "="*40)
    run_gwo(num_wolves=4, num_iterations=3, data=data)

    print("\n" + "="*40 + "\n   5. SIMULATED ANNEALING\n" + "="*40)
    run_simulated_annealing(max_iterations=10, data=data)

    print("\n" + "="*40 + "\nSİSTEM TAMAMLANDI. 'streamlit run dashboard/app.py'\n" + "="*40)

if __name__ == "__main__":
    main()
