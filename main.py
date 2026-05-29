"""
Ana Kontrol Merkezi (Main)
Tüm Metaheuristic NAS algoritmalarını tetikler.
"""
from models.network_builder import prepare_data
from algorithms.pso import run_pso
from algorithms.gwo import run_gwo
from algorithms.differential_evolution import DifferentialEvolutionNAS
from algorithms.dung_beetle_optimizer import DungBeetleOptimizerNAS
from algorithms.zoa import ZebraNAS
import os

def main():
    print("[SİSTEM] Başlatılıyor...")
    data = prepare_data()
    
    # --- OPTIMIZATION METHODS ---
    print("\n" + "="*40 + "\n   1. PSO\n" + "="*40)
    run_pso(num_particles=4, num_iterations=3, data=data)

    print("\n" + "="*40 + "\n   2. GWO\n" + "="*40)
    run_gwo(num_wolves=4, num_iterations=3, data=data)

    print("\n" + "="*40 + "\n   3. DIFFERENTIAL EVOLUTION\n" + "="*40)
    de = DifferentialEvolutionNAS(data, pop_size=6, generations=3)
    de.run()

    print("\n" + "="*40 + "\n   4. DUNG BEETLE OPTIMIZER\n" + "="*40)
    dbo = DungBeetleOptimizerNAS(data, pop_size=6, generations=3)
    dbo.run()

    print("\n" + "="*40 + "\n   5. ZEBRA OPTIMIZATION ALGORITHM\n" + "="*40)
    zoa = ZebraNAS(data, pop_size=6, generations=3)
    zoa.run()

    print("\n" + "="*40 + "\nSİSTEM TAMAMLANDI. 'streamlit run dashboard/app.py'\n" + "="*40)

if __name__ == "__main__":
    main()
