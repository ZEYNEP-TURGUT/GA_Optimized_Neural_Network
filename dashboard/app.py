"""
NAS Research Framework - Profesyonel Analiz Dashboard'u
Geliştirmeler: Yakınsama Grafikleri, İstatistiksel Özet ve Detaylı Model Paneli
"""
import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- SAYFA KONFİGÜRASYONU ---
st.set_page_config(page_title="NAS Research Framework", layout="wide", page_icon="🧬")

# --- STYLES ---
st.markdown("""
<style>
    .metric-card { background-color: #f0f2f6; padding: 15px; border-radius: 10px; border-left: 5px solid #4CAF50; }
    .best-model-box { background-color: #e8f4f8; padding: 20px; border-radius: 15px; border: 1px solid #0077b6; }
</style>
""", unsafe_allow_html=True)

CSV_PATH = "results/simulation_history.csv"

# --- HELPER FUNCTIONS ---
def load_data():
    if os.path.exists(CSV_PATH):
        try:
            df = pd.read_csv(CSV_PATH)
            # Güvenlik amacıyla yalnızca modern 5 algoritmayı kabul et
            allowed_algos = ["PSO", "GWO", "DE", "DBO", "ZOA"]
            df = df[df["algorithm"].isin(allowed_algos)]
            # Eğer generation None ise iteration'ı temel al
            df['step'] = df.apply(lambda x: x['generation'] if str(x['generation']) != 'None' else x['iteration'], axis=1)
            return df
        except: return None
    return None

def format_arch(arch_str):
    return str(arch_str).replace("'", "").replace('"', "")

# --- DATA CARDS & PANELS ---
def render_best_model_panel(best_row):
    st.markdown("### 🏆 Best Model Full Details")
    with st.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Algorithm", best_row['algorithm'])
        c2.metric("Accuracy", f"%{best_row['accuracy']*100:.2f}")
        c3.metric("Fitness", f"{best_row['fitness']:.4f}")
        c4.metric("Parameters", f"{int(best_row['parameters']):,}")
        
        with st.expander("🔍 Detaylı Mimari ve Hiperparametreler", expanded=True):
            sub1, sub2, sub3 = st.columns(3)
            sub1.write(f"**Katman Yapısı:** `{format_arch(best_row['layer_structure'])}`")
            sub2.write(f"**Öğrenme Hızı:** `{best_row['learning_rate']}`")
            sub3.write(f"**Dropout Oranı:** `{best_row['dropout_rate']}`")
            
            sub4, sub5 = st.columns(2)
            sub4.write(f"**Eğitim Süresi:** `{best_row['training_time']:.2f} saniye`")
            sub5.write(f"**Adım (Gen/Iter):** `{best_row['step']}`")

# --- MAIN DASHBOARD LOGIC ---
df = load_data()

if df is not None:
    # --- YAN PANEL ---
    st.sidebar.title("🧬 NAS Controller")
    all_algos = df["algorithm"].unique().tolist()
    selected_algos = st.sidebar.multiselect("Algoritmaları Karşılaştır", all_algos, default=all_algos)
    
    filtered_df = df[df["algorithm"].isin(selected_algos)]

    if not filtered_df.empty:
        # 1. EN İYİ MODEL PANELİ
        best_overall = filtered_df.sort_values("fitness", ascending=False).iloc[0]
        render_best_model_panel(best_overall)
        
        st.divider()

        # 2. YAKINSAMA GRAFİKLERİ (CONVERGENCE)
        st.subheader("📈 Convergence Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Fitness Convergence Analysis**")
            fig_fit, ax_fit = plt.subplots(figsize=(10, 5))
            sns.lineplot(data=filtered_df, x="step", y="fitness", hue="algorithm", marker="o", ax=ax_fit)
            ax_fit.set_title("Fitness Development Over Steps")
            st.pyplot(fig_fit)
            
        with col2:
            st.markdown("**Accuracy Evolution**")
            fig_acc, ax_acc = plt.subplots(figsize=(10, 5))
            sns.lineplot(data=filtered_df, x="step", y="accuracy", hue="algorithm", marker="s", ax=ax_acc)
            ax_acc.set_title("Accuracy Development Over Steps")
            st.pyplot(fig_acc)

        st.divider()

        # 3. İSTATİSTİKSEL ÖZET TABLOSU
        st.subheader("📊 Algorithm Performance Summary")
        summary_df = filtered_df.groupby("algorithm").agg({
            "fitness": ["max", "mean"],
            "accuracy": ["max", "mean"],
            "training_time": "mean",
            "parameters": "min"
        }).reset_index()
        
        # Sütun isimlerini düzelt
        summary_df.columns = ["Algorithm", "Best Fitness", "Avg Fitness", "Best Accuracy", "Avg Accuracy", "Avg Train Time", "Best Parameters"]
        
        # Formatlama ve Highlight
        styled_df = summary_df.sort_values("Best Fitness", ascending=False).style.format({
            "Best Fitness": "{:.4f}", "Avg Fitness": "{:.4f}",
            "Best Accuracy": "{:.2%}", "Avg Accuracy": "{:.2%}",
            "Avg Train Time": "{:.2f}s", "Best Parameters": "{:,}"
        }).highlight_max(subset=["Best Fitness", "Best Accuracy"], color='#d1e7dd')
        
        st.write(styled_df)

        st.divider()

        # 4. EK ANALİZLER (SCATTER)
        st.subheader("🔍 Efficiency Analysis (Accuracy vs Params)")
        fig_ext, ax_ext = plt.subplots(figsize=(12, 5))
        sns.scatterplot(data=filtered_df, x="parameters", y="accuracy", hue="algorithm", size="fitness", sizes=(40, 400), alpha=0.6, ax=ax_ext)
        plt.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig_ext)

        # 5. VERİ İNDİRME
        st.sidebar.divider()
        st.sidebar.download_button("📥 Tüm Verileri İndir (CSV)", filtered_df.to_csv(index=False), "nas_research_data.csv", "text/csv")

    else:
        st.warning("Analiz için lütfen en az bir algoritma seçin.")
else:
    st.info("📉 Veri dosyası bulunamadı. Lütfen önce simülasyonları çalıştırın (`python main.py`).")

if st.sidebar.button("🔄 Verileri Yenile"):
    st.rerun()
