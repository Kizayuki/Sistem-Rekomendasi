import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px

# --- KONFIGURASI UTAMA APLIKASI ---
st.set_page_config(page_title="Sistem Rekomendasi Model AI", page_icon="🤖", layout="wide")

# --- FUNGSI GLOBAL: LOAD & PROSES DATA ---
@st.cache_data
def load_and_process_data():
    file_path = "CBF_Pemilihan_Model_AI.xlsx"
    try:
        # 1. Load Data Mentah
        df = pd.read_excel(file_path, sheet_name='1. Data Mentah', skiprows=3)
        df = df.dropna(how='all', axis=1).dropna(how='all', axis=0)
        
        # Bersihkan data numerik
        numeric_cols = ['Intelligence Index', 'Price ($)', 'Speed (tok/s)', 'Latency (s)', 'End-to-end (s)', 'Context Window (angka)']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna(subset=numeric_cols).reset_index(drop=True)
        
        # 2. Proses Normalisasi (Min-Max & Log10 untuk Context Window)
        df_norm = pd.DataFrame()
        df_norm['Log10_Context'] = np.log10(df['Context Window (angka)'])
        
        fitur_asli = ['Log10_Context', 'Intelligence Index', 'Price ($)', 'Speed (tok/s)', 'Latency (s)', 'End-to-end (s)']
        df_fitur = pd.DataFrame()
        df_fitur['Log10_Context'] = df_norm['Log10_Context']
        for col in fitur_asli[1:]:
            df_fitur[col] = df[col]
            
        for col in fitur_asli:
            MIN = df_fitur[col].min()
            MAX = df_fitur[col].max()
            df_norm[col + '_norm'] = (df_fitur[col] - MIN) / (MAX - MIN) if MAX != MIN else 0
                
        # Matrix vektor untuk perhitungan Cosine Similarity
        feature_matrix = df_norm[[col + '_norm' for col in fitur_asli]].values
        return df, feature_matrix, True
    except Exception as e:
        return None, None, False

# Load data secara global agar bisa dipakai di semua halaman
df, feature_matrix, data_loaded = load_and_process_data()


# =========================================================================
# DEFINISI HALAMAN-HALAMAN SESUAI STRUKTUR REKOMENDASI
# =========================================================================

# --- 1. HALAMAN UTAMA / DASHBOARD PENGGUNA (REKOMENDASI INTERAKTIF) ---
def halaman_utama():
    st.title("🎯 Halaman Utama / Dashboard Pengguna")
    st.subheader("Rekomendasi Interaktif Model AI")
    st.markdown("Temukan model AI (LLM) alternatif yang paling mirip dengan model acuan Anda.")
    st.divider()

    if not data_loaded:
        st.error("Gagal memuat data. Pastikan file 'CBF_Pemilihan_Model_AI.xlsx' ada di folder yang sama.")
        return

    # Input: Dropdown Pemilihan Model Acuan
    model_list = df['Model'].tolist()
    selected_model = st.selectbox("🔍 Pilih Model AI Acuan Anda:", model_list)
    
    if selected_model:
        idx = df[df['Model'] == selected_model].index[0]
        acuan = df.iloc[idx]
        selected_features = feature_matrix[idx].reshape(1, -1)
        
        # Hitung Cosine Similarity
        similarities = cosine_similarity(selected_features, feature_matrix).flatten()
        
        df_sim = df.copy()
        df_sim['Similarity'] = similarities
        df_sim = df_sim[df_sim['Model'] != selected_model]
        top5 = df_sim.sort_values(by='Similarity', ascending=False).head(5).reset_index(drop=True)
        
        # Tampilkan Spesifikasi Model Acuan saat ini
        st.markdown(f"### Spesifikasi Model Terpilih: **{selected_model}** ({acuan['Creator']})")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Intelligence Index", acuan['Intelligence Index'])
        c2.metric("Price ($)", f"${acuan['Price ($)']}")
        c3.metric("Speed (tok/s)", acuan['Speed (tok/s)'])
        c4.metric("Latency (s)", acuan['Latency (s)'])
        c5.metric("Context Window", acuan['Context Window (teks)'])
        
        st.divider()
        
        # Output: Tampilkan Top-5 Rekomendasi dalam Bentuk Kartu Visual
        st.subheader(f"🏆 Top-5 Alternatif Terbaik untuk {selected_model}")
        cols = st.columns(5)
        
        for i, row in top5.iterrows():
            with cols[i]:
                match_score = row['Similarity'] * 100
                st.info(f"**#{i+1} {row['Model']}**")
                st.markdown(f"🏢 *{row['Creator']}*")
                st.markdown(f"🎯 **Match: {match_score:.2f}%**")
                
                # Indikator Kelebihan (Badge Otomatis)
                if row['Price ($)'] < acuan['Price ($)']:
                    st.success("✅ Lebih Murah")
                if row['Speed (tok/s)'] > acuan['Speed (tok/s)']:
                    st.warning("⚡ Lebih Cepat")
                
                st.caption(f"Price: ${row['Price ($)']}")
                st.caption(f"Speed: {row['Speed (tok/s)']} tok/s")


# --- 2. HALAMAN ANALISIS DATA (DATA EXPLORER) ---
def halaman_analisis():
    st.title("📊 Halaman Analisis Data")
    st.subheader("Data Explorer & Visualisasi")
    st.markdown("Eksplorasi seluruh dataset 40 Model AI dan analisis tren performa.")
    st.divider()

    if not data_loaded:
        st.error("Data tidak tersedia.")
        return

    # Komponen 1: Tabel Interaktif (Datatable)
    st.markdown("### 📋 Tabel Spesifikasi Lengkap")
    st.dataframe(df[['Model', 'Creator', 'Context Window (teks)', 'Intelligence Index', 'Price ($)', 'Speed (tok/s)', 'Latency (s)', 'End-to-end (s)']], use_container_width=True)
    
    st.divider()
    
    # Komponen 2: Visualisasi Grafik Sebar (Scatter Plot)
    st.markdown("### 📈 Analisis Grafik Sebar: Harga vs Kepintaran")
    fig_scatter = px.scatter(
        df, x="Price ($)", y="Intelligence Index", color="Creator",
        hover_name="Model", size="Context Window (angka)",
        title="Sebaran Model AI (Ukuran balon mencerminkan luasnya Context Window)",
        labels={"Price ($)": "Harga per 1M Token ($)", "Intelligence Index": "Skor Kepintaran"}
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()

    # Komponen 3: Bar Chart Perbandingan Kecepatan
    st.markdown("### ⚡ Top 10 Model Tercepat")
    top_speed = df.sort_values(by="Speed (tok/s)", ascending=False).head(10)
    fig_bar = px.bar(
        top_speed, x="Speed (tok/s)", y="Model", color="Creator", orientation='h',
        title="10 Model AI dengan Token Tercepat per Detik"
    )
    fig_bar.update_layout(yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_bar, use_container_width=True)


# --- 3. HALAMAN "BEHIND THE SCIENCE" / CARA KERJA (OPSIONAL) ---
def halaman_cara_kerja():
    st.title("⚙️ Halaman \"Behind the Science\"")
    st.subheader("Cara Kerja Sistem Rekomendasi")
    st.markdown("Penjelasan teknis bagaimana sistem membaca file Excel dan menghitung kemiripan model.")
    st.divider()
    
    st.markdown("""
    Sistem interface ini mengadopsi penuh formula matematika yang Anda buat pada **Sheet 2 (Normalisasi)** dan **Sheet 3 (Similarity & Ranking)** di file Excel asli Anda.
    
    ### 🧬 Alur Algoritma Content-Based Filtering:
    
    1. **Ekstraksi Fitur (Feature Extraction)**
       Sistem membaca 6 atribut kuantitatif dari model AI: *Context Window, Intelligence Index, Price, Speed, Latency,* dan *End-to-end Response*.
       
    2. **Transformasi Logaritmik ($Log_{10}$)**
       Khusus untuk atribut **Context Window**, nilai aslinya diubah menggunakan rumus Logaritma Basis 10 sebelum diproses. Hal ini dilakukan karena rentang datanya sangat timpang (dari ratusan ribu hingga jutaan token) agar tidak merusak bobot atribut lainnya.
       
    3. **Normalisasi Min-Max (Min-Max Scaling)**
       Semua data numerik ditransformasikan ke dalam skala **0 hingga 1** menggunakan rumus:
       $$x' = \\frac{x - Min}{Max - Min}$$
       Langkah ini krusial agar atribut dengan nominal kecil (seperti Harga senilai $0.08) tidak kalah dominan dari atribut dengan nominal besar (seperti Kecepatan senilai 388 tok/s).
       
    4. **Perhitungan Cosine Similarity**
       Sistem mencari kedekatan arah atau sudut vektor antara model acuan ($A$) dengan model lainnya ($B$) menggunakan rumus:
       $$\\text{Similarity}(A, B) = \\frac{A \\cdot B}{\\|A\\| \\|B\\|}$$
       Skor berkisar antara `0.0` (tidak mirip sama sekali) hingga `1.0` (identik/100% mirip). Hasil inilah yang kemudian diurutkan untuk memunculkan **Top-5 Rekomendasi** di Halaman Utama.
    """)


# =========================================================================
# ROUTING NAVIGATION (NAVIGASI MULTI-HALAMAN DI SIDEBAR)
# =========================================================================

# Daftarkan halaman ke fungsi navigasi Streamlit
pages = {
    "Menu Utama": [
        st.Page(halaman_utama, title="Halaman Utama", icon="🎯"),
    ],
    "Analisis & Teknis": [
        st.Page(halaman_analisis, title="Halaman Analisis Data", icon="📊"),
        st.Page(halaman_cara_kerja, title="Behind the Science", icon="⚙️"),
    ]
}

# Jalankan navigasi otomatis (akan memunculkan menu di sebelah kiri screen)
pg = st.navigation(pages)
pg.run()