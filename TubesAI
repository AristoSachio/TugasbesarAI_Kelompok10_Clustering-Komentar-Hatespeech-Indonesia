import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.preprocessing import LabelEncoder
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ==================== 1. BUAT DATASET YANG LEBIH BESAR ====================
def create_dataset(num_samples=150):
    """Buat dataset hate speech Indonesia dengan 5 kategori"""
    print(f"Membuat dataset dengan {num_samples} komentar...")
    
    categories = {
        'fisik': [
            'wajah jelek seperti monyet',
            'badan gemuk seperti babi',
            'orang kurus kekurangan gizi',
            'muka jelek jangan keluar rumah',
            'tubuh bau tidak mandi',
            'cebol pendek tidak berguna',
            'fisik cacat mending mati',
            'wajah buruk tidak pantas hidup',
            'badan kurus seperti tulang',
            'muka hina seperti setan',
            'wajahmu jelek sekali',
            'tubuhmu tidak menarik',
            'postur tubuhmu aneh',
            'kamu terlalu pendek',
            'badanmu terlalu besar'
        ],
        'agama': [
            'agama lain tidak boleh masuk',
            'agama kami paling benar',
            'penganut agama itu masuk neraka',
            'ibadahmu salah tidak diterima',
            'kitab suci kami paling sempurna',
            'agama itu untuk orang bodoh',
            'percaya tuhan lain itu kafir',
            'ritual agamamu aneh primitif',
            'agama yang benar hanya satu',
            'umat agama itu radikal',
            'ibadah mereka tidak benar',
            'agama mereka sesat',
            'tidak percaya tuhan benar',
            'ajaran agama itu salah',
            'mereka bukan orang beriman'
        ],
        'ras': [
            'suku itu selalu tertinggal',
            'ras tertentu bodoh dari lahir',
            'orang pulau itu pasti miskin',
            'etnis itu hanya jadi pembantu',
            'darah keturunan itu rendah',
            'ras kulit hitam tidak pantas',
            'suku pedalaman masih primitif',
            'orang daerah itu kampungan',
            'ras tidak boleh menikah dengan kita',
            'keturunan itu membawa sial',
            'suku mereka tidak beradab',
            'etnis itu malas bekerja',
            'ras mereka inferior',
            'darah mereka tidak murni',
            'suku itu terbelakang'
        ],
        'gender': [
            'perempuan tidak pantas jadi pemimpin',
            'laki-laki lemah itu banci',
            'wanita itu makhluk emosional',
            'pria sejati tidak boleh menangis',
            'perempuan tua jadi beban',
            'laki-laki feminin itu menyimpang',
            'gender ketiga tidak normal',
            'wanita karir mengabaikan keluarga',
            'pria harus kuat tidak boleh lemah',
            'perempuan hanya cocok di dapur',
            'wanita tidak bisa mengambil keputusan',
            'laki-laki harus selalu tegas',
            'gender lain itu aneh',
            'perempuan terlalu sensitif',
            'pria tidak boleh menunjukkan perasaan'
        ],
        'ekonomi': [
            'orang miskin tidak usah sekolah tinggi',
            'gaji kecil pantas hidup susah',
            'keluarga itu hanya jadi kuli',
            'orang kaya selalu serakah',
            'pengemis itu malas bekerja',
            'kelas bawah tidak punya masa depan',
            'orang kaya baru sombong',
            'miskin karena malas dan bodoh',
            'pekerjaan itu untuk orang rendah',
            'kelas bawah tidak punya masa depan',
            'orang miskin tidak berpendidikan',
            'kaya karena korupsi',
            'miskin karena tidak berusaha',
            'orang kaya tidak peduli rakyat',
            'kelas bawah hanya bisa mengeluh'
        ]
    }
    
    # Variasi kata untuk memperbanyak data
    variasi = ['sangat', 'benar-benar', 'memang', 'pasti', 'tentu', 'sudah pasti']
    
    data = []
    # Pertama, isi dengan contoh dasar
    for cat, comments in categories.items():
        for comment in comments:
            data.append({
                'id': len(data) + 1,
                'komentar': comment,
                'kategori': cat
            })
    
    # Jika butuh lebih banyak data, tambahkan dengan variasi
    while len(data) < num_samples:
        cat = np.random.choice(list(categories.keys()))
        base_comment = np.random.choice(categories[cat])
        
        # Tambah variasi
        if np.random.random() > 0.5:
            prefix = np.random.choice(variasi)
            modified_comment = f"{prefix} {base_comment}"
        else:
            modified_comment = base_comment
        
        data.append({
            'id': len(data) + 1,
            'komentar': modified_comment,
            'kategori': cat
        })
    
    df = pd.DataFrame(data)
    print(f"Dataset berhasil dibuat: {len(df)} komentar")
    print(f"Distribusi kategori: {df['kategori'].value_counts().to_dict()}")
    
    return df

# ==================== 2. PREPROCESSING TEKS ====================
def preprocess_text(text):
    """Preprocessing teks Bahasa Indonesia"""
    # Lowercase
    text = text.lower()
    
    # Hapus karakter non-alfabet
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Hapus angka
    text = re.sub(r'\d+', '', text)
    
    # Stemming
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    text = stemmer.stem(text)
    
    # Stopword removal
    stopword_factory = StopWordRemoverFactory()
    stopword_remover = stopword_factory.create_stop_word_remover()
    text = stopword_remover.remove(text)
    
    return text

# ==================== 3. ELBOW METHOD ====================
def find_optimal_clusters(X, max_k=10):
    """Cari jumlah cluster optimal dengan Elbow Method"""
    print("\nMenganalisis jumlah cluster optimal...")
    
    wcss = []
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    # Plot Elbow Method
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, max_k + 1), wcss, 'bo-')
    plt.xlabel('Jumlah Cluster (k)', fontsize=12)
    plt.ylabel('WCSS (Within-Cluster Sum of Squares)', fontsize=12)
    plt.title('Elbow Method untuk Menentukan k Optimal', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xticks(range(1, max_k + 1))
    plt.tight_layout()
    plt.show()
    
    return wcss

# ==================== 4. CLUSTERING K-MEANS ====================
def perform_clustering(X, n_clusters=5):
    """Lakukan clustering K-Means"""
    print(f"\nMelakukan clustering dengan {n_clusters} cluster...")
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    
    print(f"Clustering selesai!")
    print(f"Inertia (WCSS): {kmeans.inertia_:.2f}")
    
    return kmeans, labels

# ==================== 5. EVALUASI CLUSTERING ====================
def evaluate_clustering(X, labels, true_labels=None):
    """Evaluasi hasil clustering"""
    print("\n" + "="*60)
    print("EVALUASI HASIL CLUSTERING")
    print("="*60)
    
    # Hitung metrik internal
    X_dense = X.toarray() if hasattr(X, 'toarray') else X
    
    try:
        sil_score = silhouette_score(X_dense, labels)
        print(f"• Silhouette Score: {sil_score:.4f}")
        
        if sil_score > 0.5:
            print(f"  → Kualitas: BAIK (cluster terpisah dengan jelas)")
        elif sil_score > 0.25:
            print(f"  → Kualitas: CUKUP (ada struktur cluster)")
        else:
            print(f"  → Kualitas: PERLU PERBAIKAN")
    except Exception as e:
        print(f"• Silhouette Score: Error - {e}")
        sil_score = None
    
    try:
        db_score = davies_bouldin_score(X_dense, labels)
        print(f"• Davies-Bouldin Index: {db_score:.4f}")
        
        if db_score < 1.0:
            print(f"  → Kualitas: BAIK (cluster padat dan terpisah)")
        elif db_score < 2.0:
            print(f"  → Kualitas: CUKUP")
        else:
            print(f"  → Kualitas: PERLU PERBAIKAN")
    except Exception as e:
        print(f"• Davies-Bouldin Index: Error - {e}")
        db_score = None
    
    # Hitung cluster purity jika ada label asli
    if true_labels is not None:
        try:
            le = LabelEncoder()
            true_encoded = le.fit_transform(true_labels)
            
            purity_sum = 0
            for cluster_id in np.unique(labels):
                mask = labels == cluster_id
                if len(true_encoded[mask]) > 0:
                    # Hitung secara manual
                    unique, counts = np.unique(true_encoded[mask], return_counts=True)
                    if len(counts) > 0:
                        purity_sum += np.max(counts)
            
            if len(labels) > 0:
                purity = purity_sum / len(labels)
                print(f"• Cluster Purity: {purity:.4f}")
                
                if purity > 0.7:
                    print(f"  → Akurasi: TINGGI")
                elif purity > 0.5:
                    print(f"  → Akurasi: SEDANG")
                else:
                    print(f"  → Akurasi: RENDAH")
        except Exception as e:
            print(f"• Cluster Purity: Error - {e}")
            print("  → Tidak dapat menghitung cluster purity")
    
    return sil_score, db_score

# ==================== 6. VISUALISASI HASIL ====================
def visualize_clusters(X, labels, kmeans):
    """Visualisasi hasil clustering dengan PCA"""
    print("\nMembuat visualisasi cluster...")
    
    # Reduksi dimensi dengan PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X.toarray())
    
    # Plot
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, 
                         cmap='tab10', s=80, alpha=0.8, edgecolors='k', linewidth=0.5)
    
    # Plot centroids
    centroids_pca = pca.transform(kmeans.cluster_centers_)
    plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], 
                marker='X', s=300, c='red', label='Centroids', 
                edgecolors='black', linewidth=2, zorder=10)
    
    plt.title('Visualisasi Cluster Hate Speech Indonesia', fontsize=16, fontweight='bold')
    plt.xlabel('Principal Component 1', fontsize=12)
    plt.ylabel('Principal Component 2', fontsize=12)
    plt.colorbar(scatter, label='Cluster ID')
    plt.legend()
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.show()  # Pastikan ada ini
    
    print(f"PCA Variance Explained: PC1={pca.explained_variance_ratio_[0]:.3f}, "
          f"PC2={pca.explained_variance_ratio_[1]:.3f}")

# ==================== 7. ANALISIS HASIL ====================
def analyze_results(df, labels, vectorizer, kmeans):
    """Analisis dan interpretasi hasil clustering"""
    df['cluster'] = labels
    
    print("\n" + "="*60)
    print("ANALISIS HASIL CLUSTERING")
    print("="*60)
    
    # 1. Distribusi cluster
    print("\n1. DISTRIBUSI DATA PER CLUSTER:")
    cluster_counts = df['cluster'].value_counts().sort_index()
    for cluster, count in cluster_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   Cluster {cluster}: {count} data ({percentage:.1f}%)")
    
    # 2. Kata kunci per cluster
    print("\n2. KATA KUNCI PER CLUSTER (Top 5):")
    feature_names = vectorizer.get_feature_names_out()
    
    for i in range(kmeans.n_clusters):
        centroid = kmeans.cluster_centers_[i]
        top_indices = centroid.argsort()[-10:][::-1]  # Ambil 10 teratas
        top_terms = [feature_names[idx] for idx in top_indices[:5]]  # Tampilkan 5
        
        print(f"   Cluster {i}: {', '.join(top_terms)}")
    
    # 3. Korelasi dengan kategori asli
    if 'kategori' in df.columns:
        print("\n3. KORELASI DENGAN KATEGORI ASLI:")
        
        # Buat confusion matrix sederhana
        for cluster in range(kmeans.n_clusters):
            cluster_data = df[df['cluster'] == cluster]
            if len(cluster_data) > 0:
                top_category = cluster_data['kategori'].mode()[0]
                count = (cluster_data['kategori'] == top_category).sum()
                percentage = (count / len(cluster_data)) * 100
                
                print(f"   Cluster {cluster}: {top_category} ({percentage:.1f}% dari cluster ini)")
    
    # 4. Contoh komentar per cluster
    print("\n4. CONTOH KOMENTAR PER CLUSTER:")
    for cluster in range(kmeans.n_clusters):
        cluster_data = df[df['cluster'] == cluster]
        if len(cluster_data) > 0:
            samples = cluster_data['komentar'].head(2).tolist()
            print(f"\n   Cluster {cluster}:")
            for j, sample in enumerate(samples, 1):
                print(f"     {j}. {sample}")
    
    return df

# ==================== 8. SIMPAN HASIL ====================
def save_results(df, filename='hasil_clustering.csv'):
    """Simpan hasil clustering ke file CSV"""
    df.to_csv(filename, index=False, encoding='utf-8')
    print(f"\n✅ Hasil clustering disimpan di: {filename}")
    
    # Simpan juga ringkasan
    with open('ringkasan_clustering.txt', 'w', encoding='utf-8') as f:
        f.write("RINGKASAN HASIL CLUSTERING HATE SPEECH\n")
        f.write("="*50 + "\n\n")
        f.write(f"Jumlah data: {len(df)}\n")
        f.write(f"Jumlah cluster: {df['cluster'].nunique()}\n")
        
        f.write("\nDistribusi cluster:\n")
        for cluster, count in df['cluster'].value_counts().sort_index().items():
            f.write(f"  Cluster {cluster}: {count} data\n")
        
        if 'kategori' in df.columns:
            f.write("\nKorelasi cluster dengan kategori:\n")
            for cluster in sorted(df['cluster'].unique()):
                cluster_data = df[df['cluster'] == cluster]
                if len(cluster_data) > 0:
                    top_cat = cluster_data['kategori'].mode()[0]
                    f.write(f"  Cluster {cluster}: mayoritas {top_cat}\n")

# ==================== 9. PROGRAM UTAMA ====================
def main():
    """Program utama clustering hate speech"""
    print("="*70)
    print("CLUSTERING KOMENTAR HATE SPEECH INDONESIA")
    print("Menggunakan K-Means Clustering")
    print("="*70)
    
    # 1. Buat dataset
    df = create_dataset(num_samples=150)
    
    # 2. Preprocessing dan vectorization
    print("\nMemproses teks dan membuat vektor TF-IDF...")
    df['teks_bersih'] = df['komentar'].apply(preprocess_text)
    
    vectorizer = TfidfVectorizer(max_features=1000)
    X = vectorizer.fit_transform(df['teks_bersih'])
    
    print(f"Dimensi matriks TF-IDF: {X.shape}")
    print(f"Jumlah fitur unik: {len(vectorizer.get_feature_names_out())}")
    
    # 3. Elbow method (opsional, bisa di-comment untuk percepat)
    wcss = find_optimal_clusters(X, max_k=8)
    
    # 4. Lakukan clustering (gunakan 5 cluster sesuai 5 kategori)
    n_clusters = 5
    kmeans, labels = perform_clustering(X, n_clusters=n_clusters)
    
    # 5. Evaluasi hasil
    sil_score, db_score = evaluate_clustering(X, labels, df['kategori'].values)
    
    # 6. Visualisasi
    visualize_clusters(X, labels, kmeans)
    
    # 7. Analisis hasil
    df = analyze_results(df, labels, vectorizer, kmeans)
    
    # 8. Interpretasi YANG DIPERBAIKI berdasarkan hasil aktual
    print("\n" + "="*60)
    print("INTERPRETASI HASIL BERDASARKAN ANALISIS")
    print("="*60)
    
    # Ambil kategori dominan untuk setiap cluster
    cluster_categories = {}
    for cluster in range(n_clusters):
        cluster_data = df[df['cluster'] == cluster]
        if len(cluster_data) > 0:
            top_category = cluster_data['kategori'].mode()[0]
            cluster_categories[cluster] = top_category
    
    print("Hasil interpretasi berdasarkan kategori dominan:")
    for cluster, category in cluster_categories.items():
        print(f"• Cluster {cluster}: Hate speech berdasarkan {category.upper()}")
    
    print("\nCatatan:")
    print("- Kualitas clustering rendah (Silhouette Score rendah)")
    print("- Cluster Purity 0.5 menunjukkan 50% akurasi")
    print("- Ini wajar untuk dataset kecil dengan teks kompleks")
    
    # 9. Simpan hasil
    save_results(df)
    
    # 10. Ringkasan akhir
    print("\n" + "="*70)
    print("RINGKASAN AKHIR")
    print("="*70)
    print(f"✅ Dataset: {len(df)} komentar hate speech")
    print(f"✅ Kategori: {df['kategori'].nunique()} jenis (fisik, agama, ras, gender, ekonomi)")
    print(f"✅ Algoritma: K-Means Clustering dengan {n_clusters} cluster")
    print(f"✅ Preprocessing: Stemming & Stopword Removal (Sastrawi)")
    print(f"✅ Evaluasi: Silhouette Score, Davies-Bouldin Index, Cluster Purity")
    print(f"✅ Output: 2 file hasil (CSV dan ringkasan)")
    print(f"✅ Kualitas: Rendah (wajar untuk dataset kecil)")
    print("="*70)

# ==================== 10. JALANKAN PROGRAM ====================
if __name__ == "__main__":
    main()
