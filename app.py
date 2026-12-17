import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Konfigurasi Halaman & Tema
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Mall Customer Segmentation | K-Means Clustering",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY_DARK = "#0F172A"
NAVY_MID = "#1E293B"
PURPLE_PRIMARY = "#7C3AED"
PURPLE_LIGHT = "#EDE9FE"
PURPLE_DARK = "#5B21B6"
SLATE_TEXT = "#334155"
BG_LIGHT = "#F8FAFC"

CLUSTER_COLORS = {
    "Cluster 1: Standard Customers": "#6366F1",
    "Cluster 2: High Value Customers": "#7C3AED",
    "Cluster 3: Low Income Customers": "#0EA5E9",
    "Cluster 4: Careful Customers": "#F59E0B",
    "Cluster 5: Target Customers": "#EC4899",
}

CLUSTER_PROFILES = {
    "standard": {
        "order": 1,
        "label": "Cluster 1: Standard Customers",
        "short_name": "Standard Customers",
        "badge": "Pendapatan Menengah • Pengeluaran Menengah",
        "color": "#6366F1",
        "interpretation": (
            "Kelompok pelanggan mayoritas dengan tingkat pendapatan tahunan dan skor pengeluaran "
            "yang berada pada level menengah dan seimbang. Mereka berbelanja secara moderat dan konsisten."
        ),
        "strategy": (
            "Pertahankan loyalitas melalui program membership reguler, poin reward transaksi, "
            "bundling produk kebutuhan harian, serta promo musiman (akhir pekan atau hari besar)."
        ),
    },
    "high_value": {
        "order": 2,
        "label": "Cluster 2: High Value Customers",
        "short_name": "High Value Customers",
        "badge": "Pendapatan Tinggi • Pengeluaran Tinggi",
        "color": "#7C3AED",
        "interpretation": (
            "Segmen pelanggan paling bernilai (VIP) yang memiliki daya beli tinggi sekaligus "
            "intensitas belanja yang sangat aktif. Kontribusi kelompok ini sangat besar terhadap omzet mall."
        ),
        "strategy": (
            "Berikan layanan eksklusif seperti VIP Lounge, akses early-bird untuk koleksi terbaru, "
            "personal shopper, undangan acara privat, dan program loyalitas tier premium."
        ),
    },
    "low_income": {
        "order": 3,
        "label": "Cluster 3: Low Income Customers",
        "short_name": "Low Income Customers",
        "badge": "Pendapatan Rendah • Pengeluaran Rendah",
        "color": "#0EA5E9",
        "interpretation": (
            "Kelompok pelanggan dengan pendapatan tahunan rendah dan kecenderungan berbelanja yang hemat. "
            "Mereka sangat selektif terhadap harga dan hanya membeli kebutuhan yang paling penting."
        ),
        "strategy": (
            "Tawarkan produk ekonomis, paket hemat, kupon diskon nominal tetap, serta promo "
            "kebutuhan pokok agar tetap menarik kunjungan tanpa membebani anggaran pelanggan."
        ),
    },
    "careful": {
        "order": 4,
        "label": "Cluster 4: Careful Customers",
        "short_name": "Careful Customers",
        "badge": "Pendapatan Tinggi • Pengeluaran Rendah",
        "color": "#F59E0B",
        "interpretation": (
            "Pelanggan berpenghasilan tinggi namun sangat berhati-hati dan selektif dalam berbelanja. "
            "Mereka memiliki kapasitas finansial besar yang belum terkonversi menjadi transaksi."
        ),
        "strategy": (
            "Dorong konversi dengan kampanye berbasis kualitas dan nilai jangka panjang, garansi produk, "
            "voucher cashback untuk pembelian bernilai tinggi, dan pengalaman belanja yang terpercaya."
        ),
    },
    "target": {
        "order": 5,
        "label": "Cluster 5: Target Customers",
        "short_name": "Target Customers",
        "badge": "Pendapatan Rendah • Pengeluaran Tinggi",
        "color": "#EC4899",
        "interpretation": (
            "Segmen pelanggan yang umumnya berusia lebih muda dengan pendapatan relatif rendah, "
            "namun memiliki skor pengeluaran tinggi. Mereka antusias terhadap tren, promo, dan hiburan."
        ),
        "strategy": (
            "Optimalkan kampanye flash sale, diskon pelajar/mahasiswa, kolaborasi tenant F&B dan lifestyle, "
            "opsi pembayaran cicilan 0% atau e-wallet cashback, serta promosi aktif di media sosial."
        ),
    },
}


def inject_custom_css() -> None:
    """Apply modern navy-white-purple responsive dashboard styling."""
    st.markdown(
        f"""
        <style>
        /* Global font & background */
        .stApp {{
            background-color: {BG_LIGHT};
            color: {NAVY_DARK};
        }}

        /* Sidebar styling */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {NAVY_DARK} 0%, {NAVY_MID} 100%);
            border-right: 1px solid rgba(124, 58, 237, 0.25);
        }}
        [data-testid="stSidebar"] * {{
            color: #F8FAFC !important;
        }}
        [data-testid="stSidebar"] .stRadio > div {{
            gap: 0.35rem;
        }}
        [data-testid="stSidebar"] .stRadio label {{
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            transition: all 0.2s ease;
        }}
        [data-testid="stSidebar"] .stRadio label:hover {{
            background: rgba(124, 58, 237, 0.25);
            border-color: rgba(167, 139, 250, 0.6);
        }}

        /* Hero banner */
        .hero-banner {{
            background: linear-gradient(135deg, {NAVY_DARK} 0%, {NAVY_MID} 52%, {PURPLE_DARK} 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 16px;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
            margin-bottom: 1.5rem;
            border-left: 6px solid #A78BFA;
        }}
        .hero-badge {{
            display: inline-block;
            background: rgba(167, 139, 250, 0.22);
            color: #EDE9FE;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            border: 1px solid rgba(167, 139, 250, 0.45);
            margin-bottom: 0.65rem;
        }}
        .hero-title {{
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.25;
            margin: 0 0 0.5rem 0;
            color: #FFFFFF;
        }}
        .hero-subtitle {{
            font-size: 0.98rem;
            line-height: 1.55;
            color: #CBD5E1;
            margin: 0;
        }}

        /* Stat KPI Cards */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }}
        .kpi-card {{
            background: #FFFFFF;
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            border: 1px solid #E2E8F0;
            border-top: 4px solid {PURPLE_PRIMARY};
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(124, 58, 237, 0.12);
        }}
        .kpi-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.55rem;
        }}
        .kpi-label {{
            font-size: 0.85rem;
            font-weight: 600;
            color: #64748B;
        }}
        .kpi-icon {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: {PURPLE_LIGHT};
            color: {PURPLE_DARK};
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.1rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {NAVY_DARK};
            line-height: 1.2;
        }}
        .kpi-note {{
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.3rem;
        }}

        /* Section headers & content cards */
        .section-card {{
            background: #FFFFFF;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            border: 1px solid #E2E8F0;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }}
        .section-title {{
            font-size: 1.2rem;
            font-weight: 700;
            color: {NAVY_DARK};
            margin-bottom: 0.4rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }}
        .cluster-card {{
            background: #FFFFFF;
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            border: 1px solid #E2E8F0;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
            margin-bottom: 1rem;
        }}
        .cluster-badge {{
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }}

        /* Buttons */
        .stButton > button {{
            background: linear-gradient(135deg, {NAVY_MID} 0%, {PURPLE_PRIMARY} 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.6rem 1.25rem;
            transition: all 0.2s ease;
        }}
        .stButton > button:hover {{
            opacity: 0.94;
            box-shadow: 0 6px 16px rgba(124, 58, 237, 0.28);
        }}

        /* Responsive adjustments for tablets & smartphones */
        @media (max-width: 1024px) {{
            .kpi-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 640px) {{
            .kpi-grid {{
                grid-template-columns: 1fr;
            }}
            .hero-banner {{
                padding: 1.25rem 1.15rem;
            }}
            .hero-title {{
                font-size: 1.35rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(badge: str, title: str, subtitle: str) -> None:
    """Render a consistent navy-purple header banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{badge}</div>
            <div class="hero-title">{title}</div>
            <p class="hero-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(cards: list[dict]) -> None:
    """Render responsive HTML KPI statistic cards with icons."""
    cards_html = []
    for card in cards:
        cards_html.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-header">'
            f'<span class="kpi-label">{card["label"]}</span>'
            f'<span class="kpi-icon">{card["icon"]}</span>'
            f'</div>'
            f'<div class="kpi-value">{card["value"]}</div>'
            f'<div class="kpi-note">{card["note"]}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


@st.cache_data
def load_data() -> pd.DataFrame:
    """Load Mall_Customers.csv relative to this script."""
    data_path = Path(__file__).resolve().parent / "Mall_Customers.csv"
    return pd.read_csv(data_path)


def classify_centroid_profile(income: float, spending: float, inc_mid: float, spend_mid: float) -> str:
    """Classify a cluster centroid into its semantic segment based on actual mean income and spending."""
    if abs(income - inc_mid) <= 15 and abs(spending - spend_mid) <= 15:
        return "standard"
    if income >= inc_mid and spending >= spend_mid:
        return "high_value"
    if income < inc_mid and spending < spend_mid:
        return "low_income"
    if income >= inc_mid and spending < spend_mid:
        return "careful"
    return "target"


@st.cache_resource
def train_kmeans_pipeline(df: pd.DataFrame, n_clusters: int = 5) -> dict:
    """Run preprocessing, elbow WCSS sweep, K-Means clustering, evaluation, and dynamic cluster labeling."""
    feature_cols = ["Annual Income (k$)", "Spending Score (1-100)"]
    df_features = df.drop(columns=["CustomerID"]).copy()
    x_raw = df[feature_cols].to_numpy()

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)
    df_scaled = pd.DataFrame(x_scaled, columns=feature_cols)

    # Hitung WCSS untuk Elbow Method (K=1 s.d. K=10)
    k_values = list(range(1, 11))
    wcss_values = []
    for k in k_values:
        km_tmp = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        km_tmp.fit(x_scaled)
        wcss_values.append(float(km_tmp.inertia_))

    # Latih model K-Means final dengan K=5
    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", random_state=42, n_init=10)
    raw_labels = kmeans.fit_predict(x_scaled)

    # Kembalikan centroid ke skala asli untuk interpretasi yang akurat
    centroids_original = scaler.inverse_transform(kmeans.cluster_centers_)
    inc_mid = float(df["Annual Income (k$)"].mean())
    spend_mid = float(df["Spending Score (1-100)"].mean())

    # Petakan setiap raw cluster id ke profil semantik berdasarkan nilai rata-rata sebenarnya
    raw_to_key = {}
    used_keys = set()
    centroid_distances = []
    for raw_id in range(n_clusters):
        c_inc, c_spend = float(centroids_original[raw_id, 0]), float(centroids_original[raw_id, 1])
        key = classify_centroid_profile(c_inc, c_spend, inc_mid, spend_mid)
        centroid_distances.append((raw_id, c_inc, c_spend, key))

    for raw_id, c_inc, c_spend, key in centroid_distances:
        if key not in used_keys:
            raw_to_key[raw_id] = key
            used_keys.add(key)

    # Fallback apabila terdapat dua centroid pada kuadran serupa
    remaining_keys = [k for k in CLUSTER_PROFILES if k not in used_keys]
    for raw_id, _, _, _ in centroid_distances:
        if raw_id not in raw_to_key and remaining_keys:
            raw_to_key[raw_id] = remaining_keys.pop(0)

    df_clustered = df.copy()
    df_clustered["Raw_Cluster"] = raw_labels
    df_clustered["Profile_Key"] = df_clustered["Raw_Cluster"].map(raw_to_key)
    df_clustered["Cluster_Order"] = df_clustered["Profile_Key"].map(lambda k: CLUSTER_PROFILES[k]["order"])
    df_clustered["Cluster"] = df_clustered["Profile_Key"].map(lambda k: CLUSTER_PROFILES[k]["label"])

    # Susun ringkasan statistik aktual per cluster
    cluster_summary = (
        df_clustered.groupby(["Cluster_Order", "Profile_Key", "Cluster"], as_index=False)
        .agg(
            Jumlah_Anggota=("CustomerID", "count"),
            Rata_Rata_Usia=("Age", "mean"),
            Rata_Rata_Income=("Annual Income (k$)", "mean"),
            Rata_Rata_Spending=("Spending Score (1-100)", "mean"),
            Min_Income=("Annual Income (k$)", "min"),
            Max_Income=("Annual Income (k$)", "max"),
            Min_Spending=("Spending Score (1-100)", "min"),
            Max_Spending=("Spending Score (1-100)", "max"),
        )
        .sort_values("Cluster_Order")
        .reset_index(drop=True)
    )
    cluster_summary["Persentase (%)"] = (cluster_summary["Jumlah_Anggota"] / len(df_clustered) * 100).round(1)

    centroids_df = pd.DataFrame(
        {
            "Raw_Cluster": range(n_clusters),
            "Annual Income (k$)": centroids_original[:, 0],
            "Spending Score (1-100)": centroids_original[:, 1],
        }
    )
    centroids_df["Profile_Key"] = centroids_df["Raw_Cluster"].map(raw_to_key)
    centroids_df["Cluster_Order"] = centroids_df["Profile_Key"].map(lambda k: CLUSTER_PROFILES[k]["order"])
    centroids_df["Cluster"] = centroids_df["Profile_Key"].map(lambda k: CLUSTER_PROFILES[k]["label"])
    centroids_df = centroids_df.sort_values("Cluster_Order").reset_index(drop=True)

    sil_score = float(silhouette_score(x_scaled, raw_labels))
    dbi_score = float(davies_bouldin_score(x_scaled, raw_labels))

    return {
        "feature_cols": feature_cols,
        "df_no_id": df_features,
        "df_scaled": df_scaled,
        "scaler": scaler,
        "k_values": k_values,
        "wcss_values": wcss_values,
        "kmeans": kmeans,
        "raw_to_key": raw_to_key,
        "df_clustered": df_clustered,
        "cluster_summary": cluster_summary,
        "centroids_df": centroids_df,
        "silhouette_score": sil_score,
        "davies_bouldin_score": dbi_score,
    }


def build_cluster_scatter(
    df_clustered: pd.DataFrame,
    centroids_df: pd.DataFrame,
    new_customer: dict | None = None,
    title: str = "Visualisasi Hasil K-Means Clustering Pelanggan Mall",
) -> go.Figure:
    """Create an interactive Plotly scatter plot with cluster colors, centroids, and optional new customer marker."""
    ordered_labels = [CLUSTER_PROFILES[k]["label"] for k in ["standard", "high_value", "low_income", "careful", "target"]]

    fig = px.scatter(
        df_clustered,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        color="Cluster",
        category_orders={"Cluster": ordered_labels},
        color_discrete_map=CLUSTER_COLORS,
        hover_data={
            "CustomerID": True,
            "Gender": True,
            "Age": True,
            "Annual Income (k$)": True,
            "Spending Score (1-100)": True,
            "Cluster": True,
        },
        title=title,
        template="plotly_white",
    )
    fig.update_traces(marker=dict(size=10, opacity=0.86, line=dict(width=1, color="#FFFFFF")))

    # Tambahkan titik centroid masing-masing cluster
    fig.add_trace(
        go.Scatter(
            x=centroids_df["Annual Income (k$)"],
            y=centroids_df["Spending Score (1-100)"],
            mode="markers+text",
            name="Centroid Cluster",
            text=[f"C{row.Cluster_Order}" for row in centroids_df.itertuples()],
            textposition="top center",
            textfont=dict(size=12, color=NAVY_DARK, family="Arial Black"),
            marker=dict(
                symbol="star",
                size=19,
                color=NAVY_DARK,
                line=dict(width=2, color="#FACC15"),
            ),
            hovertemplate=(
                "<b>Centroid %{text}</b><br>"
                "Annual Income: %{x:.2f} k$<br>"
                "Spending Score: %{y:.2f}<extra></extra>"
            ),
        )
    )

    if new_customer is not None:
        fig.add_trace(
            go.Scatter(
                x=[new_customer["income"]],
                y=[new_customer["spending"]],
                mode="markers+text",
                name="Pelanggan Baru",
                text=["Pelanggan Baru"],
                textposition="bottom center",
                textfont=dict(size=12, color="#DC2626"),
                marker=dict(
                    symbol="diamond",
                    size=18,
                    color="#EF4444",
                    line=dict(width=2.5, color="#FFFFFF"),
                ),
                hovertemplate=(
                    "<b>Pelanggan Baru</b><br>"
                    f"Usia: {new_customer['age']} tahun<br>"
                    "Annual Income: %{x} k$<br>"
                    "Spending Score: %{y}<br>"
                    f"Prediksi: {new_customer['cluster_label']}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        height=540,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color=NAVY_DARK),
        legend=dict(
            title="Segmen Pelanggan",
            orientation="v",
            yanchor="top",
            y=1,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#E2E8F0",
            borderwidth=1,
        ),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_xaxes(title="Annual Income (k$)", gridcolor="#E2E8F0")
    fig.update_yaxes(title="Spending Score (1-100)", gridcolor="#E2E8F0")
    return fig


def render_histogram_chart(series: pd.Series, title: str, xlabel: str, color: str) -> plt.Figure:
    """Create a clean Matplotlib/Seaborn histogram with KDE curve."""
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    sns.histplot(series, bins=15, kde=True, color=color, edgecolor="#FFFFFF", alpha=0.85, ax=ax)
    ax.axvline(series.mean(), color=NAVY_DARK, linestyle="--", linewidth=1.6, label=f"Mean: {series.mean():.1f}")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=NAVY_DARK, pad=10)
    ax.set_xlabel(xlabel, fontsize=10, color=SLATE_TEXT)
    ax.set_ylabel("Frekuensi", fontsize=10, color=SLATE_TEXT)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Halaman 1: Dashboard (A)
# ---------------------------------------------------------------------------
def page_dashboard(df: pd.DataFrame, model_res: dict) -> None:
    render_hero(
        badge="MACHINE LEARNING WEB APP • K-MEANS CLUSTERING",
        title="Mall Customer Segmentation – Analisis Segmentasi Pelanggan Mall Menggunakan Algoritma K-Means Clustering",
        subtitle=(
            "Aplikasi analitik interaktif untuk mengelompokkan pelanggan mall berdasarkan usia, "
            "pendapatan tahunan (Annual Income), dan skor pengeluaran (Spending Score) guna "
            "mendukung pengambilan keputusan strategi pemasaran berbasis data."
        ),
    )

    render_kpi_cards(
        [
            {
                "label": "Total Pelanggan",
                "icon": "👥",
                "value": f"{len(df):,}",
                "note": f"Male: {(df['Gender'] == 'Male').sum()} • Female: {(df['Gender'] == 'Female').sum()}",
            },
            {
                "label": "Rata-rata Usia",
                "icon": "🎂",
                "value": f"{df['Age'].mean():.1f} thn",
                "note": f"Rentang: {df['Age'].min()} – {df['Age'].max()} tahun",
            },
            {
                "label": "Rata-rata Pendapatan",
                "icon": "💵",
                "value": f"&#36;{df['Annual Income (k$)'].mean():.1f}k",
                "note": f"Rentang: &#36;{df['Annual Income (k$)'].min()}k – &#36;{df['Annual Income (k$)'].max()}k",
            },
            {
                "label": "Rata-rata Spending Score",
                "icon": "🛍️",
                "value": f"{df['Spending Score (1-100)'].mean():.1f}",
                "note": f"Skala 1 – 100 (Median: {df['Spending Score (1-100)'].median():.0f})",
            },
        ]
    )

    col_left, col_right = st.columns([1.35, 1.0], gap="large")

    with col_left:
        st.subheader("📊 Visualisasi Ringkasan Sebaran Pelanggan")
        fig_overview = px.scatter(
            df,
            x="Annual Income (k$)",
            y="Spending Score (1-100)",
            color="Gender",
            size="Age",
            color_discrete_map={"Female": PURPLE_PRIMARY, "Male": NAVY_MID},
            hover_data=["CustomerID", "Age"],
            title="Hubungan Pendapatan Tahunan vs Spending Score (Ukuran = Usia)",
            template="plotly_white",
        )
        fig_overview.update_layout(height=410, margin=dict(l=15, r=15, t=50, b=15))
        st.plotly_chart(fig_overview, use_container_width=True)

    with col_right:
        st.subheader("🧩 Komposisi 5 Segmen Pelanggan")
        summary_df = model_res["cluster_summary"]
        fig_donut = px.pie(
            summary_df,
            values="Jumlah_Anggota",
            names="Cluster",
            hole=0.52,
            color="Cluster",
            color_discrete_map=CLUSTER_COLORS,
            title="Proporsi Jumlah Pelanggan per Cluster",
            template="plotly_white",
        )
        fig_donut.update_traces(textposition="inside", textinfo="percent+value")
        fig_donut.update_layout(height=410, showlegend=True, legend=dict(orientation="h", y=-0.18), margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">🧭 Ringkasan Alur Analisis</div>
            <p style="margin-bottom:0; color:#334155;">
                Gunakan menu navigasi di sidebar kiri untuk menelusuri seluruh tahapan pipeline Machine Learning:
                <b>Exploratory Data Analysis (EDA)</b> → <b>Data Preprocessing</b> → <b>Modeling & Visualisasi K-Means</b> →
                <b>Analisis Karakteristik & Evaluasi Model</b> → <b>Prediksi Pelanggan Baru</b> → <b>Kesimpulan Strategi Bisnis</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Halaman 2: Exploratory Data Analysis (B)
# ---------------------------------------------------------------------------
def page_eda(df: pd.DataFrame) -> None:
    render_hero(
        badge="TAHAP 1 • EXPLORATORY DATA ANALYSIS (EDA)",
        title="Eksplorasi & Pemahaman Karakteristik Dataset",
        subtitle="Inspeksi struktur dataset Mall_Customers.csv, kualitas data (missing values & duplikasi), statistik deskriptif, distribusi fitur, serta korelasi antarvariabel.",
    )

    missing_total = int(df.isnull().sum().sum())
    dup_total = int(df.duplicated().sum())

    render_kpi_cards(
        [
            {"label": "Jumlah Baris", "icon": "📄", "value": f"{df.shape[0]}", "note": "Total observasi pelanggan"},
            {"label": "Jumlah Kolom", "icon": "📊", "value": f"{df.shape[1]}", "note": ", ".join(df.columns)},
            {"label": "Missing Values", "icon": "✅" if missing_total == 0 else "⚠️", "value": f"{missing_total}", "note": "Tidak ada nilai kosong" if missing_total == 0 else "Perlu penanganan"},
            {"label": "Duplikasi Data", "icon": "✅" if dup_total == 0 else "⚠️", "value": f"{dup_total}", "note": "Seluruh data unik" if dup_total == 0 else "Terdapat baris ganda"},
        ]
    )

    tab_table, tab_quality, tab_dist, tab_corr = st.tabs(
        ["📋 Tabel Dataset & Statistik", "🔎 Cek Kualitas Data", "📈 Visualisasi Distribusi", "🔥 Heatmap Korelasi"]
    )

    with tab_table:
        st.subheader("Tabel Dataset Mall Customers")
        gender_filter = st.multiselect(
            "Filter berdasarkan Gender:",
            options=df["Gender"].unique().tolist(),
            default=df["Gender"].unique().tolist(),
        )
        filtered_df = df[df["Gender"].isin(gender_filter)] if gender_filter else df
        st.dataframe(filtered_df, use_container_width=True, height=320)

        st.subheader("Statistik Deskriptif Variabel Numerik")
        desc_df = df.drop(columns=["CustomerID"]).describe().T.round(2)
        st.dataframe(desc_df, use_container_width=True)

    with tab_quality:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.subheader("Pengecekan Missing Values per Kolom")
            missing_df = pd.DataFrame(
                {
                    "Kolom": df.columns,
                    "Tipe Data": df.dtypes.astype(str).values,
                    "Jumlah Missing": df.isnull().sum().values,
                    "Persentase Missing (%)": (df.isnull().mean().values * 100).round(2),
                }
            )
            st.dataframe(missing_df, use_container_width=True, hide_index=True)

        with col2:
            st.subheader("Pengecekan Duplikasi & Distribusi Gender")
            st.info(f"Jumlah baris terduplikasi pada dataset: **{dup_total} baris**.")
            gender_counts = df["Gender"].value_counts().reset_index()
            gender_counts.columns = ["Gender", "Jumlah"]
            fig_gender = px.bar(
                gender_counts,
                x="Gender",
                y="Jumlah",
                color="Gender",
                text="Jumlah",
                color_discrete_map={"Female": PURPLE_PRIMARY, "Male": NAVY_MID},
                template="plotly_white",
                title="Distribusi Gender Pelanggan",
            )
            fig_gender.update_layout(height=300, showlegend=False)
            st.plotly_chart(fig_gender, use_container_width=True)

    with tab_dist:
        st.subheader("Distribusi Usia, Annual Income, dan Spending Score")
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            fig_age = render_histogram_chart(df["Age"], "Distribusi Usia Pelanggan", "Usia (Tahun)", "#3B82F6")
            st.pyplot(fig_age, use_container_width=True)
            plt.close(fig_age)
        with c2:
            fig_inc = render_histogram_chart(
                df["Annual Income (k$)"], "Distribusi Annual Income", "Annual Income (k$)", PURPLE_PRIMARY
            )
            st.pyplot(fig_inc, use_container_width=True)
            plt.close(fig_inc)
        with c3:
            fig_spend = render_histogram_chart(
                df["Spending Score (1-100)"], "Distribusi Spending Score", "Spending Score (1-100)", "#EC4899"
            )
            st.pyplot(fig_spend, use_container_width=True)
            plt.close(fig_spend)

    with tab_corr:
        st.subheader("Heatmap Korelasi Antarvariabel Numerik")
        corr_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
        corr_matrix = df[corr_cols].corr()

        col_hm, col_note = st.columns([1.25, 1.0], gap="large")
        with col_hm:
            fig_hm, ax = plt.subplots(figsize=(6.4, 4.8))
            sns.heatmap(
                corr_matrix,
                annot=True,
                fmt=".3f",
                cmap="Purples",
                linewidths=1.2,
                linecolor="#FFFFFF",
                vmin=-1,
                vmax=1,
                square=True,
                ax=ax,
            )
            ax.set_title("Matriks Korelasi Pearson", fontsize=12, fontweight="bold", color=NAVY_DARK, pad=12)
            fig_hm.tight_layout()
            st.pyplot(fig_hm, use_container_width=True)
            plt.close(fig_hm)

        with col_note:
            age_spend_corr = corr_matrix.loc["Age", "Spending Score (1-100)"]
            inc_spend_corr = corr_matrix.loc["Annual Income (k$)", "Spending Score (1-100)"]
            st.markdown(
                f"""
                <div class="section-card">
                    <div class="section-title">💡 Insight Korelasi</div>
                    <ul style="color:#334155; line-height:1.65;">
                        <li><b>Age vs Spending Score ({age_spend_corr:.3f}):</b> Memiliki korelasi negatif moderat — pelanggan berusia lebih muda cenderung memiliki skor pengeluaran lebih tinggi.</li>
                        <li><b>Annual Income vs Spending Score ({inc_spend_corr:.3f}):</b> Korelasi linear mendekati nol, menandakan pendapatan tinggi tidak selalu berbanding lurus dengan pengeluaran sehingga sangat cocok disegmentasi menggunakan clustering non-linear (K-Means).</li>
                        <li><b>CustomerID</b> tidak diikutsertakan dalam korelasi karena hanya berfungsi sebagai nomor identitas unik pelanggan.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Halaman 3: Data Preprocessing (C)
# ---------------------------------------------------------------------------
def page_preprocessing(df: pd.DataFrame, model_res: dict) -> None:
    render_hero(
        badge="TAHAP 2 • DATA PREPROCESSING",
        title="Seleksi Fitur & Standardisasi Data",
        subtitle="Menghapus kolom CustomerID, memilih fitur clustering (Annual Income & Spending Score), dan melakukan standardisasi dengan StandardScaler agar skala kedua fitur seimbang.",
    )

    st.markdown(
        """
        <div class="section-card">
            <div class="section-title">🛠️ Langkah Preprocessing yang Diterapkan</div>
            <ol style="color:#334155; line-height:1.7; margin-bottom:0;">
                <li><b>Penghapusan Kolom Non-Informatif:</b> Kolom <code>CustomerID</code> dihapus karena hanya merupakan indeks unik dan tidak merepresentasikan perilaku belanja.</li>
                <li><b>Seleksi Fitur Clustering:</b> Menggunakan <code>Annual Income (k$)</code> dan <code>Spending Score (1-100)</code> sebagai dimensi utama segmentasi berbasis jarak Euclidean.</li>
                <li><b>Standardisasi (Z-Score Scaling):</b> Menerapkan <code>StandardScaler</code> (<code>z = (x - μ) / σ</code>) sehingga kedua fitur memiliki rata-rata <b>0</b> dan standar deviasi <b>1</b>.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df_before = df[model_res["feature_cols"]].copy()
    df_after = model_res["df_scaled"].copy()

    col_before, col_after = st.columns(2, gap="large")
    with col_before:
        st.subheader("Sebelum Preprocessing (Skala Asli)")
        st.caption(f"Kolom awal dataset: {', '.join(df.columns)} → setelah drop CustomerID & pilih 2 fitur:")
        st.dataframe(df_before.head(10), use_container_width=True)
        st.markdown("**Statistik Sebelum Scaling**")
        st.dataframe(df_before.describe().loc[["mean", "std", "min", "max"]].round(3), use_container_width=True)

    with col_after:
        st.subheader("Sesudah Preprocessing (StandardScaler)")
        st.caption("Hasil transformasi StandardScaler (Mean ≈ 0.000, Std ≈ 1.000):")
        st.dataframe(df_after.head(10).round(4), use_container_width=True)
        st.markdown("**Statistik Sesudah Scaling**")
        st.dataframe(df_after.describe().loc[["mean", "std", "min", "max"]].round(3), use_container_width=True)

    st.subheader("Perbandingan Distribusi Sebelum vs Sesudah Standardisasi")
    fig_comp = go.Figure()
    fig_comp.add_trace(
        go.Box(y=df_before["Annual Income (k$)"], name="Income (Asli)", marker_color=NAVY_MID)
    )
    fig_comp.add_trace(
        go.Box(y=df_before["Spending Score (1-100)"], name="Spending (Asli)", marker_color="#0EA5E9")
    )
    fig_comp.add_trace(
        go.Box(y=df_after["Annual Income (k$)"], name="Income (Scaled)", marker_color=PURPLE_PRIMARY)
    )
    fig_comp.add_trace(
        go.Box(y=df_after["Spending Score (1-100)"], name="Spending (Scaled)", marker_color="#EC4899")
    )
    fig_comp.update_layout(
        title="Perbandingan Rentang Nilai Fitur Sebelum & Sesudah StandardScaler",
        template="plotly_white",
        height=390,
        yaxis_title="Nilai",
    )
    st.plotly_chart(fig_comp, use_container_width=True)


# ---------------------------------------------------------------------------
# Halaman 4: Modeling K-Means & Visualisasi Clustering (D & E)
# ---------------------------------------------------------------------------
def page_modeling(model_res: dict) -> None:
    render_hero(
        badge="TAHAP 3 & 4 • K-MEANS CLUSTERING & VISUALISASI",
        title="Pemodelan K-Means Clustering & Visualisasi Sebaran Cluster",
        subtitle="Penentuan jumlah cluster optimal dengan Elbow Method (grafik WCSS), pelatihan K-Means menjadi 5 segmen pelanggan, serta visualisasi scatter plot interaktif beserta centroid.",
    )

    tab_elbow, tab_scatter = st.tabs(["📉 Elbow Method (WCSS)", "🎯 Scatter Plot Hasil Clustering"])

    with tab_elbow:
        col_chart, col_table = st.columns([1.45, 1.0], gap="large")
        wcss_df = pd.DataFrame(
            {
                "Jumlah Cluster (K)": model_res["k_values"],
                "WCSS (Inertia)": [round(val, 2) for val in model_res["wcss_values"]],
            }
        )

        with col_chart:
            fig_elbow = go.Figure()
            fig_elbow.add_trace(
                go.Scatter(
                    x=wcss_df["Jumlah Cluster (K)"],
                    y=wcss_df["WCSS (Inertia)"],
                    mode="lines+markers",
                    name="WCSS",
                    line=dict(color=PURPLE_PRIMARY, width=3),
                    marker=dict(size=9, color=NAVY_DARK),
                )
            )
            optimal_wcss = wcss_df.loc[wcss_df["Jumlah Cluster (K)"] == 5, "WCSS (Inertia)"].values[0]
            fig_elbow.add_trace(
                go.Scatter(
                    x=[5],
                    y=[optimal_wcss],
                    mode="markers+text",
                    name="Titik Siku Optimal (K = 5)",
                    text=[f"K = 5 Optimal<br>WCSS = {optimal_wcss:.2f}"],
                    textposition="top right",
                    marker=dict(size=15, color="#EC4899", symbol="circle-open", line=dict(width=3, color="#EC4899")),
                )
            )
            fig_elbow.update_layout(
                title="Elbow Method untuk Menentukan Jumlah Cluster Optimal",
                xaxis_title="Jumlah Cluster (K)",
                yaxis_title="Within-Cluster Sum of Squares (WCSS)",
                template="plotly_white",
                height=440,
                xaxis=dict(dtick=1),
            )
            st.plotly_chart(fig_elbow, use_container_width=True)

        with col_table:
            st.subheader("Tabel Nilai WCSS (K = 1 s.d. 10)")
            st.dataframe(wcss_df, use_container_width=True, hide_index=True, height=300)
            st.success(
                f"Penurunan nilai WCSS mulai melandai signifikan setelah **K = 5** (WCSS = **{optimal_wcss:.2f}**). "
                "Oleh karena itu, **5 cluster** dipilih sebagai jumlah kelompok pelanggan yang paling optimal."
            )

    with tab_scatter:
        st.subheader("Scatter Plot Interaktif Hasil Segmentasi & Centroid")
        fig_scatter = build_cluster_scatter(
            model_res["df_clustered"],
            model_res["centroids_df"],
            title="Segmentasi 5 Cluster Pelanggan Mall (Annual Income vs Spending Score)",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.subheader("Koordinat Centroid Setiap Cluster (Skala Asli)")
        cent_display = model_res["centroids_df"][["Cluster", "Annual Income (k$)", "Spending Score (1-100)"]].copy()
        cent_display["Annual Income (k$)"] = cent_display["Annual Income (k$)"].round(2)
        cent_display["Spending Score (1-100)"] = cent_display["Spending Score (1-100)"].round(2)
        st.dataframe(cent_display, use_container_width=True, hide_index=True)

        with st.expander("Lihat Sampel Data dengan Label Cluster"):
            show_cols = ["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)", "Cluster"]
            st.dataframe(model_res["df_clustered"][show_cols], use_container_width=True, height=300)


# ---------------------------------------------------------------------------
# Halaman 5: Analisis Karakteristik & Evaluasi Model (F & G)
# ---------------------------------------------------------------------------
def page_analysis_eval(model_res: dict) -> None:
    render_hero(
        badge="TAHAP 5 & 6 • INTERPRETASI CLUSTER & EVALUASI MODEL",
        title="Analisis Karakteristik 5 Segmen & Evaluasi Performa K-Means",
        subtitle="Interpretasi mendalam setiap kelompok pelanggan berdasarkan rata-rata pendapatan dan spending score aktual, dilengkapi metrik evaluasi Silhouette Score dan Davies-Bouldin Index.",
    )

    sil = model_res["silhouette_score"]
    dbi = model_res["davies_bouldin_score"]
    summary = model_res["cluster_summary"]

    render_kpi_cards(
        [
            {
                "label": "Silhouette Score",
                "icon": "📐",
                "value": f"{sil:.4f}",
                "note": "Rentang -1 s.d. 1 (semakin mendekati 1 semakin baik)",
            },
            {
                "label": "Davies-Bouldin Index",
                "icon": "📉",
                "value": f"{dbi:.4f}",
                "note": "Semakin rendah (mendekati 0) pemisahan semakin baik",
            },
            {
                "label": "Jumlah Cluster",
                "icon": "🎯",
                "value": "5 Segmen",
                "note": "Sesuai titik siku Elbow Method (K=5)",
            },
            {
                "label": "Segmen Terbesar",
                "icon": "🏆",
                "value": f"{int(summary.loc[summary['Jumlah_Anggota'].idxmax(), 'Jumlah_Anggota'])} Org",
                "note": summary.loc[summary["Jumlah_Anggota"].idxmax(), "Cluster"],
            },
        ]
    )

    st.subheader("📊 Evaluasi Kualitas Clustering & Jumlah Anggota per Cluster")
    col_eval_chart, col_eval_text = st.columns([1.25, 1.0], gap="large")

    with col_eval_chart:
        fig_bar = px.bar(
            summary,
            x="Cluster",
            y="Jumlah_Anggota",
            color="Cluster",
            text="Jumlah_Anggota",
            color_discrete_map=CLUSTER_COLORS,
            title="Distribusi Jumlah Anggota pada Setiap Cluster",
            template="plotly_white",
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(height=390, showlegend=False, xaxis_title="", yaxis_title="Jumlah Pelanggan")
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_eval_text:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-title">🧠 Penjelasan Sederhana Hasil Evaluasi</div>
                <p style="color:#334155; line-height:1.65;">
                    <b>1. Silhouette Score ({sil:.4f}):</b> Mengukur seberapa mirip sebuah data dengan clusternya sendiri dibandingkan cluster lain.
                    Nilai <b>{sil:.4f}</b> berada pada kategori <b>cukup kuat / baik</b> (&gt; 0.50), menunjukkan bahwa batas antar 5 kelompok pelanggan terpisah dengan jelas.
                </p>
                <p style="color:#334155; line-height:1.65;">
                    <b>2. Davies-Bouldin Index ({dbi:.4f}):</b> Mengukur rasio kepadatan internal cluster terhadap jarak antar cluster.
                    Nilai <b>{dbi:.4f}</b> tergolong <b>rendah (&lt; 1.0)</b>, menandakan setiap cluster cukup kompak dan tidak saling tumpang tindih.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("📋 Ringkasan Statistik Aktual Setiap Cluster")
    display_summary = summary[
        ["Cluster", "Jumlah_Anggota", "Persentase (%)", "Rata_Rata_Usia", "Rata_Rata_Income", "Rata_Rata_Spending"]
    ].copy()
    display_summary.columns = [
        "Nama Cluster",
        "Jumlah Anggota",
        "Proporsi (%)",
        "Rata-rata Usia (thn)",
        "Rata-rata Annual Income (k$)",
        "Rata-rata Spending Score",
    ]
    for col in ["Rata-rata Usia (thn)", "Rata-rata Annual Income (k$)", "Rata-rata Spending Score"]:
        display_summary[col] = display_summary[col].round(2)
    st.dataframe(display_summary, use_container_width=True, hide_index=True)

    st.subheader("👥 Interpretasi Karakteristik 5 Kelompok Pelanggan")
    for row in summary.to_dict("records"):
        prof = CLUSTER_PROFILES[row["Profile_Key"]]
        color = prof["color"]
        st.markdown(
            f"""
            <div class="cluster-card" style="border-left: 6px solid {color};">
                <div class="cluster-badge" style="background: {color}1A; color: {color}; border: 1px solid {color}55;">
                    {prof["badge"]} • {row["Jumlah_Anggota"]} Pelanggan ({row["Persentase (%)"]}%)
                </div>
                <h4 style="margin:0 0 0.45rem 0; color:{NAVY_DARK};">{prof["label"]}</h4>
                <p style="margin:0 0 0.45rem 0; font-size:0.92rem; color:#475569;">
                    <b>Statistik Aktual:</b> Rata-rata Usia = <b>{row["Rata_Rata_Usia"]:.1f} tahun</b> |
                    Rata-rata Annual Income = <b>&#36;{row["Rata_Rata_Income"]:.2f}k</b> |
                    Rata-rata Spending Score = <b>{row["Rata_Rata_Spending"]:.2f}</b>
                </p>
                <p style="margin:0; color:#334155; line-height:1.6;">{prof["interpretation"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Halaman 6: Prediksi Segmentasi Pelanggan Baru (H)
# ---------------------------------------------------------------------------
def page_prediction(model_res: dict) -> None:
    render_hero(
        badge="TAHAP 7 • PREDIKSI SEGMENTASI REAL-TIME",
        title="Prediksi Segmentasi Pelanggan Baru",
        subtitle="Masukkan profil pelanggan baru (Usia, Pendapatan Tahunan, dan Spending Score) untuk mengetahui kelompok segmennya beserta rekomendasi strategi pendekatan.",
    )

    col_form, col_result = st.columns([1.0, 1.45], gap="large")

    with col_form:
        st.subheader("📝 Form Input Profil Pelanggan")
        with st.form("predict_customer_form"):
            age_input = st.slider("Usia Pelanggan (Tahun)", min_value=15, max_value=80, value=30, step=1)
            income_input = st.number_input(
                "Pendapatan Tahunan / Annual Income (k$)",
                min_value=10,
                max_value=200,
                value=85,
                step=1,
                help="Masukkan pendapatan tahunan dalam ribuan USD (contoh: 85 berarti $85,000/tahun).",
            )
            spending_input = st.slider(
                "Spending Score (1 – 100)",
                min_value=1,
                max_value=100,
                value=80,
                step=1,
                help="Skor perilaku pengeluaran pelanggan di mall pada skala 1 hingga 100.",
            )
            submitted = st.form_submit_button("🔮 Prediksi Segmentasi Pelanggan", use_container_width=True)

        st.caption(
            "Catatan: Model K-Means melakukan klasifikasi jarak menggunakan fitur terstandarisasi "
            "`Annual Income (k$)` dan `Spending Score (1-100)`, sementara `Usia` digunakan sebagai "
            "pembanding profil demografis terhadap rata-rata usia pada cluster terkait."
        )

    # Prediksi berjalan langsung saat submit atau menampilkan preview default interaktif
    if submitted or "last_prediction" not in st.session_state:
        x_new = np.array([[float(income_input), float(spending_input)]])
        x_new_scaled = model_res["scaler"].transform(x_new)
        raw_pred = int(model_res["kmeans"].predict(x_new_scaled)[0])
        profile_key = model_res["raw_to_key"][raw_pred]
        st.session_state["last_prediction"] = {
            "age": age_input,
            "income": income_input,
            "spending": spending_input,
            "profile_key": profile_key,
        }

    pred = st.session_state["last_prediction"]
    prof = CLUSTER_PROFILES[pred["profile_key"]]
    cluster_row = model_res["cluster_summary"].loc[
        model_res["cluster_summary"]["Profile_Key"] == pred["profile_key"]
    ].iloc[0]

    with col_result:
        st.subheader("🎯 Hasil Prediksi Segmentasi")
        age_diff = pred["age"] - cluster_row["Rata_Rata_Usia"]
        age_cmp = (
            f"lebih muda {abs(age_diff):.1f} tahun"
            if age_diff < 0
            else f"lebih tua {age_diff:.1f} tahun"
        )
        st.markdown(
            f"""
            <div class="cluster-card" style="border-left: 6px solid {prof['color']};">
                <div class="cluster-badge" style="background:{prof['color']}1A; color:{prof['color']}; border:1px solid {prof['color']}55;">
                    HASIL KLASIFIKASI SEGMEN
                </div>
                <h3 style="margin:0 0 0.4rem 0; color:{NAVY_DARK};">{prof['label']}</h3>
                <p style="margin:0 0 0.6rem 0; font-size:0.92rem; color:#475569;">
                    <b>Input Pelanggan:</b> Usia <b>{pred['age']} thn</b> • Annual Income <b>&#36;{pred['income']}k</b> • Spending Score <b>{pred['spending']}</b>
                </p>
                <p style="margin:0 0 0.6rem 0; color:#334155; line-height:1.6;">
                    <b>Karakteristik Segmen:</b> {prof['interpretation']}
                    Secara demografis, usia pelanggan ini ({pred['age']} tahun) {age_cmp} dibanding rata-rata usia
                    anggota segmen ini (<b>{cluster_row['Rata_Rata_Usia']:.1f} tahun</b>).
                </p>
                <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:0.85rem 1rem;">
                    <b style="color:{PURPLE_DARK};">💡 Rekomendasi Strategi Pemasaran:</b><br>
                    <span style="color:#334155; font-size:0.93rem;">{prof['strategy']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("📍 Posisi Pelanggan Baru pada Peta Cluster")
    fig_pred = build_cluster_scatter(
        model_res["df_clustered"],
        model_res["centroids_df"],
        new_customer={
            "age": pred["age"],
            "income": pred["income"],
            "spending": pred["spending"],
            "cluster_label": prof["label"],
        },
        title="Posisi Pelanggan Baru Terhadap 5 Segmen & Centroid Cluster",
    )
    st.plotly_chart(fig_pred, use_container_width=True)


# ---------------------------------------------------------------------------
# Halaman 7: Kesimpulan & Rekomendasi Strategi (I)
# ---------------------------------------------------------------------------
def page_conclusion(df: pd.DataFrame, model_res: dict) -> None:
    render_hero(
        badge="TAHAP 8 • KESIMPULAN & STRATEGI PEMASARAN",
        title="Kesimpulan Segmentasi & Rekomendasi Strategi Bisnis",
        subtitle="Ringkasan temuan utama analisis K-Means Clustering pada 200 pelanggan mall beserta peta strategi pemasaran yang terukur untuk setiap segmen.",
    )

    summary = model_res["cluster_summary"]
    sil = model_res["silhouette_score"]
    dbi = model_res["davies_bouldin_score"]

    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-title">📌 Ringkasan Hasil Clustering</div>
            <ul style="color:#334155; line-height:1.75; margin-bottom:0;">
                <li>Dataset <b>Mall_Customers.csv</b> terdiri dari <b>{len(df)} pelanggan</b> dengan data bersih (0 missing values dan 0 duplikasi).</li>
                <li>Setelah menghapus <code>CustomerID</code> dan menstandarisasi fitur <code>Annual Income (k$)</code> dan <code>Spending Score (1-100)</code> menggunakan <code>StandardScaler</code>, metode <b>Elbow Method</b> mengonfirmasi bahwa <b>K = 5</b> merupakan jumlah cluster optimal.</li>
                <li>Kualitas pemisahan model tergolong baik dengan nilai <b>Silhouette Score = {sil:.4f}</b> dan <b>Davies-Bouldin Index = {dbi:.4f}</b>.</li>
                <li>Algoritma berhasil mengidentifikasi 5 segmen pelanggan dengan perilaku belanja yang berbeda secara nyata.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("🎯 Matriks Karakteristik & Rekomendasi Strategi Pemasaran")
    strategy_rows = []
    for row in summary.to_dict("records"):
        prof = CLUSTER_PROFILES[row["Profile_Key"]]
        strategy_rows.append(
            {
                "Segmen Cluster": prof["label"],
                "Anggota": f"{row['Jumlah_Anggota']} ({row['Persentase (%)']}%)",
                "Profil Rata-rata": (
                    f"Usia {row['Rata_Rata_Usia']:.1f} thn | "
                    f"Income ${row['Rata_Rata_Income']:.1f}k | "
                    f"Spending {row['Rata_Rata_Spending']:.1f}"
                ),
                "Karakteristik Utama": prof["interpretation"],
                "Rekomendasi Strategi Pemasaran": prof["strategy"],
            }
        )
    st.dataframe(pd.DataFrame(strategy_rows), use_container_width=True, hide_index=True)

    st.subheader("🚀 Prioritas Implementasi Bisnis")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.info(
            "**1. Pertahankan & Maksimalkan VIP (Cluster 2)**\n\n"
            "Fokus pada retensi *High Value Customers* melalui pengalaman belanja personal dan program loyalitas eksklusif."
        )
    with c2:
        st.warning(
            "**2. Konversi Potensi Tinggi (Cluster 4)**\n\n"
            "Aktifkan daya beli *Careful Customers* yang berpendapatan tinggi lewat jaminan kualitas, produk premium, dan cashback."
        )
    with c3:
        st.success(
            "**3. Skalakan Volume & Promo (Cluster 1 & 5)**\n\n"
            "Jaga stabilitas *Standard Customers* dengan poin reward dan tarik *Target Customers* melalui flash sale serta promo digital."
        )


# ---------------------------------------------------------------------------
# Entry Point Utama Aplikasi
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    df = load_data()
    model_res = train_kmeans_pipeline(df, n_clusters=5)

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0 0.9rem 0; border-bottom: 1px solid rgba(255,255,255,0.14); margin-bottom: 1rem;">
                <div style="font-size:1.15rem; font-weight:800; color:#FFFFFF;">🛍️ Mall Segmentation</div>
                <div style="font-size:0.8rem; color:#CBD5E1;">K-Means Clustering Analytics</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        menu = st.radio(
            "Navigasi Aplikasi",
            options=[
                "🏠 Dashboard",
                "🔍 Exploratory Data Analysis",
                "⚙️ Data Preprocessing",
                "🤖 Modeling & Visualisasi Cluster",
                "📊 Analisis & Evaluasi Model",
                "🎯 Prediksi Pelanggan Baru",
                "📝 Kesimpulan & Rekomendasi",
            ],
        )

        st.markdown("---")
        st.markdown(
            f"""
            <div style="font-size:0.82rem; color:#CBD5E1; line-height:1.55;">
                <b>Info Model Aktif</b><br>
                • Algoritma: K-Means (K=5)<br>
                • Fitur: Income & Spending Score<br>
                • Scaler: StandardScaler<br>
                • Silhouette: <b>{model_res['silhouette_score']:.4f}</b><br>
                • Davies-Bouldin: <b>{model_res['davies_bouldin_score']:.4f}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if menu == "🏠 Dashboard":
        page_dashboard(df, model_res)
    elif menu == "🔍 Exploratory Data Analysis":
        page_eda(df)
    elif menu == "⚙️ Data Preprocessing":
        page_preprocessing(df, model_res)
    elif menu == "🤖 Modeling & Visualisasi Cluster":
        page_modeling(model_res)
    elif menu == "📊 Analisis & Evaluasi Model":
        page_analysis_eval(model_res)
    elif menu == "🎯 Prediksi Pelanggan Baru":
        page_prediction(model_res)
    elif menu == "📝 Kesimpulan & Rekomendasi":
        page_conclusion(df, model_res)


if __name__ == "__main__":
    main()
