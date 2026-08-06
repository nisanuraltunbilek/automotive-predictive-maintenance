"""
Predictive Maintenance - Kesif Amacli Veri Analizi (EDA)

Bu script; veri setinin yuklenmesi, tanitilmasi, eksik veri / duplicate kontrolu,
istatistiksel ozet, hedef degisken analizi, feature engineering, korelasyon analizi,
gorsellestirmeler, aykiri deger analizi ve olceklendirme stratejisinden olusan
kesif amacli veri analizi (EDA) surecini uygular.

Calistirma:
    python src/eda.py

Not: Script, proje kok dizininden (`project/`) calistirilmalidir ki goreli
     dosya yollari (data/raw/..., reports/figures/...) dogru calissin.
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# Gorsellestirme stil ayarlari (tutarli ve okunabilir grafikler icin)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"

RANDOM_STATE = 42

DATA_PATH = "data/raw/polluted_dataset_5000.csv"
PROCESSED_PATH = "data/processed/processed_dataset.csv"
FIGURES_DIR = "reports/figures"

SENSOR_COLS = [
    "temperature", "vibration", "pressure", "motor_current", "rpm",
    "ambient_humidity", "tool_wear", "coolant_flow_rate", "voltage_fluctuation_percent",
]


# ---------------------------------------------------------------------------
# 1. VERI YUKLEME
# ---------------------------------------------------------------------------
def load_dataset(file_path: str) -> pd.DataFrame:
    """
    Verilen dosya yolundan CSV veri setini guvenli bir sekilde yukler.

    Hata kontrolu icermesinin nedeni: dosya yolu yanlis olabilir, dosya bozuk
    olabilir ya da bos olabilir. Bu durumlarda programin anlasilmaz bir hatayla
    cokmesi yerine acik ve anlamli bir mesaj vermesi hedeflenir.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Veri dosyasi bulunamadi: {file_path}")

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dosya bos veya okunamadi: {file_path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"CSV formati hatali: {file_path}") from exc

    if df.empty:
        raise ValueError("Yuklenen veri seti bos (0 satir).")

    return df


# ---------------------------------------------------------------------------
# 2-3. VERI SETINI TANITMA VE VERI TIPLERI
# ---------------------------------------------------------------------------
def explore_dataset(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Veri setinin genel yapisini, kolon tiplerini ve ilk satirlarini ekrana yazar."""
    print("\n" + "=" * 70)
    print("2. VERI SETINI TANIMA")
    print("=" * 70)
    print(f"Toplam satir sayisi : {df.shape[0]}")
    print(f"Toplam kolon sayisi  : {df.shape[1]}")
    print("\nIlk 5 satir:")
    print(df.head())

    print("\n" + "=" * 70)
    print("3. VERI TIPLERININ INCELENMESI")
    print("=" * 70)
    print(df.dtypes)

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    print(f"\nSayisal kolonlar ({len(numeric_cols)}): {numeric_cols}")
    print(f"Kategorik kolonlar ({len(categorical_cols)}): {categorical_cols}")

    return numeric_cols, categorical_cols


# ---------------------------------------------------------------------------
# 4. EKSIK VERI ANALIZI
# ---------------------------------------------------------------------------
def analyze_missing_values(df: pd.DataFrame) -> None:
    """Eksik veri miktarini ve oranini tespit edip raporlar."""
    print("\n" + "=" * 70)
    print("4. EKSIK VERI ANALIZI")
    print("=" * 70)

    missing = pd.DataFrame({
        "eksik_deger_sayisi": df.isna().sum(),
        "eksik_yuzde": (df.isna().sum() / len(df) * 100).round(2),
    })
    missing = missing[missing["eksik_deger_sayisi"] > 0].sort_values(
        "eksik_deger_sayisi", ascending=False
    )

    if missing.empty:
        print("Veri setinde eksik (NaN) deger bulunmamaktadir.")
    else:
        print("Eksik deger tespit edilen kolonlar:")
        print(missing)


# ---------------------------------------------------------------------------
# 5. YINELENEN KAYIT KONTROLU
# ---------------------------------------------------------------------------
def handle_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Tam yinelenen satirlari tespit edip veri setinden cikarir."""
    print("\n" + "=" * 70)
    print("5. YINELENEN KAYIT KONTROLU")
    print("=" * 70)

    duplicate_count = df.duplicated().sum()
    print(f"Tam yinelenen satir sayisi: {duplicate_count}")

    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Yinelenen kayitlar silindi. Yeni boyut: {df.shape}")
    else:
        print("Veri setinde tam yinelenen satir bulunmamaktadir.")

    id_time_dup = df.duplicated(subset=["machine_id", "timestamp"]).sum()
    print(f"Ayni makine + ayni zaman damgasina sahip kayit sayisi: {id_time_dup}")

    return df


# ---------------------------------------------------------------------------
# 6. ISTATISTIKSEL OZET
# ---------------------------------------------------------------------------
def statistical_summary(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> list[str]:
    """Sayisal ve kategorik degiskenler icin istatistiksel ozet cikarir."""
    print("\n" + "=" * 70)
    print("6. ISTATISTIKSEL OZET")
    print("=" * 70)
    print(df[numeric_cols].describe().T)

    for col in categorical_cols:
        print(f"\n--- {col} ---")
        print(df[col].value_counts(dropna=False))

    constant_cols = [c for c in categorical_cols if df[c].nunique() == 1]
    print(f"\nTek deger iceren (sabit) kategorik kolonlar: {constant_cols}")

    return constant_cols


# ---------------------------------------------------------------------------
# 7. HEDEF DEGISKEN ANALIZI
# ---------------------------------------------------------------------------
def analyze_target(df: pd.DataFrame) -> None:
    """Hedef degiskenin (status) sinif dagilimini analiz eder ve gorsellestirir."""
    print("\n" + "=" * 70)
    print("7. HEDEF DEGISKEN (status) ANALIZI")
    print("=" * 70)

    target_counts = df["status"].value_counts()
    target_pct = (target_counts / len(df) * 100).round(2)
    print(pd.DataFrame({"adet": target_counts, "yuzde": target_pct}))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.countplot(data=df, x="status", order=target_counts.index, ax=axes[0])
    axes[0].set_title("Status Sinif Dagilimi (Adet)")
    for i, v in enumerate(target_counts.values):
        axes[0].text(i, v + 30, str(v), ha="center", fontweight="bold")

    axes[1].pie(
        target_counts.values, labels=target_counts.index, autopct="%1.1f%%",
        startangle=90, colors=sns.color_palette("deep"),
    )
    axes[1].set_title("Status Sinif Oranlari (%)")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/02_target_distribution.png", dpi=120)
    plt.close()

    print(
        f"\nSinif dengesizligi orani (normal / failure): "
        f"{target_counts['normal'] / target_counts['failure']:.1f} : 1"
    )
    print(
        "Yorum: 'failure' sinifi verinin sadece ~%1.4'unu olusturuyor -> ciddi sinif "
        "dengesizligi. Modelleme asamasinda class_weight='balanced', stratified split "
        "ve F1/Recall gibi metrikler kullanilacak."
    )


# ---------------------------------------------------------------------------
# 8. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame, constant_cols: list[str]) -> pd.DataFrame:
    """
    Sabit kolonlari cikarir, timestamp'ten zaman bazli ozellikler turetir,
    turetilmis fiziksel bir ozellik (power_estimate) ekler, hedef degiskeni
    ikili forma cevirir ve kategorik degiskenleri One-Hot Encoding ile sayisallastirir.
    """
    print("\n" + "=" * 70)
    print("8. FEATURE ENGINEERING")
    print("=" * 70)

    df_fe = df.copy()

    if constant_cols:
        df_fe = df_fe.drop(columns=constant_cols)
        print(f"Cikarilan sabit kolonlar: {constant_cols}")

    df_fe["timestamp"] = pd.to_datetime(df_fe["timestamp"], errors="coerce")
    df_fe["hour"] = df_fe["timestamp"].dt.hour
    df_fe["minute"] = df_fe["timestamp"].dt.minute
    df_fe["second_of_day"] = (
        df_fe["timestamp"].dt.hour * 3600
        + df_fe["timestamp"].dt.minute * 60
        + df_fe["timestamp"].dt.second
    )
    df_fe = df_fe.drop(columns=["timestamp"])

    df_fe["power_estimate"] = df_fe["motor_current"] * df_fe["rpm"]
    df_fe["is_failure"] = (df_fe["status"] == "failure").astype(int)

    print(f"Feature engineering sonrasi boyut: {df_fe.shape}")

    categorical_to_encode = ["machine_id", "operator_id"]
    df_fe_encoded = pd.get_dummies(
        df_fe, columns=categorical_to_encode, prefix=categorical_to_encode, drop_first=False
    )
    print(f"One-Hot Encoding sonrasi boyut: {df_fe_encoded.shape}")

    print(
        "\nOnemli (data leakage uyarisi): modelleme asamasinda 'status' (orijinal metin "
        "kolonu) kesinlikle ozellik olarak kullanilmamalidir, cunku is_failure hedefini "
        "birebir belirler."
    )

    return df_fe_encoded


# ---------------------------------------------------------------------------
# 9. KORELASYON ANALIZI
# ---------------------------------------------------------------------------
def correlation_analysis(df_fe: pd.DataFrame) -> None:
    """Sayisal degiskenler arasi korelasyonu hesaplar, gorsellestirir ve raporlar."""
    print("\n" + "=" * 70)
    print("9. KORELASYON ANALIZI")
    print("=" * 70)

    corr_cols = [
        c for c in df_fe.select_dtypes(include=[np.number]).columns if c != "is_failure"
    ] + ["is_failure"]
    corr_matrix = df_fe[corr_cols].corr()

    plt.figure(figsize=(14, 11))
    sns.heatmap(corr_matrix, cmap="coolwarm", center=0, linewidths=0.4, cbar_kws={"shrink": 0.8})
    plt.title("Korelasyon Matrisi (Sayisal Degiskenler)")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/03_correlation_heatmap.png", dpi=120)
    plt.close()

    target_corr = corr_matrix["is_failure"].drop("is_failure").sort_values(key=abs, ascending=False)
    print("Hedef degisken (is_failure) ile en yuksek mutlak korelasyona sahip ozellikler:")
    print(target_corr.head(10))

    high_corr_pairs = []
    cols = corr_matrix.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr_matrix.iloc[i, j]
            if abs(r) > 0.85 and cols[i] != "is_failure" and cols[j] != "is_failure":
                high_corr_pairs.append((cols[i], cols[j], round(r, 3)))

    if high_corr_pairs:
        print("\nYuksek korelasyonlu (|r| > 0.85) ozellik ciftleri:")
        for pair in high_corr_pairs:
            print(f"  {pair[0]} <-> {pair[1]}: r = {pair[2]}")
    else:
        print("\n|r| > 0.85 seviyesinde guclu bir multicollinearity tespit edilmedi.")


# ---------------------------------------------------------------------------
# 10. GORSELLESTIRMELER
# ---------------------------------------------------------------------------
def create_visualizations(df_fe: pd.DataFrame) -> None:
    """Sensor degiskenlerinin status bazinda dagilimini ve genel histogramlari cizer."""
    print("\n" + "=" * 70)
    print("10. GORSELLESTIRMELER")
    print("=" * 70)

    status_order = ["normal", "warning", "failure"]

    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    axes = axes.flatten()
    for idx, col in enumerate(SENSOR_COLS):
        sns.boxplot(data=df_fe, x="status", y=col, order=status_order, ax=axes[idx])
        axes[idx].set_title(f"{col} - Status Bazinda Dagilim")
        axes[idx].set_xlabel("")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/04_sensor_boxplots_by_status.png", dpi=120)
    plt.close()

    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    axes = axes.flatten()
    for idx, col in enumerate(SENSOR_COLS):
        sns.histplot(data=df_fe, x=col, kde=True, ax=axes[idx],
                     color=sns.color_palette("deep")[idx % 10])
        axes[idx].set_title(f"{col} Dagilimi")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/05_feature_distributions.png", dpi=120)
    plt.close()

    print(f"Grafikler '{FIGURES_DIR}' klasorune kaydedildi.")


# ---------------------------------------------------------------------------
# 11. AYKIRI DEGER ANALIZI
# ---------------------------------------------------------------------------
def detect_outliers_iqr(data: pd.DataFrame, column: str) -> pd.Series:
    """
    IQR (Interquartile Range) yontemiyle bir kolondaki aykiri degerleri tespit eder.

    Q1 - 1.5*IQR ile Q3 + 1.5*IQR araliginin disinda kalan degerler aykiri kabul edilir.
    """
    q1 = data[column].quantile(0.25)
    q3 = data[column].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return (data[column] < lower_bound) | (data[column] > upper_bound)


def outlier_analysis(df_fe: pd.DataFrame) -> None:
    """Sensor degiskenlerindeki aykiri degerleri IQR yontemiyle tespit edip raporlar."""
    print("\n" + "=" * 70)
    print("11. AYKIRI DEGER (OUTLIER) ANALIZI")
    print("=" * 70)

    outlier_summary = []
    for col in SENSOR_COLS:
        mask = detect_outliers_iqr(df_fe, col)
        outlier_summary.append({
            "kolon": col,
            "aykiri_deger_sayisi": int(mask.sum()),
            "aykiri_yuzde": round(mask.sum() / len(df_fe) * 100, 2),
        })
    outlier_df = pd.DataFrame(outlier_summary).sort_values("aykiri_deger_sayisi", ascending=False)
    print(outlier_df)

    print(
        "\nKarar: Aykiri degerler agirlikli olarak failure/warning siniflarinda "
        "yogunlasiyorsa bilgilendirici kabul edilip silinmemistir. Agac tabanli "
        "modeller (Random Forest, XGBoost) aykiri degerlere dogal olarak dayaniklidir."
    )


# ---------------------------------------------------------------------------
# 12. OLCEKLENDIRME STRATEJISI
# ---------------------------------------------------------------------------
def scaling_strategy(df_fe: pd.DataFrame) -> None:
    """Sayisal degiskenlerin olcek araliklarini karsilastirir ve stratejiyi aciklar."""
    print("\n" + "=" * 70)
    print("12. OLCEKLENDIRME STRATEJISI")
    print("=" * 70)

    scale_check = df_fe[SENSOR_COLS].agg(["min", "max"]).T
    scale_check["range"] = scale_check["max"] - scale_check["min"]
    print(scale_check.sort_values("range", ascending=False))

    print(
        "\nKarar: StandardScaler sadece Logistic Regression icin, train/test ayriminin "
        "ARDINDAN (data leakage'i onlemek icin) uygulanacaktir. Bu adim modelleme "
        "scriptinde (src/modeling.py) gerceklestirilecektir."
    )


# ---------------------------------------------------------------------------
# ANA AKIS
# ---------------------------------------------------------------------------
def main() -> None:
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)

    df = load_dataset(DATA_PATH)
    print(f"Veri seti basariyla yuklendi. Boyut: {df.shape[0]} satir, {df.shape[1]} kolon.")

    numeric_cols, categorical_cols = explore_dataset(df)
    analyze_missing_values(df)
    df = handle_duplicates(df)
    constant_cols = statistical_summary(df, numeric_cols, categorical_cols)
    analyze_target(df)
    df_fe = engineer_features(df, constant_cols)
    correlation_analysis(df_fe)
    create_visualizations(df_fe)
    outlier_analysis(df_fe)
    scaling_strategy(df_fe)

    df_fe.to_csv(PROCESSED_PATH, index=False)
    print("\n" + "=" * 70)
    print(f"Islenmis veri seti kaydedildi: {PROCESSED_PATH}")
    print(f"Boyut: {df_fe.shape}")
    print("EDA tamamlandi.")
    print("=" * 70)


if __name__ == "__main__":
    main()
