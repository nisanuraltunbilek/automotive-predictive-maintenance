"""
Predictive Maintenance - Machine Failure Prediction
Modelleme Scripti

Bu script; islenmis veri setini yukler, train/test ayirimi yapar, dort farkli
siniflandirma modelini (Logistic Regression, Decision Tree, Random Forest,
XGBoost) egitir, Accuracy / Precision / Recall / F1 / ROC-AUC metrikleriyle
karsilastirir, en iyi modeli F1 Score'a gore secip kaydeder ve karsilastirma
grafiklerini uretir.

Calistirma (proje kok dizininden):
    python src/modeling.py
"""

import os

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# SABITLER (dosya yollari, rastgelelik tohumu)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

DATA_PATH = "data/processed/processed_dataset.csv"
MODELS_DIR = "models"
REPORTS_DIR = "reports"
FIGURES_DIR = "reports/figures"

RESULTS_CSV_PATH = os.path.join(REPORTS_DIR, "model_results.csv")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")

TARGET_COL = "is_failure"
LEAKAGE_COL = "status"  # is_failure'i birebir belirledigi icin ozellik olarak kullanilmamali

# Gorsellestirme stil ayarlari (tutarli ve okunabilir grafikler icin)
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"


# ---------------------------------------------------------------------------
# 1. VERI YUKLEME
# ---------------------------------------------------------------------------
def load_processed_dataset(file_path: str) -> pd.DataFrame:
    """
    Islenmis veri setini (EDA scriptinin ciktisi) guvenli bir sekilde yukler.

    Hata kontrolu icermesinin nedeni: modeling.py, eda.py calistirilmadan
    dogrudan calistirilirsa dosya bulunamaz; bu durumda kullaniciya ne
    yapmasi gerektigini acikca soyleyen anlamli bir hata verilir.

    Parameters
    ----------
    file_path : str
        Islenmis CSV dosyasinin yolu.

    Returns
    -------
    pd.DataFrame
        Yuklenen islenmis veri seti.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Islenmis veri dosyasi bulunamadi: '{file_path}'.\n"
            "Once 'python src/eda.py' komutunu calistirarak islenmis veri "
            "setini olusturmaniz gerekiyor."
        )

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dosya bos veya okunamadi: {file_path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"CSV formati hatali: {file_path}") from exc

    if df.empty:
        raise ValueError("Yuklenen islenmis veri seti bos (0 satir).")

    if TARGET_COL not in df.columns:
        raise KeyError(
            f"Hedef degisken '{TARGET_COL}' islenmis veri setinde bulunamadi. "
            "Lutfen 'python src/eda.py' scriptinin dogru calistigindan emin olun."
        )

    return df


# ---------------------------------------------------------------------------
# 2. HEDEF VE OZELLIKLERIN AYRILMASI
# ---------------------------------------------------------------------------
def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Veri setini ozellikler (X) ve hedef degisken (y) olarak ayirir.

    'status' kolonu ozelliklerden cikarilir; cunku bu kolon 'is_failure'
    hedefini birebir belirledigi icin modele dahil edilirse data leakage
    olusur (model gercekte ogrenmesi gereken iliskiyi degil, hedefin
    kendisini "kopyalamayi" ogrenir).

    Parameters
    ----------
    df : pd.DataFrame
        Islenmis veri seti.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X ozellik matrisi, y hedef degisken).
    """
    y = df[TARGET_COL]

    columns_to_drop = [TARGET_COL]
    if LEAKAGE_COL in df.columns:
        columns_to_drop.append(LEAKAGE_COL)
        print(f"'{LEAKAGE_COL}' kolonu data leakage riski nedeniyle ozelliklerden cikarildi.")
    else:
        print(f"'{LEAKAGE_COL}' kolonu veri setinde bulunmadigi icin atlandi (sorun degil).")

    X = df.drop(columns=columns_to_drop)

    # Modelin sadece sayisal/boolean veriyle calisabilmesi icin, olasi kalan
    # object/string tipindeki kolonlari da guvenlik amaciyla disari birakiyoruz.
    non_numeric_cols = X.select_dtypes(exclude=[np.number, bool]).columns.tolist()
    if non_numeric_cols:
        print(f"Sayisal olmayan kolonlar ozelliklerden cikarildi: {non_numeric_cols}")
        X = X.drop(columns=non_numeric_cols)

    return X, y


# ---------------------------------------------------------------------------
# 3. TRAIN/TEST AYIRIMI
# ---------------------------------------------------------------------------
def split_train_test(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Veri setini egitim ve test kumelerine ayirir.

    stratify=y kullanilmasinin nedeni: hedef degisken ciddi sekilde dengesiz
    (failure sinifi ~%1.4). Stratify olmadan rastgele bir ayirim, test
    setinde failure orneklerinin cok az (hatta hic) kalmasina yol acabilir;
    bu da model degerlendirmesini guvenilmez kilar.

    Parameters
    ----------
    X : pd.DataFrame
        Ozellik matrisi.
    y : pd.Series
        Hedef degisken.

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 4. MODELLERIN TANIMLANMASI VE EGITILMESI
# ---------------------------------------------------------------------------
def get_model_definitions() -> dict:
    """
    Egitilecek modelleri ve hiperparametrelerini bir sozluk olarak tanimlar.

    class_weight='balanced' (Logistic Regression) ciddi sinif dengesizligini
    telafi etmek icin kullanilir; agac tabanli modeller icin ise n_estimators
    ve random_state gibi temel parametreler tercih edilmistir.

    Returns
    -------
    dict
        Model adi -> egitilmemis model nesnesi eslemesi.
    """
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            eval_metric="logloss", random_state=RANDOM_STATE, use_label_encoder=False
        ),
    }


def train_models(
    models: dict, X_train: pd.DataFrame, y_train: pd.Series
) -> dict:
    """
    Verilen tum modelleri egitim verisi uzerinde egitir.

    Parameters
    ----------
    models : dict
        Model adi -> egitilmemis model nesnesi eslemesi.
    X_train, y_train : egitim verisi.

    Returns
    -------
    dict
        Model adi -> egitilmis model nesnesi eslemesi.
    """
    trained_models = {}
    for name, model in models.items():
        print(f"Egitiliyor: {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
    return trained_models


# ---------------------------------------------------------------------------
# 5. DEGERLENDIRME
# ---------------------------------------------------------------------------
def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Egitilmis bir modelin test verisi uzerindeki performansini hesaplar.

    ROC-AUC icin predict_proba (olasilik tahmini) kullanilir; sinif etiketi
    (0/1) yerine olasilik kullanilmasi, ROC egrisinin farkli esik (threshold)
    degerlerindeki performansi yansitmasini saglar.

    Parameters
    ----------
    model : egitilmis siniflandirma modeli.
    X_test, y_test : test verisi.

    Returns
    -------
    dict
        Metrik adi -> deger eslemesi.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_proba),
    }


def evaluate_all_models(
    trained_models: dict, X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """
    Tum egitilmis modelleri degerlendirip sonuclari tek bir DataFrame'de toplar.

    Parameters
    ----------
    trained_models : dict
        Model adi -> egitilmis model nesnesi eslemesi.
    X_test, y_test : test verisi.

    Returns
    -------
    pd.DataFrame
        Her satirda bir model, her kolonda bir metrik olacak sekilde
        duzenlenmis sonuc tablosu.
    """
    results = []
    for name, model in trained_models.items():
        metrics = evaluate_model(model, X_test, y_test)
        metrics["Model"] = name
        results.append(metrics)

    results_df = pd.DataFrame(results)
    results_df = results_df[["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]]
    results_df = results_df.sort_values("F1 Score", ascending=False).reset_index(drop=True)
    return results_df


# ---------------------------------------------------------------------------
# 6. SONUCLARI KAYDETME
# ---------------------------------------------------------------------------
def save_results(results_df: pd.DataFrame, output_path: str) -> None:
    """Model karsilastirma tablosunu CSV olarak kaydeder."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_df.to_csv(output_path, index=False)
    print(f"Model sonuclari kaydedildi: {output_path}")


# ---------------------------------------------------------------------------
# 7. EN IYI MODELI SECME VE KAYDETME
# ---------------------------------------------------------------------------
def select_best_model(results_df: pd.DataFrame, trained_models: dict) -> tuple[str, object]:
    """
    F1 Score'a gore en iyi performansi gosteren modeli secer.

    F1 Score'un secim kriteri olarak kullanilmasinin nedeni: veri seti ciddi
    sekilde dengesiz (failure sinifi ~%1.4). Boyle bir durumda Accuracy
    yaniltici olabilir (sadece "normal" tahmin eden bir model bile yuksek
    Accuracy alabilir); F1 Score ise Precision ve Recall'u dengeleyerek
    azinlik sinifi (failure) uzerindeki gercek performansi yansitir.

    Parameters
    ----------
    results_df : pd.DataFrame
        Model karsilastirma tablosu (F1 Score'a gore sirali).
    trained_models : dict
        Model adi -> egitilmis model nesnesi eslemesi.

    Returns
    -------
    tuple[str, object]
        (en iyi modelin adi, en iyi modelin egitilmis nesnesi).
    """
    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    return best_model_name, best_model


def save_best_model(model, output_path: str) -> None:
    """En iyi modeli joblib ile diske kaydeder."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(model, output_path)
    print(f"En iyi model kaydedildi: {output_path}")


# ---------------------------------------------------------------------------
# 8. GRAFIKLER
# ---------------------------------------------------------------------------
def plot_f1_scores(results_df: pd.DataFrame, output_path: str) -> None:
    """Modellerin F1 Score karsilastirmasini bar grafikle gorsellestirir."""
    plt.figure(figsize=(9, 6))
    ax = sns.barplot(data=results_df, x="Model", y="F1 Score", hue="Model", palette="deep", legend=False)
    ax.set_title("Model Karsilastirmasi - F1 Score")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("")
    ax.set_ylabel("F1 Score")

    for i, value in enumerate(results_df["F1 Score"]):
        ax.text(i, value + 0.02, f"{value:.3f}", ha="center", fontweight="bold")

    plt.xticks(rotation=15)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"Grafik kaydedildi: {output_path}")


def plot_confusion_matrix(
    model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str, output_path: str
) -> None:
    """En iyi modelin confusion matrix'ini gorsellestirir."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal (0)", "Failure (1)"],
        yticklabels=["Normal (0)", "Failure (1)"],
        cbar=True,
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Tahmin Edilen Sinif")
    plt.ylabel("Gercek Sinif")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"Grafik kaydedildi: {output_path}")


def plot_roc_curve(
    model, X_test: pd.DataFrame, y_test: pd.Series, model_name: str, output_path: str
) -> None:
    """En iyi modelin ROC egrisini gorsellestirir."""
    y_proba = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc_score = roc_auc_score(y_test, y_proba)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="darkorange", linewidth=2, label=f"ROC Egrisi (AUC = {auc_score:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Rastgele Tahmin (AUC = 0.5)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Egrisi - {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"Grafik kaydedildi: {output_path}")


# ---------------------------------------------------------------------------
# 10. README ICIN MARKDOWN TABLOSU
# ---------------------------------------------------------------------------
def build_markdown_table(results_df: pd.DataFrame) -> str:
    """
    Model sonuclarini README.md'ye dogrudan yapistirilabilecek bir Markdown
    tablosu olarak formatlar.

    Parameters
    ----------
    results_df : pd.DataFrame
        Model karsilastirma tablosu.

    Returns
    -------
    str
        Markdown formatinda tablo metni.
    """
    # Orijinal siparis sirasina gore (Logistic Regression, Decision Tree,
    # Random Forest, XGBoost) satirlari yeniden diz; boylece README'deki
    # tablo sirasi tutarli ve okunmasi kolay olur.
    order = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
    ordered_df = results_df.set_index("Model").reindex(order).reset_index()

    lines = [
        "| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |",
        "|---|---|---|---|---|---|",
    ]
    for _, row in ordered_df.iterrows():
        lines.append(
            f"| {row['Model']} | {row['Accuracy']:.4f} | {row['Precision']:.4f} | "
            f"{row['Recall']:.4f} | {row['F1 Score']:.4f} | {row['ROC-AUC']:.4f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# ANA AKIS
# ---------------------------------------------------------------------------
def main() -> None:
    """Modelleme surecinin tum adimlarini sirayla calistirir."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print("=" * 70)
    print("1. VERI YUKLEME")
    print("=" * 70)
    df = load_processed_dataset(DATA_PATH)
    print(f"Islenmis veri seti yuklendi. Boyut: {df.shape[0]} satir, {df.shape[1]} kolon.")

    print("\n" + "=" * 70)
    print("2. HEDEF VE OZELLIKLERIN AYRILMASI")
    print("=" * 70)
    X, y = split_features_target(df)
    print(f"Ozellik matrisi (X) boyutu: {X.shape}")
    print(f"Hedef degisken (y) dagilimi:\n{y.value_counts()}")

    print("\n" + "=" * 70)
    print("3. TRAIN/TEST AYIRIMI")
    print("=" * 70)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    print(f"Egitim seti boyutu : {X_train.shape[0]} satir ({X_train.shape[0] / len(X):.1%})")
    print(f"Test seti boyutu   : {X_test.shape[0]} satir ({X_test.shape[0] / len(X):.1%})")
    print(f"Egitim setinde hedef dagilimi:\n{y_train.value_counts(normalize=True).round(4)}")
    print(f"Test setinde hedef dagilimi:\n{y_test.value_counts(normalize=True).round(4)}")

    print("\n" + "=" * 70)
    print("4. MODELLERIN EGITILMESI")
    print("=" * 70)
    model_definitions = get_model_definitions()
    trained_models = train_models(model_definitions, X_train, y_train)

    print("\n" + "=" * 70)
    print("5. MODEL DEGERLENDIRMESI")
    print("=" * 70)
    results_df = evaluate_all_models(trained_models, X_test, y_test)
    print("\nModel Karsilastirma Tablosu (F1 Score'a gore siralanmis):\n")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 70)
    print("6. SONUCLARIN KAYDEDILMESI")
    print("=" * 70)
    save_results(results_df, RESULTS_CSV_PATH)

    print("\n" + "=" * 70)
    print("7. EN IYI MODELIN SECILMESI VE KAYDEDILMESI")
    print("=" * 70)
    best_model_name, best_model = select_best_model(results_df, trained_models)
    best_f1 = results_df.iloc[0]["F1 Score"]
    print(f"En iyi model: {best_model_name} (F1 Score = {best_f1:.4f})")
    save_best_model(best_model, BEST_MODEL_PATH)

    print("\n" + "=" * 70)
    print("8. GRAFIKLERIN OLUSTURULMASI")
    print("=" * 70)
    plot_f1_scores(results_df, os.path.join(FIGURES_DIR, "model_f1_scores.png"))
    plot_confusion_matrix(
        best_model, X_test, y_test, best_model_name,
        os.path.join(FIGURES_DIR, "best_model_confusion_matrix.png"),
    )
    plot_roc_curve(
        best_model, X_test, y_test, best_model_name,
        os.path.join(FIGURES_DIR, "best_model_roc_curve.png"),
    )

    print("\n" + "=" * 70)
    print("9. OZET")
    print("=" * 70)
    print(f"Veri boyutu           : {df.shape}")
    print(f"Train/Test boyutu     : {X_train.shape[0]} / {X_test.shape[0]}")
    print(f"En iyi model          : {best_model_name}")
    print("Kaydedilen dosyalar   :")
    print(f"  - {RESULTS_CSV_PATH}")
    print(f"  - {BEST_MODEL_PATH}")
    print(f"  - {os.path.join(FIGURES_DIR, 'model_f1_scores.png')}")
    print(f"  - {os.path.join(FIGURES_DIR, 'best_model_confusion_matrix.png')}")
    print(f"  - {os.path.join(FIGURES_DIR, 'best_model_roc_curve.png')}")

    print("\n" + "=" * 70)
    print("10. README ICIN MARKDOWN TABLOSU")
    print("=" * 70)
    markdown_table = build_markdown_table(results_df)
    print("\n" + markdown_table + "\n")

    print("=" * 70)
    print("Modelleme tamamlandi.")
    print("=" * 70)


if __name__ == "__main__":
    main()
