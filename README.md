# Predictive Maintenance — Makine Arıza Tahmini

Sensör verileri (sıcaklık, titreşim, basınç, motor akımı, rpm vb.) kullanılarak bir üretim
makinesinin **arızalanıp arızalanmayacağını** önceden tahmin eden bir makine öğrenmesi projesi.

> Bu proje, bir Bilgisayar Mühendisliği yaz stajı kapsamında, otomotiv sektöründeki bir
> Veri Bilimi / IT departmanı için geliştirilmiştir.

---

## ⚠️ Veri Seti Hakkında Önemli Not

Proje başlangıçta **AI4I 2020 Predictive Maintenance Dataset** (Kaggle) referans alınarak
planlanmıştır. Ancak kullanılan `polluted_dataset_5000.csv` dosyası, AI4I 2020 ile **aynı şema
ve kolonlara sahip değildir** — farklı, sentetik olarak üretilmiş ve kasıtlı gürültü/anomaliler
içerebilecek bir predictive-maintenance veri setidir. Bu README ve notebook'lar gerçek veri
setine göre yazılmıştır; AI4I'ye özgü orijinal kolonlar (`Air temperature [K]`, `Torque [Nm]`,
`TWF`, `HDF`, `PWF`, `OSF`, `RNF` vb.) bu projede bulunmamaktadır.

---

## 🎯 Proje Amacı

- Ham sensör verisini analiz ederek makinenin durumunu (`normal` / `warning` / `failure`)
  öngörebilen sınıflandırma modelleri geliştirmek.
- Veri kalitesi sorunlarını (eksik veri, aykırı değer, sınıf dengesizliği) tespit edip uygun
  şekilde ele almak.
- Birden fazla modeli (Logistic Regression, Decision Tree, Random Forest, XGBoost) objektif
  metriklerle karşılaştırıp en iyi performansı veren modeli seçmek.

## 📊 Kullanılan Veri Seti

| Özellik | Değer |
|---|---|
| Dosya | `data/raw/polluted_dataset_5000.csv` |
| Satır sayısı | 5000 |
| Kolon sayısı | 15 (ham) |
| Hedef değişken | `status` (`normal`, `warning`, `failure`) → ikili `is_failure` türetildi |
| Sınıf dengesi | `normal` ~%95.7, `warning` ~%2.8, `failure` ~%1.4 (dengesiz) |

## 🛠️ Kullanılan Teknolojiler

- **Python 3.10+**
- **pandas, numpy** — veri işleme
- **matplotlib, seaborn** — görselleştirme
- **scikit-learn** — Logistic Regression, Decision Tree, Random Forest, model değerlendirme
- **XGBoost** — gradient boosting modeli

## 📁 Proje Klasör Yapısı

```
project/
├── data/
│   ├── raw/                     # Ham veri (değiştirilmez)
│   │   └── polluted_dataset_5000.csv
│   └── processed/                # EDA sonrası işlenmiş veri
│       └── processed_dataset.csv
├── src/
│   ├── eda.py                    # Keşifsel veri analizi (EDA) script'i
│   └── modeling.py               # Modelleme script'i (EDA onayından sonra eklenecek)
├── models/                       # Eğitilmiş model dosyaları (.pkl)
├── reports/
│   └── figures/                  # Script'lerden üretilen grafikler (.png)
├── requirements.txt
└── README.md
```

## ⚙️ Kurulum

```bash
# 1. Sanal ortam oluşturun (önerilir)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Bağımlılıkları kurun
pip install -r requirements.txt
```

## ▶️ Çalıştırma Talimatı

Script'ler proje kök dizininden (`project/`) çalıştırılmalıdır, çünkü içindeki dosya yolları
(`data/raw/...`, `reports/figures/...`) buna göre yazılmıştır.

```bash
# 1. Keşifsel veri analizi — veriyi yükler, analiz eder, grafikleri reports/figures'a,
#    işlenmiş veriyi data/processed/'a kaydeder.
python src/eda.py

# 2. Modelleme (EDA onayından sonra eklenecektir) — işlenmiş veriyi okuyup modelleri
#    eğitir, karşılaştırır, en iyi modeli models/ klasörüne kaydeder.
python src/modeling.py
```

## 📈 Sonuçlar

> Bu bölüm, modelleme notebook'u (`02_modeling.ipynb`) tamamlandıktan sonra model
> karşılaştırma tablosu (Accuracy / Precision / Recall / F1) ve seçilen en iyi model ile
> güncellenecektir.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | _(bekleniyor)_ | | | |
| Decision Tree | _(bekleniyor)_ | | | |
| Random Forest | _(bekleniyor)_ | | | |
| XGBoost | _(bekleniyor)_ | | | |

## 🖼️ Ekran Görüntüleri

> Aşağıya `reports/figures/` klasöründeki grafiklerden ilgili görselleri ekleyebilirsiniz
> (örn. hedef değişken dağılımı, korelasyon matrisi, confusion matrix, ROC eğrisi).

```
![Hedef Değişken Dağılımı](reports/figures/02_target_distribution.png)
![Korelasyon Matrisi](reports/figures/03_correlation_heatmap.png)
```

## 🚀 Gelecekte Yapılabilecek Geliştirmeler

- Sınıf dengesizliğini gidermek için SMOTE / undersampling gibi tekniklerin denenmesi.
- Hiperparametre optimizasyonu (GridSearchCV / Optuna) ile model performansının artırılması.
- Zaman serisi bakış açısıyla (ardışık sensör okumaları arasındaki değişim/hız) yeni
  özelliklerin türetilmesi.
- Modelin bir REST API (FastAPI/Flask) üzerinden servis edilmesi.
- Model performansını izlemek için basit bir MLOps / monitoring katmanı eklenmesi.
- Gerçek AI4I 2020 veri setiyle karşılaştırmalı bir analiz yapılması.

## 👤 Yazar

Bilgisayar Mühendisliği öğrencisi — Yaz Stajı Projesi (Veri Bilimi / IT Departmanı)
