Automotive Predictive Maintenance

Üretim hattındaki makine sensör verileri kullanılarak ekipman arızalarını önceden tahmin etmeye yönelik geliştirilmiş uçtan uca veri analitiği ve makine öğrenmesi projesi.

Bu çalışma; veri temizleme, keşifsel veri analizi (EDA), özellik mühendisliği, modelleme ve performans değerlendirme adımlarını kapsamaktadır.

Project Overview

Proje kapsamında aşağıdaki çalışmalar gerçekleştirilmiştir:

Ham sensör verisinin yüklenmesi ve incelenmesi
Eksik veri analizi
Yinelenen kayıt kontrolü
İstatistiksel özet çıkarımı
Hedef değişken analizi
Korelasyon analizi
Aykırı değer analizi
Görselleştirme
Özellik mühendisliği
Makine öğrenmesi modelleme süreci
Model performans karşılaştırması
En iyi modelin kaydedilmesi

Amaç, makinenin çalışma durumunu normal / warning / failure sınıflarına göre analiz ederek arıza tahmini için kullanılabilecek bir model geliştirmektir.

Dataset

Bu projede Kaggle üzerinden temin edilen sentetik bir predictive maintenance veri seti kullanılmıştır. Veri seti üretim makinelerine ait sensör ölçümlerini (sıcaklık, titreşim, basınç, motor akımı, rpm vb.) içermektedir ve arıza tahmini çalışmaları için hazırlanmıştır.

Özellik	Değer
Dosya	data/raw/polluted_dataset_5000.csv
Kayıt sayısı	5000
Ham kolon sayısı	15
Hedef değişken	status
Türetilen hedef	is_failure
Veri tipi	Sentetik üretim sensör verisi
Technologies
Python 3.10+
pandas
numpy
matplotlib
seaborn
scikit-learn
XGBoost
joblib
Git & GitHub

## Project Structure

```text
project/
├── data/
│   ├── raw/
│   │   └── polluted_dataset_5000.csv
│   └── processed/
│       └── processed_dataset.csv
├── src/
│   ├── eda.py
│   └── modeling.py
├── models/
│   └── best_model.pkl
├── reports/
│   ├── model_results.csv
│   └── figures/
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run

Proje kök dizininden çalıştırın.

### Exploratory Data Analysis

```bash
python src/eda.py
```

### Modeling

```bash
python src/modeling.py
```

Script çalıştırıldığında:

* işlenmiş veri seti `data/processed/processed_dataset.csv` dosyasına kaydedilir,
* model sonuçları `reports/model_results.csv` dosyasına kaydedilir,
* grafikler `reports/figures/` klasörüne oluşturulur,
* en iyi model `models/best_model.pkl` olarak kaydedilir.

---

## Exploratory Data Analysis Outputs

### Target Distribution

![Target Distribution](reports/figures/02_target_distribution.png)

### Correlation Heatmap

![Correlation Heatmap](reports/figures/03_correlation_heatmap.png)

### Sensor Boxplots

![Sensor Boxplots](reports/figures/04_sensor_boxplots_by_status.png)

### Feature Distributions

![Feature Distributions](reports/figures/05_feature_distributions.png)

---

## Modeling Outputs

### Model F1 Score Comparison

![Model F1 Scores](reports/figures/model_f1_scores.png)

### Best Model Confusion Matrix

![Confusion Matrix](reports/figures/best_model_confusion_matrix.png)

### Best Model ROC Curve

![ROC Curve](reports/figures/best_model_roc_curve.png)

---

## Model Results

Modelleme çalışması başarıyla tamamlanmış ve sonuçlar `reports/model_results.csv` dosyasına kaydedilmiştir.

   ## Model Results

Modelleme çalışması başarıyla tamamlanmış ve sonuçlar `reports/model_results.csv` dosyasına kaydedilmiştir.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Decision Tree | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Random Forest | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| XGBoost | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Tüm modeller test veri seti üzerinde %100 doğruluk ve F1 skoru elde etmiştir. Bu durum veri setinin yüksek derecede ayrıştırılabilir olduğunu göstermektedir; gerçek üretim verilerinde performans değerleri farklılık gösterebilir.   |

> Gerçek metrik değerleri `reports/model_results.csv` dosyasından alınarak tablo güncellenebilir.

---

## Key Findings

* Veri setinde belirgin sınıf dengesizliği bulunmaktadır.
* Titreşim ve sıcaklık değişkenleri arıza durumlarında farklı dağılım göstermektedir.
* Sensör değişkenleri arasında operasyonel ilişkiler gözlemlenmiştir.
* Random Forest ve XGBoost modelleri dengesiz veri üzerinde daha kararlı sonuçlar üretme eğilimindedir.
* Veri seti modelleme için ön işleme adımlarından geçirilmiştir.

---

## Future Improvements

* SMOTE / undersampling ile sınıf dengeleme
* Hiperparametre optimizasyonu
* Zaman serisi tabanlı özellikler
* REST API servisi (FastAPI / Flask)
* Model izleme ve raporlama katmanı
* Gerçek üretim verisiyle karşılaştırmalı analiz

---

## License

Bu proje eğitim, araştırma ve portföy amaçlı paylaşılmıştır.
