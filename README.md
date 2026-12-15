# Kalp Hastalığı Sınıflandırma Ödevi

Bu projede Kaggle üzerinde yer alan **Heart Disease Dataset** (`heart_disease.csv`) kullanılarak ikili sınıflandırma modeli eğitilmiştir.

## Proje Dosyaları
- `veri_isleme.py`: Veriyi okur, eksik değerleri doldurur, kategorik sütunları sayısallaştırır ve %80 eğitim / %20 test olarak böler.
- `model.py`: `ExtraTreesClassifier` parametrelerini ve model eğitim/değerlendirme işlemlerini içerir.
- `main.py`: Tüm modülleri çalıştırıp parametre ve metrik sonuçlarını ekrana yazdırır.
- `heart_disease.csv`: Kullanılan veri seti.

## Kullanılan Algoritma ve Parametreler (`parametreler`)
- **Algoritma:** `ExtraTreesClassifier`
- `n_estimators`: 100
- `max_depth`: 10
- `min_samples_split`: 5
- `criterion`: `"gini"`
- `class_weight`: `"balanced"`
- `random_state`: 50

## Değerlendirme Metrikleri (`sonuclar`)
| Metrik | Skor |
| :--- | :--- |
| **Accuracy** | `0.7500` |
| **Precision** | `0.2126` |
| **Recall** | `0.0925` |
| **F1 Score** | `0.1289` |

## Çalıştırma
```bash
pip install pandas scikit-learn
python main.py
