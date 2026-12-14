from veri_isleme import veri_hazirla
from model import modeli_calistir, parametreler

# 1. Veriyi hazırla ve böl
X_train, X_test, y_train, y_test = veri_hazirla("heart_disease.csv")

# 2. Modeli eğit ve metrik sonuçlarını al
sonuclar = modeli_calistir(X_train, X_test, y_train, y_test)

# 3. Ekrana yazdır
print("Kullanılan Algoritma: ExtraTreesClassifier")
print("\n--- Model Parametreleri ---")
for isim, deger in parametreler.items():
    print(f"{isim}: {deger}")

print("\n--- Değerlendirme Metrikleri ---")
for metrik, skor in sonuclar.items():
    print(f"{metrik}: {skor:.4f}")