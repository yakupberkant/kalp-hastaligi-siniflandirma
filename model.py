from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Hocanın istediği: Algoritma parametrelerini bir değişkende tutuyoruz
parametreler = {
    "n_estimators": 100,        # Kurulacak karar ağacı sayısı
    "max_depth": 10,            # Ağaçların maksimum derinliği (ezberlemeyi önler)
    "min_samples_split": 5,     # Bir dalın ikiye bölünmesi için en az satır sayısı
    "criterion": "gini",        # Ağacın dallanma kalitesini ölçme yöntemi
    "class_weight": "balanced", # %80 sağlıklı - %20 hasta dengesizliğini dengeler
    "random_state": 42          # Her çalıştırmada aynı sonucu almak için sabit sayı
}


def modeli_calistir(X_train, X_test, y_train, y_test):
    # 1. Modeli belirlediğimiz parametrelerle oluşturuyoruz
    model = ExtraTreesClassifier(**parametreler)

    # 2. Modeli eğitim verisiyle eğitiyoruz (öğrenme aşaması)
    model.fit(X_train, y_train)

    # 3. Hiç görmediği test verisiyle tahmin yaptırıyoruz
    tahminler = model.predict(X_test)

    # 4. Hocanın istediği: 4 metriği hesaplayıp bir değişkende tutuyoruz
    sonuclar = {
        "Accuracy": accuracy_score(y_test, tahminler),
        "Precision": precision_score(y_test, tahminler, zero_division=0),
        "Recall": recall_score(y_test, tahminler, zero_division=0),
        "F1_Score": f1_score(y_test, tahminler, zero_division=0)
    }

    return sonuclar