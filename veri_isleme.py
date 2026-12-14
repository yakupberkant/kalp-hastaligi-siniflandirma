import pandas as pd
from sklearn.model_selection import train_test_split


def veri_hazirla(dosya_adi):
    # 1. CSV dosyasını okuyoruz
    df = pd.read_csv(dosya_adi)

    # 2. Hedef sütunu (Kalp Hastalığı Durumu) ayırıyoruz: Yes -> 1, No -> 0
    df = df.dropna(subset=["Heart Disease Status"])
    y = df["Heart Disease Status"].map({"Yes": 1, "No": 0})
    X = df.drop("Heart Disease Status", axis=1)

    # 3. Alkol sütunundaki boşluklar aslında "Yok" (None) demek, onları dolduruyoruz
    X["Alcohol Consumption"] = X["Alcohol Consumption"].fillna("Yok")

    # 4. Diğer sütunlardaki boş hücreleri dolduruyoruz
    for sutun in X.columns:
        if X[sutun].dtype == "object":
            # Yazı (metin) sütunlarını en sık geçen değerle doldur
            X[sutun] = X[sutun].fillna(X[sutun].mode()[0])
        else:
            # Sayısal sütunları o sütunun ortalamasıyla doldur
            X[sutun] = X[sutun].fillna(X[sutun].mean())

    # 5. Yazı (metin) sütunlarını makinenin anlayacağı 0 ve 1'lere çeviriyoruz
    X = pd.get_dummies(X, drop_first=True)

    # 6. Verinin %80'ini eğitim, %20'sini test için ayırıyoruz
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test