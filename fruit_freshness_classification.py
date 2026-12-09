import os
import shutil
import random
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import kagglehub

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.applications import (
    MobileNetV2,
    ResNet50,
    EfficientNetB0,
    DenseNet121,
)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_prep
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_prep
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_prep
from tensorflow.keras.applications.densenet import preprocess_input as densenet_prep


# Sabit Parametreler
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 6
CALISMA_DIZINI = "./meyve_veriseti"
CIKTI_KLASORU = "./images"

SECILEN_SINIFLAR = ["freshapples", "rottenapples", "freshbanana", "rottenbanana"]
SINIF_ISIMLERI_TR = {
    "freshapples": "Taze Elma",
    "rottenapples": "Çürük Elma",
    "freshbanana": "Taze Muz",
    "rottenbanana": "Çürük Muz",
}


def verisetini_hazirla():
    """Kaggle üzerinden veri setini indirir ve seçilen 4 sınıfı düzenler."""
    dataset_path = kagglehub.dataset_download(
        "sriramr/fruits-fresh-and-rotten-for-classification"
    )
    print("İndirilen ana dizin:", dataset_path)

    train_src, test_src = None, None
    for root, dirs, _ in os.walk(dataset_path):
        if "freshapples" in dirs and "train" in root.lower():
            train_src = root
        if "freshapples" in dirs and "test" in root.lower():
            test_src = root

    if os.path.exists(CALISMA_DIZINI):
        shutil.rmtree(CALISMA_DIZINI)

    for bolum, kaynak in [("train", train_src), ("test", test_src)]:
        for sinif in SECILEN_SINIFLAR:
            hedef_klasor = os.path.join(CALISMA_DIZINI, bolum, sinif)
            os.makedirs(hedef_klasor, exist_ok=True)
            kaynak_klasor = os.path.join(kaynak, sinif)
            for dosya in os.listdir(kaynak_klasor):
                shutil.copy(
                    os.path.join(kaynak_klasor, dosya),
                    os.path.join(hedef_klasor, dosya),
                )

    print("Veri seti 4 sınıf olarak başarıyla hazırlandı.\n")


def model_olustur(ModelSinifi, sinif_sayisi=4):
    """Transfer Learning tabanlı sınıflandırma modelini oluşturur."""
    base_model = ModelSinifi(
        weights="imagenet", include_top=False, input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(sinif_sayisi, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def modelleri_egit_ve_karsilastir():
    """4 farklı hazır modeli eğitir, test eder ve karşılaştırma tablosu döndürür."""
    modeller_sozlugu = {
        "MobileNetV2": (MobileNetV2, mobilenet_prep),
        "ResNet50": (ResNet50, resnet_prep),
        "EfficientNetB0": (EfficientNetB0, efficientnet_prep),
        "DenseNet121": (DenseNet121, densenet_prep),
    }

    sonuclar_listesi = []
    gecmisler = {}
    egitilmis_modeller = {}
    test_generators = {}

    for model_adi, (ModelSinifi, prep_func) in modeller_sozlugu.items():
        print(f"\n{'=' * 55}\nEĞİTİM BAŞLIYOR: {model_adi}\n{'=' * 55}")

        train_datagen = ImageDataGenerator(
            preprocessing_function=prep_func,
            rotation_range=20,
            zoom_range=0.15,
            horizontal_flip=True,
            validation_split=0.2,
        )
        test_datagen = ImageDataGenerator(preprocessing_function=prep_func)

        train_gen = train_datagen.flow_from_directory(
            os.path.join(CALISMA_DIZINI, "train"),
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
            subset="training",
            shuffle=True,
        )
        val_gen = train_datagen.flow_from_directory(
            os.path.join(CALISMA_DIZINI, "train"),
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
            subset="validation",
            shuffle=False,
        )
        test_gen = test_datagen.flow_from_directory(
            os.path.join(CALISMA_DIZINI, "test"),
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
            shuffle=False,
        )

        model = model_olustur(ModelSinifi, sinif_sayisi=len(SECILEN_SINIFLAR))

        baslangic = time.time()
        history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, verbose=1)
        egitim_suresi = time.time() - baslangic

        test_loss, test_acc = model.evaluate(test_gen, verbose=0)
        toplam_parametre = model.count_params()

        sonuclar_listesi.append({
            "Model": model_adi,
            "Test Doğruluğu (%)": round(test_acc * 100, 2),
            "Test Kaybı (Loss)": round(test_loss, 4),
            "Eğitim Süresi (sn)": round(egitim_suresi, 1),
            "Parametre Sayısı": f"{toplam_parametre:,}",
        })

        gecmisler[model_adi] = history.history
        egitilmis_modeller[model_adi] = model
        test_generators[model_adi] = test_gen

    df_sonuclar = pd.DataFrame(sonuclar_listesi).sort_values(
        by="Test Doğruluğu (%)", ascending=False
    )
    print("\n==================== 4 MODEL KARŞILAŞTIRMA TABLOSU ====================")
    print(df_sonuclar.to_string(index=False))
    print("=======================================================================\n")

    return df_sonuclar, gecmisler, egitilmis_modeller, test_generators


def karsilastirma_grafiklerini_ciz(df_sonuclar, gecmisler):
    """4 modelin doğruluk eğrilerini ve final test başarılarını çizer ve kaydeder."""
    os.makedirs(CIKTI_KLASORU, exist_ok=True)
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 2, 1)
    for model_adi, hist in gecmisler.items():
        plt.plot(hist["val_accuracy"], marker="o", linewidth=2, label=model_adi)
    plt.title("4 Modelin Doğrulama Başarısı (Validation Accuracy)")
    plt.xlabel("Epoch (Tur)")
    plt.ylabel("Doğruluk Oranı")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    renkler = ["#2ecc71", "#3498db", "#9b59b6", "#e67e22"]
    bars = plt.bar(
        df_sonuclar["Model"],
        df_sonuclar["Test Doğruluğu (%)"],
        color=renkler,
        width=0.55,
    )
    plt.ylim(80, 101)
    plt.title("Test Veri Seti Nihai Doğruluk Karşılaştırması (%)")
    plt.ylabel("Doğruluk (%)")
    for bar in bars:
        yval = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            yval + 0.4,
            f"%{yval:.2f}",
            ha="center",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(os.path.join(CIKTI_KLASORU, "model_karsilastirma.png"), dpi=300)
    plt.show()


def ornek_tahminleri_goster(df_sonuclar, egitilmis_modeller, test_generators):
    """En başarılı modeli kullanarak 5 doğru ve 3 yanlış tahmin örneğini görselleştirir."""
    en_iyi_model_adi = df_sonuclar.iloc[0]["Model"]
    print(f"Nihai tahminler için seçilen en başarılı model: {en_iyi_model_adi}\n")

    secilen_model = egitilmis_modeller[en_iyi_model_adi]
    secilen_test_gen = test_generators[en_iyi_model_adi]
    sinif_indeksleri = {
        v: SINIF_ISIMLERI_TR[k] for k, v in secilen_test_gen.class_indices.items()
    }

    secilen_test_gen.reset()
    tahmin_olasiliklari = secilen_model.predict(secilen_test_gen)
    tahmin_edilen_siniflar = np.argmax(tahmin_olasiliklari, axis=1)
    gercek_siniflar = secilen_test_gen.classes
    dosya_yollari = secilen_test_gen.filepaths

    dogru_indeksler = np.where(tahmin_edilen_siniflar == gercek_siniflar)[0]
    yanlis_indeksler = np.where(tahmin_edilen_siniflar != gercek_siniflar)[0]

    print(f"Toplam Test Görüntüsü: {len(gercek_siniflar)}")
    print(f"Doğru Tahmin Sayısı: {len(dogru_indeksler)}")
    print(f"Yanlış Tahmin Sayısı: {len(yanlis_indeksler)}\n")

    random.seed(42)
    secilen_dogrular = random.sample(list(dogru_indeksler), min(5, len(dogru_indeksler)))
    secilen_yanlislar = random.sample(list(yanlis_indeksler), min(3, len(yanlis_indeksler)))
    gosterilecek_indeksler = secilen_dogrular + secilen_yanlislar

    plt.figure(figsize=(16, 8))
    for i, idx in enumerate(gosterilecek_indeksler):
        plt.subplot(2, 4, i + 1)
        img = tf.keras.utils.load_img(dosya_yollari[idx], target_size=IMG_SIZE)
        plt.imshow(img)
        plt.axis("off")

        gercek_etiket = sinif_indeksleri[gercek_siniflar[idx]]
        tahmin_etiket = sinif_indeksleri[tahmin_edilen_siniflar[idx]]
        guven_skoru = np.max(tahmin_olasiliklari[idx]) * 100

        dogru_mu = gercek_siniflar[idx] == tahmin_edilen_siniflar[idx]
        durum = "DOĞRU TAHMİN" if dogru_mu else "YANLIŞ TAHMİN"
        renk = "green" if dogru_mu else "red"

        plt.title(
            f"{durum}\nGerçek: {gercek_etiket}\nTahmin: {tahmin_etiket} (%{guven_skoru:.1f})",
            color=renk,
            fontsize=10,
            fontweight="bold",
        )

    plt.suptitle(
        f"{en_iyi_model_adi} Modeli Örnek Test Tahminleri",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(CIKTI_KLASORU, "ornek_tahminler.png"), dpi=300)
    plt.show()


if __name__ == "__main__":
    verisetini_hazirla()
    df_sonuclar, gecmisler, egitilmis_modeller, test_generators = modelleri_egit_ve_karsilastir()
    karsilastirma_grafiklerini_ciz(df_sonuclar, gecmisler)
    ornek_tahminleri_goster(df_sonuclar, egitilmis_modeller, test_generators)
