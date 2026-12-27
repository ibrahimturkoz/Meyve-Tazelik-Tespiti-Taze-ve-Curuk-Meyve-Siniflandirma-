# 🍎🍌 Transfer Learning ile Meyve Tazelik Sınıflandırma (Fruit Freshness Classification)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15%2B-FF6F00?logo=tensorflow&logoColor=white)
![Task](https://img.shields.io/badge/Task-Image%20Classification-brightgreen)
![Method](https://img.shields.io/badge/Method-Transfer%20Learning-purple)

Bu proje, **Transfer Learning (Transfer Öğrenmesi)** yöntemini kullanarak meyve görüntülerinden meyve türünü ve tazelik durumunu (**Taze Elma**, **Çürük Elma**, **Taze Muz**, **Çürük Muz**) otomatik olarak sınıflandıran derin öğrenme tabanlı bir görüntü işleme uygulamasıdır.

Çalışma kapsamında problem için en yüksek genelleme başarısını ve verimliliği sunan mimariyi belirlemek amacıyla ImageNet üzerinde önceden eğitilmiş **4 farklı Evrişimli Sinir Ağı (CNN) mimarisi** (`MobileNetV2`, `ResNet50`, `EfficientNetB0`, `DenseNet121`) aynı veri seti ve hiperparametreler altında deneysel olarak karşılaştırılmıştır.

---

## 📌 İçindekiler
- [Veri Seti Hakkında](#-veri-seti-hakkında)
- [Model Mimarisi ve Yöntem](#-model-mimarisi-ve-yöntem)
- [Deneysel Karşılaştırma Sonuçları](#-deneysel-karşılaştırma-sonuçları)
- [Örnek Tahminler ve Hata Analizi](#-örnek-tahminler-ve-hata-analizi)
- [Değerlendirme Soruları ve Yanıtları](#-değerlendirme-soruları-ve-yanıtları)

---

## 📂 Veri Seti Hakkında

* **Veri Seti Adı:** Fruits Fresh and Rotten for Classification
* **Kaggle Bağlantısı:** [sriramr/fruits-fresh-and-rotten-for-classification](https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification)
* **Sınıf Sayısı:** 4 Sınıf
  * `freshapples` — **Taze Elma**
  * `rottenapples` — **Çürük Elma**
  * `freshbanana` — **Taze Muz**
  * `rottenbanana` — **Çürük Muz**
* **Veri Bölümleme Stratejisi:** Eğitim (`train`) dizinindeki görüntüler %80 Eğitim (`Training`, 6.274 görüntü) ve %20 Doğrulama (`Validation`, 1.566 görüntü) olarak ayrılmıştır. Modelin eğitim süreci boyunca hiç görmediği `test` dizini (1.907 görüntü) ise nihai performans ölçümü ve örnek tahminler için kullanılmıştır.

---

## 🧠 Model Mimarisi ve Yöntem

1. **Ön İşleme ve Veri Artırma (Data Augmentation):**
   * Tüm görüntüler `224x224` piksel boyutuna yeniden ölçeklendirilmiş ve her modelin kendi ön işleme fonksiyonu (`preprocess_input`) ile normalize edilmiştir.
   * Aşırı öğrenmeyi (overfitting) engellemek için eğitim verilerine rastgele döndürme (`rotation_range=20`), yakınlaştırma (`zoom_range=0.15`) ve yatay çevirme (`horizontal_flip=True`) uygulanmıştır.
2. **Transfer Learning Yapılandırması:**
   * ImageNet ağırlıklarıyla yüklenen temel modellerin evrişimli katmanları dondurulmuş (`trainable = False`) ve orijinal sınıflandırma katmanları çıkarılmıştır.
   * Dondurulan taban modelin üzerine probleme özel sınıflandırma katmanları eklenmiştir:
     ```text
     Base Model (Frozen) ──▶ GlobalAveragePooling2D ──▶ Dropout(0.3) ──▶ Dense(128, ReLU) ──▶ Dropout(0.2) ──▶ Dense(4, Softmax)
     ```
3. **Eğitim Hiperparametreleri:**
   * **Optimizasyon:** `Adam` (`learning_rate = 0.001`)
   * **Kayıp Fonksiyonu:** `categorical_crossentropy`
   * **Batch Size:** `32` | **Epoch:** `6`
   * **Donanım:** Google Colab — NVIDIA T4 GPU

---

## 📊 Deneysel Karşılaştırma Sonuçları

Aynı eğitim ve test verileri üzerinde çalıştırılan 4 farklı hazır modelin elde ettiği performans sonuçları:

| Sıra | Model Mimarisi | Test Doğruluğu (%) | Test Kaybı (Loss) | Eğitim Süresi (sn) | Toplam Parametre |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **EfficientNetB0** | **%99.84** | **0.0042** | **828.6** | **4,214,055** |
| **2** | **ResNet50** | %99.74 | 0.0068 | 832.0 | 23,850,500 |
| **3** | **DenseNet121** | %99.63 | 0.0094 | 883.1 | 7,169,220 |
| **4** | **MobileNetV2** | %99.32 | 0.0151 | 839.5 | 2,422,468 |

### Eğitim ve Doğruluk Karşılaştırma Grafiği
![Model Karşılaştırma Grafiği](imagesmodel_karsilastirma.png)

*Sol grafik, 4 modelin epoch bazlı doğrulama (validation) başarısını; sağ grafik ise test veri setindeki nihai doğruluk oranlarını karşılaştırmaktadır.*

---

## 🔍 Örnek Tahminler ve Hata Analizi

Nihai model olarak seçilen **EfficientNetB0** mimarisinin daha önce hiç görmediği test görüntüleri üzerindeki **5 doğru** ve **3 yanlış** tahmin sonucu aşağıda görselleştirilmiştir:

![Örnek Tahmin Sonuçları](imagesornek_tahminler.png)

---

## ⚙️ Kurulum ve Çalıştırma

### 1. Google Colab Üzerinde Çalıştırma (Önerilen)
Depodaki `fruit_freshness_classification.ipynb` dosyasını Google Colab üzerinde açın, **Çalışma Zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini aktif edin ve hücreleri sırayla çalıştırın.

### 2. Yerel Ortamda Çalıştırma
```bash
git clone https://github.com/ibrahimturkoz/Meyve-Tazelik-Tespiti-Taze-ve-Curuk-Meyve-Siniflandirma-.git
cd Meyve-Tazelik-Tespiti-Taze-ve-Curuk-Meyve-Siniflandirma-
pip install -r requirements.txt
python fruit_freshness_classification.py
```

---

## 📝 Değerlendirme Soruları ve Yanıtları

### 1. Hangi problemi seçtiniz?
Gıda kalite kontrolü ve tarım teknolojileri alanında kullanılabilecek **"Meyve Tazelik Tespiti (Taze ve Çürük Meyve Sınıflandırma)"** problemini seçtim. Uygulama; görüntüdeki meyvenin türünü (elma veya muz) ve taze mi yoksa çürük mü olduğunu otomatik olarak sınıflandırmaktadır (`Taze Elma`, `Çürük Elma`, `Taze Muz`, `Çürük Muz` olmak üzere 4 sınıf).

### 2. Hangi veri setini kullandınız?
Kaggle platformunda açık erişimli olarak paylaşılan **"Fruits Fresh and Rotten for Classification"** (`https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification`) veri setini kullandım. Bu veri seti içerisinden 4 farklı sınıfa ait etiketli eğitim ve test görüntüleri ayrıştırılarak model eğitimi ve değerlendirmesi gerçekleştirilmiştir.

### 3. Hangi hazır modelleri kullandınız?
Transfer Learning kapsamında en uygun mimariyi belirlemek amacıyla ImageNet veri setiyle önceden eğitilmiş **4 farklı hazır model** aynı veri seti ve hiperparametrelerle (6 epoch, Adam optimizer, 224x224 giriş boyutu) test edilmiştir: **MobileNetV2**, **ResNet50**, **EfficientNetB0** ve **DenseNet121**.

### 4. Neden bu modeli tercih ettiniz?
Yapılan 4'lü deneysel karşılaştırma sonucunda **EfficientNetB0** modeli daha önce hiç görmediği test veri setinde **%99.84** doğruluk oranı ve **0.0042** kayıp değeri ile en yüksek başarıyı elde etmiştir. Ayrıca yalnızca 4,2 milyon parametre ile en düşük parametre sayısına sahip modellerden biri olması, eğitim süresinin diğer modellerle kıyaslanabilir olması ve meyve yüzeyindeki renk değişimleri ile çürük lekelerini ayırt etme performansı birlikte değerlendirilerek nihai tahmin modeli olarak **EfficientNetB0** tercih edilmiştir.

### 5. Modelinizin elde ettiği başarı sonucu nedir?
Test veri seti üzerinde denenen 4 modelin elde ettiği doğruluk oranları şöyledir:
* **EfficientNetB0:** %99.84
* **ResNet50:** %99.74
* **DenseNet121:** %99.63
* **MobileNetV2:** %99.32

Seçilen nihai model (EfficientNetB0), daha önce hiç görmediği test verilerinde toplam **%99.84** başarı elde etmiştir.

### 6. Model hangi örneklerde hata yaptı?
Model genel olarak taze meyveler ile belirgin şekilde çürümüş meyveleri %98–%100 arası güven oranıyla doğru ayırt etmiştir. Yanlış tahmin yaptığı çok az sayıdaki örnek incelendiğinde; **henüz çürüme başlangıcında olan, sadece küçük veya açık renkli lekelere sahip meyveleri "Taze" olarak sınıflandırdığı** ya da meyvenin sap ve gölge kısımlarındaki doğal koyulukları çürük lekesiyle karıştırdığı gözlemlenmiştir.

### 7. Sizce uygulama nasıl geliştirilebilir?
* **Fine-Tuning (İnce Ayar):** Başlangıçta dondurulan temel modelin son birkaç evrişim katmanı eğitime açılarak çok düşük bir öğrenme oranı (`learning_rate=1e-5`) ile ince ayar yapılabilir ve erken aşama çürük lekelerinin tespiti güçlendirilebilir.
* **Veri Seti Çeşitliliği:** Farklı ışık açılarında çekilmiş, kısmen çürümüş (orta tazelikte) ara sınıflar ve portakal, çilek, domates gibi yeni ürün türleri veri setine eklenebilir.
* **Gerçek Zamanlı Kullanım:** Eğitilen model TensorFlow Lite (`.tflite`) formatına dönüştürülerek mobil uygulamalara veya market/hal kalite kontrol kamera sistemlerine entegre edilebilir.
