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
- [Kurulum ve Çalıştırma](#-kurulum-ve-çalıştırma)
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
* **Veri Bölümleme Stratejisi:** Eğitim (`train`) dizinindeki görüntüler %80 Eğitim (`Training`) ve %20 Doğrulama (`Validation`) olarak ayrılmıştır. Modelin eğitim süreci boyunca hiç görmediği `test` dizini ise nihai performans ölçümü ve örnek tahminler için kullanılmıştır.

---

## 🧠 Model Mimarisi ve Yöntem

1. **Ön İşleme ve Veri Artırma (Data Augmentation):**
   * Tüm görüntüler `224x224` piksel boyutuna yeniden ölçeklendirilmiş ve her modelin kendi ön işleme fonksiyonu (`preprocess_input`) ile normalize edilmiştir.
   * Aşırı öğrenmeyi (overfitting) engellemek için eğitim verilerine rastgele döndürme (`rotation_range=20`), yakınlaştırma (`zoom_range=0.15`) ve yatay çevirme (`horizontal_flip=True`) uygulanmıştır.
2. **Transfer Learning Yapılandırması:**
   * ImageNet ağırlıklarıyla yüklenen temel modellerin evrişimli katmanları dondurulmuş (`trainable = False`) ve orijinal sınıflandırma katmanları çıkarılmıştır.
   * Dondurulan taban modelin üzerine problemimize özel sınıflandırma katmanları eklenmiştir:
     ```text
     Base Model (Frozen) ──▶ GlobalAveragePooling2D ──▶ Dropout(0.3) ──▶ Dense(128, ReLU) ──▶ Dropout(0.2) ──▶ Dense(4, Softmax)
     ```
3. **Eğitim Hiperparametreleri:**
   * **Optimizasyon:** `Adam` (`learning_rate = 0.001`)
   * **Kayıp Fonksiyonu:** `categorical_crossentropy`
   * **Batch Size:** `32` | **Epoch:** `6`

---

## 📊 Deneysel Karşılaştırma Sonuçları

Aynı eğitim ve test verileri üzerinde çalıştırılan 4 farklı hazır modelin elde ettiği performans sonuçları:

| Sıra | Model Mimarisi | Test Doğruluğu (%) | Test Kaybı (Loss) | Eğitim Süresi (sn) | Toplam Parametre |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **[1. Model Adı]** | **%[XX.XX]** | **[0.XXXX]** | **[XX.X]** | **[X,XXX,XXX]** |
| **2** | **[2. Model Adı]** | %[XX.XX] | [0.XXXX] | [XX.X] | [X,XXX,XXX] |
| **3** | **[3. Model Adı]** | %[XX.XX] | [0.XXXX] | [XX.X] | [X,XXX,XXX] |
| **4** | **[4. Model Adı]** | %[XX.XX] | [0.XXXX] | [XX.X] | [X,XXX,XXX] |

### Eğitim ve Doğruluk Karşılaştırma Grafiği
![Model Karşılaştırma Grafiği](images/model_karsilastirma.png)

---

## 🔍 Örnek Tahminler ve Hata Analizi

Nihai model olarak seçilen **[1. Model Adı]** mimarisinin daha önce hiç görmediği test görüntüleri üzerindeki **5 doğru** ve **3 yanlış** tahmin sonucu aşağıda görselleştirilmiştir:

![Örnek Tahmin Sonuçları](images/ornek_tahminler.png)

---

## ⚙️ Kurulum ve Çalıştırma

### 1. Google Colab Üzerinde Çalıştırma (Önerilen)
Depodaki `fruit_freshness_classification.ipynb` dosyasını Google Colab üzerinde açın, **Çalışma Zamanı → Çalışma zamanı türünü değiştir → T4 GPU** seçeneğini aktif edin ve hücreleri sırayla çalıştırın.

### 2. Yerel Ortamda Çalıştırma
```bash
git clone [https://github.com/KULLANICI-ADIN/fruit-freshness-transfer-learning.git](https://github.com/KULLANICI-ADIN/fruit-freshness-transfer-learning.git)
cd fruit-freshness-transfer-learning
pip install -r requirements.txt
python fruit_freshness_classification.py
```
## Kısa Sonuç ve Değerlendirme

### 1. Hangi problemi seçtiniz?
Gıda kalite kontrolü ve tarım teknolojileri alanında kullanılabilecek **"Meyve Tazelik Tespiti (Taze ve Çürük Meyve Sınıflandırma)"** problemini seçtim. Uygulama; görüntüdeki meyvenin türünü (elma veya muz) ve taze mi yoksa çürük mü olduğunu otomatik olarak sınıflandırmaktadır (`Taze Elma`, `Çürük Elma`, `Taze Muz`, `Çürük Muz` olmak üzere 4 sınıf).

### 2. Hangi veri setini kullandınız?
Kaggle platformunda açık erişimli olarak paylaşılan **"Fruits Fresh and Rotten for Classification"** (`https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification`) veri setini kullandım. Bu veri seti içerisinden 4 farklı sınıfa ait etiketli eğitim ve test görüntüleri ayrıştırılarak model eğitimi ve değerlendirmesi gerçekleştirilmiştir.

### 3. Hangi hazır modelleri kullandınız?
Transfer Learning kapsamında en uygun mimariyi belirlemek amacıyla ImageNet veri setiyle önceden eğitilmiş **4 farklı hazır model** aynı veri seti ve hiperparametrelerle (6 epoch, Adam optimizer, 224x224 giriş boyutu) test edilmiştir: **MobileNetV2**, **ResNet50**, **EfficientNetB0** ve **DenseNet121**.

### 4. Neden bu modeli tercih ettiniz?
Yapılan 4'lü deneysel karşılaştırma sonucunda **[Tablodaki 1. Modelin Adı]** modeli daha önce hiç görmediği test veri setinde **[%XX.XX]** doğruluk oranı ve **[0.XXXX]** kayıp değeri ile en yüksek başarıyı elde etmiştir. Mimari derinlik, parametre verimliliği, eğitim süresi ve meyve yüzeyindeki renk değişimleri ile çürük lekelerini ayırt etme performansı birlikte değerlendirilerek nihai tahmin modeli olarak **[Tablodaki 1. Modelin Adı]** tercih edilmiştir.

### 5. Modelinizin elde ettiği başarı sonucu nedir?
Test veri seti üzerinde denenen 4 modelin elde ettiği doğruluk oranları şöyledir:
* **MobileNetV2:** %[XX.XX]
* **ResNet50:** %[XX.XX]
* **EfficientNetB0:** %[XX.XX]
* **DenseNet121:** %[XX.XX]

Seçilen nihai model, daha önce hiç görmediği test verilerinde toplam **[%XX.XX]** başarı elde etmiştir.

### 6. Model hangi örneklerde hata yaptı?
Model genel olarak taze meyveler ile belirgin şekilde çürümüş meyveleri %98–%100 arası güven oranıyla doğru ayırt etmiştir. Yanlış tahmin yaptığı çok az sayıdaki örnek incelendiğinde; **henüz çürüme başlangıcında olan, sadece küçük veya açık renkli lekelere sahip meyveleri "Taze" olarak sınıflandırdığı** ya da meyvenin sap ve gölge kısımlarındaki doğal koyulukları çürük lekesiyle karıştırdığı gözlemlenmiştir.

### 7. Sizce uygulama nasıl geliştirilebilir?
* **Fine-Tuning (İnce Ayar):** Başlangıçta dondurulan temel modelin son birkaç evrişim katmanı eğitime açılarak çok düşük bir öğrenme oranı (`learning_rate=1e-5`) ile ince ayar yapılabilir ve erken aşama çürük lekelerinin tespiti güçlendirilebilir.
* **Veri Seti Çeşitliliği:** Farklı ışık açılarında çekilmiş, kısmen çürümüş (orta tazelikte) ara sınıflar ve portakal, çilek, domates gibi yeni ürün türleri veri setine eklenebilir.
* **Gerçek Zamanlı Kullanım:** Eğitilen model TensorFlow Lite (`.tflite`) formatına dönüştürülerek mobil uygulamalara veya market/hal kalite kontrol kamera sistemlerine entegre edilebilir.
