# 🧠 İskemik İnme Vakalarında Bulanık Mantık ile Doku Hasar Tespiti

> Mamdani tipi Bulanık Mantık kullanarak beyin CT görüntülerinde iskemik lezyon risk haritası üreten masaüstü uygulama.

---

## 📌 Proje Hakkında

Bu proje, pıhtı atması (iskemik inme) sonrası çekilen beyin tomografisi (CT/DICOM) görüntülerinde doku hasar riskini piksel düzeyinde tespit etmeyi amaçlamaktadır.

Sistem, her piksel için üç girdi değişkenini bulanık mantık kurallarıyla değerlendirerek **0-100 arası sürekli bir risk skoru** üretir. Bu skor doktora "nereye bakması gerektiğini" gösteren görsel bir risk haritasına dönüştürülür.

### Tespit Edilen Bölgeler

| Bölge | Açıklama | Risk Skoru |
|-------|----------|------------|
| 🟢 Sağlıklı Doku | Normal kan akışı, hasarlanmamış | 0 – 33 |
| 🟠 Penumbra | Kurtarılabilir geçiş bölgesi – acil müdahale | 34 – 66 |
| 🔴 Ölü Doku | Geri döndürülemez iskemik hasar | 67 – 100 |

---

## 🔬 Sistem Mimarisi

```
DICOM Dosyası
     │
     ▼
┌─────────────────┐
│  Ön İşleme      │  HU pencereleme, Gaussian filtre
│  (OpenCV)       │  Skull stripping, 512×512 normalize
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Girdi Üretimi  │  Piksel parlaklığı
│                 │  5×5 Komşu ortalaması
│                 │  Sol-Sağ Asimetri skoru
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Bulanık Mantık │  Mamdani FIS
│  Motoru         │  27 Kural
│  (skfuzzy)      │  Centroid defuzzification
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Risk Haritası  │  Hot colormap
│  (Görselleştirme│  CT + Risk overlay
└─────────────────┘
```

---

## 🧩 Bulanık Mantık Sistemi

### Girdi Değişkenleri

| Girdi | Aralık | Bulanık Kümeler | Gerekçe |
|-------|--------|-----------------|---------|
| Piksel Parlaklığı | 0–255 | Koyu / Normal / Parlak | İskemik ödem koyu görünür |
| Komşu Ortalaması | 0–255 | Düşük / Orta / Yüksek | Gürültü eliminasyonu |
| Asimetri Skoru | 0–100 | Düşük / Orta / Yüksek | Sol-sağ lob karşılaştırması |

### Çıktı

| Çıktı | Aralık | Fonksiyon |
|-------|--------|-----------|
| Risk Skoru | 0–100 | Centroid defuzzification |

### Üyelik Fonksiyonları

- **Yamuk (trapmf):** Uç değerlerde (kemik, ölü doku) kararlılık
- **Üçgen (trimf):** Geçiş bölgelerinde hassas ayrım
- **Toplam:** 27 kural — 3 girdi × 3 küme = 3³ tam kombinasyon

### Temel Kural Grupları

```
Kural 3:  Koyu + Düşük komşu + Yüksek asimetri → Yüksek Risk (Lezyon çekirdeği)
Kural 1:  Koyu + Düşük komşu + Düşük asimetri  → Düşük Risk  (Ventrikül boşluğu)
Kural 7-9: Koyu + Yüksek komşu + Herhangi       → Düşük Risk  (Gürültü filtresi)
Kural 13: Normal + Orta komşu + Düşük asimetri  → Düşük Risk  (Sağlıklı doku)
```

---

## 🖥️ Arayüz

Tkinter tabanlı masaüstü arayüzü:

- 📂 DICOM dosyası yükleme
- ▶ Analiz başlatma (adım adım ilerleme çubuğu)
- 4 panelli görsel çıktı: Orijinal | Skull Strip | Risk Haritası | CT+Risk Overlay
- Risk dağılımı istatistikleri (Düşük / Orta / Yüksek yüzdeleri)
- 💾 PNG olarak dışa aktarma
- 📊 Üyelik fonksiyonları görüntüleyici
- 🧪 Sentetik test modu (gerçek DICOM olmadan test)

---

## ⚙️ Kurulum

### Gereksinimler

- Python 3.8+
- pip

### Kütüphaneleri Kur

```bash
pip install pydicom numpy opencv-python scikit-fuzzy matplotlib scipy
```

### Çalıştır

```bash
python arayuz.py
```

---

## 📁 Dosya Yapısı

```
iskemik-inme-fuzzy-logic/
│
├── arayuz.py          # Ana uygulama (GUI + pipeline)
└── README.md          # Bu dosya
```

---

## 🚀 Kullanım

1. `python arayuz.py` ile uygulamayı başlat
2. **📂 Dosya Seç** ile `.dcm` uzantılı DICOM dosyanı seç
3. **▶ Analizi Başlat** butonuna tıkla
4. Analiz tamamlandığında 4 panelli sonucu incele
5. **💾 PNG Kaydet** ile sonucu kaydet

### Sentetik Test (DICOM yoksa)

1. Yeşil **🧪 Sentetik** çubuğundan lezyon tarafını (Sol/Sağ), yarıçapını ve yoğunluğunu ayarla
2. **Sentetik Oluştur & Analiz Et** butonuna tıkla
3. Sistem bilerek lezyon eklenmiş sahte bir beyin görüntüsü oluşturarak analiz eder

---

## 🔧 Teknik Detaylar

### Performans Optimizasyonu

512×512 görüntüde ~200.000 beyin pikseli bulunmaktadır. Tüm pikseller için tek tek bulanık çıkarım yapmak çok yavaştır. Bu nedenle **4×4 blok örnekleme** stratejisi uygulanmıştır:

- Görüntü 4×4 bloklara ayrılır → 128×128 = 16.384 blok
- Her blok için bir kez bulanık çıkarım yapılır
- Sonuç bicubic interpolasyonla 512×512'ye büyütülür
- İşlem hızı ~15× artmaktadır

### HU Pencereleme

```
Beyin penceresi: WL=40, WW=80
HU aralığı: [0, 80]
```

---

## 📚 Kullanılan Teknolojiler

| Teknoloji | Kullanım |
|-----------|----------|
| Python | Ana dil |
| pydicom | DICOM okuma |
| OpenCV | Görüntü işleme, skull stripping |
| scikit-fuzzy | Mamdani FIS, üyelik fonksiyonları |
| NumPy / SciPy | Piksel işlemleri |
| Matplotlib | Görselleştirme |
| Tkinter | Masaüstü GUI |

---

## ⚠️ Önemli Not

Bu sistem akademik bir proje olup **tıbbi tanı aracı değildir**. Klinik kullanım için onaylı tıbbi yazılımlar kullanılmalıdır.

---

## 📄 Lisans

MIT License — Akademik kullanım serbesttir.