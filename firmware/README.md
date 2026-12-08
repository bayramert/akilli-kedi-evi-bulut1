# 🐾 Akıllı Kedi Evi v10 — ESP32 & ESP32-CAM Firmware Dosyaları

Bu klasör, bulut sunucusu (`main.py`) ve kullanıcı uygulaması (`static/index.html`) ile **%100 uyumlu** çalışan donanım yazılımlarını içerir.

---

## 📁 Klasör Yapısı

1. **`akilli_kedi_evi_ana_esp32/akilli_kedi_evi_ana_esp32.ino`**
   - **Kart:** 30-Pin ESP32 DevKit (`ESP32 Dev Module`)
   - **Görev:** Mama motoru (TMC2209 + NEMA17), tartı (HX711 + 5 kg Load Cell), su pompası (LR7843 MOSFET + 12V pompa), 3 şamandıra sensörü (ALT / ÜST / DEPO), BME280 ortam sensörü, ilk Wi-Fi kurulum erişim noktası (`AkilliKulube-Kurulum`) ve Core 0 üzerinde kesintisiz bulut telemetri senkronizasyonu.
2. **`akilli_kedi_evi_esp32cam/akilli_kedi_evi_esp32cam.ino`**
   - **Kart:** `AI Thinker ESP32-CAM` (OV2640 kamera modülü)
   - **Görev:** Ana ESP32 ile ekstra sinyal kablosuna ihtiyaç duymadan otomatik eşleşir; ev Wi-Fi ağı üzerinden bulut sunucusuna (`POST /api/cihaz/kare`) canlı JPEG kareleri aktarır. Bulut sunucusu eğitilmiş YOLOv8 modeli (`models/best.onnx`) ile kediyi algılayıp **yeşil çerçeve** çizer ve bildirim gönderir.
3. **`hx711_kalibrasyon/hx711_kalibrasyon.ino`**
   - **Kart:** 30-Pin ESP32 DevKit (`ESP32 Dev Module`)
   - **Görev:** İsteğe bağlı tartı kalibrasyon aracı. Hesaplanan `CAL_FACTOR` katsayısını doğrudan ESP32 kalıcı hafızasına (NVS) kaydeder.

---

## 🔌 Ana ESP32 GPIO Bağlantı Tablosu

| Bileşen / Modül | Modül Pini | ESP32 GPIO | Açıklama |
| :--- | :--- | :--- | :--- |
| **TMC2209 Step Sürücü** | `STEP` | **GPIO 13** | Step darbe çıkışı |
| **TMC2209 Step Sürücü** | `DIR` | **GPIO 14** | Dönüş yönü (`MOTOR_TERS` ile yazılımdan değiştirilebilir) |
| **TMC2209 Step Sürücü** | `EN` | **GPIO 22** | Aktif LOW (`LOW` = motor aktif, `HIGH` = serbest) |
| **HX711 Tartı Modülü** | `DT (DOUT)` | **GPIO 32** | 5 kg Load Cell veri hattı (VCC -> 3.3V) |
| **HX711 Tartı Modülü** | `SCK` | **GPIO 33** | HX711 saat hattı |
| **LR7843 MOSFET (Pompa)** | `IN (PWM)` | **GPIO 23** | `HIGH` olduğunda 12V su pompasını çalıştırır |
| **ALT Sınır Şamandıra** | Kontak 1 | **GPIO 25** | Diğer ucu `GND` (`INPUT_PULLUP`) |
| **ÜST Sınır Şamandıra** | Kontak 1 | **GPIO 26** | Diğer ucu `GND` (`INPUT_PULLUP`) |
| **Ana Su Deposu Şamandıra** | Kontak 1 | **GPIO 27** | Diğer ucu `GND` (`INPUT_PULLUP`) |
| **BME280 Ortam Sensörü** | `SDA` | **GPIO 21** | I2C veri (`0x76` veya `0x77` otomatik tanınır) |
| **BME280 Ortam Sensörü** | `SCL` | **GPIO 19** | I2C saat |
| **Dahili BOOT Tuşu** | `BOOT` | **GPIO 0** | 2.5 sn basılı tutulursa Wi-Fi hafızasını sıfırlar |

> **Besleme Notu:** 12V adaptör -> NEMA17 (`VMOT`) ve 12V su pompası (+ UF5408 ters diyot). Buck regülatör **5.00V** çıkışı -> Breadboard `+5V` hattından Ana ESP32 `VIN` ve ESP32-CAM `5V` pinlerini besler; tüm `GND` hatları ortaktır.

---

## 🛠️ Arduino IDE Kurulumu ve Kütüphaneler

1. **ESP32 Kart Paketi:**
   - *Arduino IDE -> File -> Preferences -> Additional Boards Manager URLs* kısmına ekleyin:
     `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
   - *Tools -> Board -> Boards Manager* üzerinden **`esp32` by Espressif Systems** paketini kurun.
2. **Gerekli Kütüphaneler (*Tools -> Manage Libraries*):**
   - `HX711 Arduino Library` *(Bogdan Necula)*
   - `Adafruit BME280 Library` *(Adafruit)*
   - `Adafruit Unified Sensor` *(Adafruit)*
   *(ESP32-CAM için ekstra kütüphane gerekmez.)*
3. **Kart Seçimi:**
   - **Ana ESP32 yüklerken:** `Tools -> Board -> esp32 -> ESP32 Dev Module`
   - **ESP32-CAM yüklerken:** `Tools -> Board -> esp32 -> AI Thinker ESP32-CAM`, `PSRAM: Enabled`, `Partition Scheme: Huge APP (3MB No OTA/1MB SPIFFS)`

---

## 📶 İlk Kurulum (Tek Tıkla İki ESP32'yi Ev Wi-Fi + Buluta Bağlama)

1. İki karta da yazılımlarını yükleyip enerji verin.
2. Ana ESP32 otomatik olarak **`AkilliKulube-Kurulum`** (Şifre: **`12345678`**) Wi-Fi ağını açar ve ESP32-CAM arka planda bu ağa bağlanıp beklemeye geçer.
3. Telefonunuzdan kullanıcı uygulamasını açıp **Kurulum** sekmesine girin, ardından telefon Wi-Fi ayarlarından `AkilliKulube-Kurulum` ağına bağlanın.
4. **Ev Wi-Fi Ağlarını Tara** butonuna basıp ev ağınızı (2.4 GHz) seçin, şifrenizi girin (Bulut Sunucu adresi otomatik dolar) ve **"İki ESP32'yi Ev Wi-Fi + Buluta Kalıcı Bağla"** butonuna basın.
5. Hem Ana ESP32 hem de ESP32-CAM ayarları kalıcı hafızalarına (NVS) kaydedip ev Wi-Fi ağınıza bağlanır. Bundan sonra dünyanın her yerinden mobil veri / Wi-Fi ile sistemi izleyip kontrol edebilirsiniz.
