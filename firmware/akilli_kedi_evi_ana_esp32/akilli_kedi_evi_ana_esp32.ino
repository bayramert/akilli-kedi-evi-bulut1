// ============================================================================
//  AKILLI KEDİ EVİ v10 — ANA KONTROL KARTI (ESP32 ESP-32S / 30-Pin DevKit)
// ============================================================================
//  Görevler:
//    1. Mama Sistemi : NEMA17 Step Motor <- TMC2209 (STEP/DIR/EN) + 5kg Load Cell -> HX711
//                      - Otomatik Mod: Mama eşik altına (örn. < 1.0 g) düşüp 5 sn kalınca
//                        hedef gramaja (maks 100 g) tamamlar.
//                      - Manuel Mod  : Uygulamadan +g ekleme (/ekle?g=...) veya hedefe doldurma.
//    2. Su Sistemi   : 12V Peristaltik/Mini Pompa <- LR7843 MOSFET + 3x Reed Şamandıra
//                      (ALT Sınır GPIO25, ÜST Sınır GPIO26, Ana Depo GPIO27)
//    3. Ortam Ölçümü : BME280 (Sıcaklık °C, Nem %, Basınç hPa — I2C GPIO21/GPIO19)
//    4. İlk Kurulum  : "AkilliKulube-Kurulum" (Şifre: 12345678, IP: 192.168.4.1) Wi-Fi ağı
//                      üzerinden tek tıkla hem bu kartı hem ESP32-CAM'i ev Wi-Fi + Buluta bağlar.
//    5. Çift Çekirdek: Bulut HTTPS haberleşmesi Core 0'da çalışır; motor adımları ve
//                      şamandıra güvenlik kontrolleri Core 1'de milisaniyelik kesintisiz sürer.
//
//  Arduino IDE Kurulumu:
//    - Kart        : "ESP32 Dev Module" (esp32 by Espressif Systems)
//    - Kütüphaneler:
//        1) "HX711 Arduino Library" (Bogdan Necula)
//        2) "Adafruit BME280 Library" + "Adafruit Unified Sensor"
//
//  GPIO PIN PLANI (Uygulama ve devre şeması ile birebir uyumlu):
//    GPIO 13 -> TMC2209 STEP
//    GPIO 14 -> TMC2209 DIR
//    GPIO 22 -> TMC2209 EN   (Aktif LOW: LOW = sürücü açık, HIGH = motor serbest)
//    GPIO 32 -> HX711 DT
//    GPIO 33 -> HX711 SCK
//    GPIO 23 -> LR7843 MOSFET IN (HIGH = 12V Su Pompası çalışır)
//    GPIO 25 -> ALT Sınır Şamandıra Sensörü (diğer ucu GND)
//    GPIO 26 -> ÜST Sınır Şamandıra Sensörü (diğer ucu GND)
//    GPIO 27 -> Ana Su Deposu Şamandıra Sensörü (diğer ucu GND)
//    GPIO 21 -> BME280 SDA
//    GPIO 19 -> BME280 SCL
//    GPIO  0 -> Kart Üzeri BOOT Tuşu (2.5 sn basılı tutunca Wi-Fi kurulum moduna döner)
// ============================================================================

#include <WiFi.h>
#include <WiFiClient.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <Preferences.h>
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_BME280.h>
#include "HX711.h"

// ---------------- İSTEĞE BAĞLI VARSAYILAN AĞ / BULUT BİLGİLERİ ----------------
// Boş bırakırsanız kart "AkilliKulube-Kurulum" (Şifre: 12345678) kurulum ağını açar
// ve uygulama içindeki "Kurulum" sekmesinden telefondan kalıcı olarak eşleştirilir.
#define VARSAYILAN_WIFI_SSID   ""
#define VARSAYILAN_WIFI_SIFRE  ""
#define VARSAYILAN_BULUT_URL   ""               // Örn: "https://kullanici-kedi-evi.hf.space"
#define CIHAZ_ANAHTARI         "akillikulube2026" // main.py içindeki CIHAZ_ANAHTARI ile aynı olmalı

// ---------------- KURULUM ERİŞİM NOKTASI (AP) AYARLARI ----------------
#define KURULUM_AP_SSID        "AkilliKulube-Kurulum"
#define KURULUM_AP_SIFRE       "12345678"
#define MDNS_ADRES_ADI         "akillikulube"

// ---------------- GPIO PIN TANIMLARI ----------------
#define BOOT_PIN     0
#define STEP_PIN    13
#define DIR_PIN     14
#define EN_PIN      22
#define HX_DT_PIN   32
#define HX_SCK_PIN  33
#define POMPA_PIN   23
#define ALT_PIN     25
#define UST_PIN     26
#define DEPO_PIN    27
#define SDA_PIN     21
#define SCL_PIN     19

// ---------------- DONANIM VE GÜVENLİK PARAMETRELERİ ----------------
#define CAL_FACTOR_VARS   429.5f   // HX711 kalibrasyon katsayısı (hx711_kalibrasyon.ino ile bulunur)
#define ADIM_TUR          1600     // TMC2209 1/8 mikro-adım -> 200 * 8 = 1600 adım/tur
#define STEP_US           400      // STEP darbe yarı periyodu (µs)
#define MOTOR_TERS        false    // Helezon ters yöne dönüyorsa true yapın
#define KASE_KAPASITE_G   100.0f   // Maksimum mama kasesi kapasitesi (g)
#define MAMA_MAX_MS       35000UL  // Tek seferde maksimum motor çalışma süresi (ms)
#define OTO_HEDEF_VARS    50.0f    // Otomatik mod varsayılan hedef (g)
#define OTO_ESIK_VARS     1.0f     // Otomatik mod varsayılan tetikleme eşiği (g)
#define OTO_BEKLE_MS      5000UL   // Eşik altında kesintisiz bekleme süresi (ms)
#define OTO_ARA_MS        45000UL  // İki otomatik besleme arası minimum bekleme (ms)
#define KAP_YOK_G        -20.0f    // Kase yerinden çıkarılmış algılama eşiği (g)
#define DUR_OKUMA         3        // Hedefe ulaşıldığını doğrulayan ardışık tartı okuma sayısı
#define SICRAMA_G         25.0f    // Tek okumada parazit sıçrama uyarı eşiği (g)

#define POMPA_MAX_MS      180000UL // Su pompası maksimum çalışma zaman aşımı (3 dk)
#define SU_ALTTA_KAPALI   true     // Şamandıra aşağıdayken kontak GND'ye kapalıysa true
#define DEPO_SENSORU_VAR  true     // GPIO 27 ana depo sensörü bağlıysa true

WebServer server(80);
HX711 scale;
Adafruit_BME280 bme;
Preferences nvs;
portMUX_TYPE durumMux = portMUX_INITIALIZER_UNLOCKED;

// ---------------- ÇALIŞMA DURUM DEĞİŞKENLERİ ----------------
String kayitliSsid  = "";
String kayitliSifre = "";
String bulutUrl     = "";

bool kurulumApAcik        = false;
bool yeniKurulumBekliyor  = false;
bool kameraKurulumAldi    = false;
unsigned long kurulumKayitT0 = 0;

float calFactor      = CAL_FACTOR_VARS;
float gram           = 0.0f;
bool  hxVar          = false;
bool  mamaAktif      = false;
float mamaHedef      = OTO_HEDEF_VARS;
unsigned long mamaT0 = 0;
String mamaDurum     = "Hazir";

bool  otoMod         = true;
float otoHedef       = OTO_HEDEF_VARS;
float otoEsik        = OTO_ESIK_VARS;
bool  mamaHata       = false;
unsigned long esikAltT0   = 0;
unsigned long sonOtoBitis = 0;
int   ustSay         = 0;

bool  pompaAcik      = false;
bool  pompaKapali    = false;   // true ise otomatik su kapalı
bool  pompaHata      = false;
bool  manuelSu       = false;
unsigned long pompaT0       = 0;
unsigned long manuelSuBitis = 0;
String suDurum       = "Normal";

bool  bmeVar         = false;
float sicaklik       = NAN;
float nem            = NAN;
float basinc         = NAN;

unsigned long sonTartimMs     = 0;
unsigned long sonBmeMs        = 0;
unsigned long sonWifiDenemeMs = 0;
unsigned long bootBasiliT0    = 0;
bool wifiBagliydi             = false;

// Core 0 -> Core 1 güvenli komut kuyruğu
#define KOMUT_KUYRUK_BOYUT 12
String bekleyenKomutlar[KOMUT_KUYRUK_BOYUT];
volatile int komutYazIdx = 0;
volatile int komutOkuIdx = 0;

void kuyrugaKomutEkle(const String& cmd) {
  portENTER_CRITICAL(&durumMux);
  int sonraki = (komutYazIdx + 1) % KOMUT_KUYRUK_BOYUT;
  if (sonraki != komutOkuIdx) {
    bekleyenKomutlar[komutYazIdx] = cmd;
    komutYazIdx = sonraki;
  }
  portEXIT_CRITICAL(&durumMux);
}

bool kuyruktanKomutAl(String& cmd) {
  bool var = false;
  portENTER_CRITICAL(&durumMux);
  if (komutOkuIdx != komutYazIdx) {
    cmd = bekleyenKomutlar[komutOkuIdx];
    komutOkuIdx = (komutOkuIdx + 1) % KOMUT_KUYRUK_BOYUT;
    var = true;
  }
  portEXIT_CRITICAL(&durumMux);
  return var;
}

// ---------------- YARDIMCI FONKSİYONLAR ----------------
String jsonKacis(const String& s) {
  String out = "";
  out.reserve(s.length() + 8);
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c >= 32) out += c;
  }
  return out;
}

String jsonSayi(float v, int basamak) {
  return isnan(v) ? String("null") : String(v, basamak);
}

String urlTemizle(String u) {
  u.trim();
  while (u.endsWith("/")) u.remove(u.length() - 1);
  return u;
}

String sorguParametresiAl(const String& yol, const String& anahtar) {
  int q = yol.indexOf('?');
  if (q < 0) return "";
  String sorgu = yol.substring(q + 1);
  String aranan = anahtar + "=";
  int bas = 0;
  while (bas < (int)sorgu.length()) {
    int amp = sorgu.indexOf('&', bas);
    if (amp < 0) amp = sorgu.length();
    String parca = sorgu.substring(bas, amp);
    if (parca.startsWith(aranan)) {
      return parca.substring(aranan.length());
    }
    bas = amp + 1;
  }
  return "";
}

void corsBasliklariEkle() {
  server.sendHeader("Access-Control-Allow-Origin", "*");
  server.sendHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  server.sendHeader("Access-Control-Allow-Headers", "*");
}

// ---------------- ŞAMANDIRA SENSÖRLERİ ----------------
bool kontakKapali(int pin) { return digitalRead(pin) == LOW; }
bool suSeviyeAltinda(int pin) { return SU_ALTTA_KAPALI ? kontakKapali(pin) : !kontakKapali(pin); }
bool altDusuk() { return suSeviyeAltinda(ALT_PIN); }
bool ustDolu()  { return !suSeviyeAltinda(UST_PIN); }
bool depoBos()  { return DEPO_SENSORU_VAR && suSeviyeAltinda(DEPO_PIN); }

// ---------------- MOTOR VE POMPA ÇIKIŞLARI ----------------
void pompaAyarla(bool ac) {
  digitalWrite(POMPA_PIN, ac ? HIGH : LOW);
  if (ac && !pompaAcik) pompaT0 = millis();
  pompaAcik = ac;
}

void motorKapat() {
  digitalWrite(STEP_PIN, LOW);
  digitalWrite(EN_PIN, HIGH); // TMC2209 EN=HIGH -> motor bobinleri enerjisiz
}

void herSeyiDurdur(const String& neden) {
  pompaAyarla(false);
  manuelSu = false;
  motorKapat();
  mamaAktif = false;
  mamaDurum = neden;
  Serial.println("[ACIL DURDUR] " + neden);
}

// ---------------- TARTI (BLOKLAMAYAN DARA) ----------------
bool daraAl(int ornekSayisi) {
  long toplam = 0;
  for (int i = 0; i < ornekSayisi; i++) {
    if (!scale.wait_ready_timeout(800)) return false;
    toplam += scale.read();
  }
  scale.set_offset(toplam / ornekSayisi);
  return true;
}

// ---------------- MAMA KONTROLÜ ----------------
void adimAt(int n) {
  for (int i = 0; i < n; i++) {
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(STEP_US);
    digitalWrite(STEP_PIN, LOW);
    delayMicroseconds(STEP_US);
  }
}

void mamaAyarlariniKaydet() {
  nvs.begin("mama", false);
  nvs.putBool("oto", otoMod);
  nvs.putFloat("hedef", otoHedef);
  nvs.putFloat("esik", otoEsik);
  nvs.putFloat("cal", calFactor);
  nvs.end();
}

bool mamaBaslat(float hedefGram) {
  if (!hxVar) {
    mamaDurum = "HATA: HX711 tarti algilanmadi";
    return false;
  }
  if (mamaAktif) {
    mamaDurum = "Zaten mama dokuluyor";
    return false;
  }
  if (gram < KAP_YOK_G) {
    mamaDurum = "Kase yerinden cikarilmis!";
    return false;
  }
  if (hedefGram < 1.0f) hedefGram = 1.0f;
  if (hedefGram > KASE_KAPASITE_G) hedefGram = KASE_KAPASITE_G;

  if (gram >= hedefGram - 0.4f) {
    mamaDurum = "Kasede zaten " + String(gram, 1) + " g mama var";
    return false;
  }

  mamaHedef = hedefGram;
  mamaT0 = millis();
  mamaAktif = true;
  mamaHata = false;
  ustSay = 0;
  mamaDurum = "Dolduruluyor -> " + String(mamaHedef, 0) + " g";

  digitalWrite(DIR_PIN, MOTOR_TERS ? LOW : HIGH);
  digitalWrite(EN_PIN, LOW); // Sürücüyü aktif et
  Serial.println("[MAMA] " + mamaDurum);
  return true;
}

void mamaAdimKontrol() {
  if (!mamaAktif) return;

  adimAt(40); // Kısa darbe paketi: su sensörleri ve web sunucusu bloklanmaz

  if (scale.is_ready()) {
    float yeniGram = scale.get_units(1);
    if (yeniGram - gram < SICRAMA_G) {
      gram = yeniGram;
    } else {
      // Ani parazit sıçramasını yumuşat
      gram = (gram * 0.7f) + (yeniGram * 0.3f);
    }
    ustSay = (gram >= mamaHedef) ? (ustSay + 1) : 0;
  }

  if (gram < KAP_YOK_G) {
    motorKapat();
    mamaAktif = false;
    mamaHata = true;
    mamaDurum = "HATA: Kase kaldirildi, motor durdu";
    Serial.println("[MAMA] " + mamaDurum);
  } else if (ustSay >= DUR_OKUMA) {
    // Helezon sıkışmasını önlemek için çok kısa geri adım
    digitalWrite(DIR_PIN, MOTOR_TERS ? HIGH : LOW);
    adimAt(16);
    motorKapat();
    mamaAktif = false;
    mamaDurum = "Tamamlandi: " + String(max(0.0f, gram), 1) + " g";
    if (otoMod) sonOtoBitis = millis();
    Serial.println("[MAMA] " + mamaDurum);
  } else if (millis() - mamaT0 > MAMA_MAX_MS) {
    motorKapat();
    mamaAktif = false;
    mamaHata = true;
    mamaDurum = "HATA: Mama zaman asimi (hazne bos / helezon sikisti)";
    Serial.println("[MAMA] " + mamaDurum);
  }
}

void otomatikMamaKontrol() {
  if (!otoMod || mamaAktif || mamaHata || !hxVar) {
    esikAltT0 = 0;
    return;
  }
  if (gram < KAP_YOK_G || gram >= otoEsik) {
    esikAltT0 = 0;
    return;
  }
  if (sonOtoBitis && (millis() - sonOtoBitis < OTO_ARA_MS)) return;

  if (esikAltT0 == 0) {
    esikAltT0 = millis();
    return;
  }
  if (millis() - esikAltT0 >= OTO_BEKLE_MS) {
    esikAltT0 = 0;
    Serial.printf("[OTO MAMA] %.1f g < %.1f g -> %.0f g'a tamamlanacak\n", gram, otoEsik, otoHedef);
    mamaBaslat(otoHedef);
  }
}

// ---------------- SU POMPASI VE ŞAMANDIRA KONTROLÜ ----------------
void suKontrol() {
  bool alt = altDusuk();
  bool ust = ustDolu();
  bool bos = depoBos();

  if (ust && alt) {
    pompaAyarla(false);
    manuelSu = false;
    suDurum = "HATA: Samandira celiskisi (ALT+UST)";
    return;
  }
  if (bos) {
    pompaAyarla(false);
    manuelSu = false;
    suDurum = "DEPO BOS: Pompa koruma kilidinde";
    return;
  }

  if (manuelSu) {
    if (ust) {
      manuelSu = false;
      pompaAyarla(false);
      suDurum = "UST sinira ulasti (Dolu)";
      return;
    }
    if ((long)(millis() - manuelSuBitis) >= 0) {
      manuelSu = false;
      pompaAyarla(false);
      suDurum = "Manuel su doldurma tamamlandi";
      return;
    }
    pompaAyarla(true);
    suDurum = "UST sinira dolduruluyor...";
    return;
  }

  if (pompaHata) {
    pompaAyarla(false);
    suDurum = "HATA: Pompa zaman asimi (Sifirla'ya basin)";
    return;
  }
  if (pompaKapali) {
    pompaAyarla(false);
    suDurum = "Oto su kapali";
    return;
  }

  if (pompaAcik) {
    if (ust) {
      pompaAyarla(false);
      suDurum = "Dolu (UST seviye)";
    } else if (millis() - pompaT0 > POMPA_MAX_MS) {
      pompaAyarla(false);
      pompaHata = true;
      suDurum = "HATA: Pompa zaman asimi";
    } else {
      suDurum = "Otomatik su dolduruluyor...";
    }
  } else if (alt) {
    pompaAyarla(true);
    suDurum = "Su azaldi: Otomatik dolduruluyor";
  } else if (ust) {
    suDurum = "UST Dolu";
  } else {
    suDurum = "Normal";
  }
}

// ---------------- BME280 ORTAM SENSÖRÜ ----------------
void bmeOku() {
  if (!bmeVar || (millis() - sonBmeMs < 2500)) return;
  sonBmeMs = millis();
  sicaklik = bme.readTemperature();
  nem      = bme.readHumidity();
  basinc   = bme.readPressure() / 100.0f;
}

// ---------------- BULUT VE YEREL KOMUT YÜRÜTÜCÜ ----------------
String komutuUygula(const String& tamYol) {
  int q = tamYol.indexOf('?');
  String yol = (q >= 0) ? tamYol.substring(0, q) : tamYol;

  if (yol == "/ekle") {
    float ek = sorguParametresiAl(tamYol, "g").toFloat();
    if (ek <= 0) ek = 20.0f;
    float mevcut = max(0.0f, gram);
    float hedef = min(KASE_KAPASITE_G, mevcut + ek);
    mamaBaslat(hedef);
    return mamaDurum;
  }
  if (yol == "/doldur") {
    float h = sorguParametresiAl(tamYol, "g").toFloat();
    if (h <= 0) h = otoHedef;
    mamaBaslat(h);
    return mamaDurum;
  }
  if (yol == "/mod") {
    String m = sorguParametresiAl(tamYol, "m");
    otoMod = (m == "oto");
    esikAltT0 = 0;
    mamaAyarlariniKaydet();
    mamaDurum = otoMod ? "Otomatik mod aktif" : "Manuel mod aktif";
    return mamaDurum;
  }
  if (yol == "/ayar") {
    float h = sorguParametresiAl(tamYol, "hedef").toFloat();
    float e = sorguParametresiAl(tamYol, "esik").toFloat();
    if (h >= 2.0f && h <= KASE_KAPASITE_G && e >= 0.5f && e < h) {
      otoHedef = h;
      otoEsik  = e;
      otoMod   = true;
      esikAltT0 = 0;
      mamaAyarlariniKaydet();
      mamaDurum = "Oto ayar kaydedildi (" + String(otoEsik, 1) + "g -> " + String(otoHedef, 0) + "g)";
    }
    return mamaDurum;
  }
  if (yol == "/dara") {
    if (!mamaAktif) {
      hxVar = daraAl(10);
      if (hxVar) {
        gram = 0.0f;
        mamaDurum = "Dara alindi (0.0 g)";
      } else {
        mamaDurum = "HATA: HX711 dara alinamadi";
      }
    }
    return mamaDurum;
  }
  if (yol == "/mamadur") {
    motorKapat();
    mamaAktif = false;
    mamaHata = true;
    mamaDurum = "Mama motoru durduruldu";
    return mamaDurum;
  }
  if (yol == "/pompa") {
    String mod = sorguParametresiAl(tamYol, "mod");
    pompaKapali = (mod == "kapat");
    if (pompaKapali) pompaAyarla(false);
    suDurum = pompaKapali ? "Oto su kapali" : "Oto su aktif";
    return suDurum;
  }
  if (yol == "/sudoldur") {
    if (!depoBos() && !ustDolu()) {
      manuelSu = true;
      manuelSuBitis = millis() + POMPA_MAX_MS;
      suDurum = "UST sinira dolduruluyor...";
    }
    return suDurum;
  }
  if (yol == "/sudur") {
    manuelSu = false;
    pompaAyarla(false);
    suDurum = "Su pompasi durduruldu";
    return suDurum;
  }
  if (yol == "/sifirla") {
    mamaHata = false;
    pompaHata = false;
    esikAltT0 = 0;
    if (!mamaAktif) mamaDurum = "Hazir";
    return "Hatalar sifirlandi";
  }
  if (yol == "/durdur") {
    herSeyiDurdur("ACIL DURDURULDU");
    pompaKapali = true;
    otoMod = false;
    return "Tum motor ve pompa durduruldu";
  }
  return "Bilinmeyen komut: " + yol;
}

// ---------------- TELEMETRİ JSON ÜRETİCİ ----------------
String telemetriJsonUret() {
  float gosterGram = (gram < 0.0f && gram > -1.5f) ? 0.0f : gram;
  String ssidStr = (WiFi.status() == WL_CONNECTED) ? WiFi.SSID() : kayitliSsid;
  String ipStr   = (WiFi.status() == WL_CONNECTED) ? WiFi.localIP().toString() : "";

  String j = "{";
  j += "\"gram\":" + String(gosterGram, 1);
  j += ",\"hedef\":" + String(mamaHedef, 0);
  j += ",\"mama\":\"" + jsonKacis(mamaDurum) + "\"";
  j += ",\"mamaAktif\":" + String(mamaAktif ? "true" : "false");
  j += ",\"oto\":" + String(otoMod ? "true" : "false");
  j += ",\"otoHedef\":" + String(otoHedef, 0);
  j += ",\"esik\":" + String(otoEsik, 1);
  j += ",\"mamaHata\":" + String(mamaHata ? "true" : "false");
  j += ",\"tarti\":" + String(hxVar ? "true" : "false");
  j += ",\"pompa\":" + String(pompaAcik ? "true" : "false");
  j += ",\"pompaOto\":" + String(!pompaKapali ? "true" : "false");
  j += ",\"manuelSu\":" + String(manuelSu ? "true" : "false");
  j += ",\"su\":\"" + jsonKacis(suDurum) + "\"";
  j += ",\"alt\":" + String(altDusuk() ? "true" : "false");
  j += ",\"ust\":" + String(ustDolu() ? "true" : "false");
  j += ",\"depoBos\":" + String(depoBos() ? "true" : "false");
  j += ",\"sicaklik\":" + jsonSayi(sicaklik, 1);
  j += ",\"nem\":" + jsonSayi(nem, 0);
  j += ",\"basinc\":" + jsonSayi(basinc, 1);
  j += ",\"wifiSsid\":\"" + jsonKacis(ssidStr) + "\"";
  j += ",\"ip\":\"" + ipStr + "\"";
  j += "}";
  return j;
}

// Buluttan dönen {"ok":true,"komutlar":["/ekle?g=20","/dara"]} dizisini ayrıştırır
void bulutKomutlariniCozumle(const String& yanit) {
  int kPos = yanit.indexOf("\"komutlar\"");
  if (kPos < 0) return;
  int ac = yanit.indexOf('[', kPos);
  int kapa = yanit.indexOf(']', ac);
  if (ac < 0 || kapa < 0 || kapa <= ac + 1) return;

  int p = ac + 1;
  while (p < kapa) {
    int q1 = yanit.indexOf('"', p);
    if (q1 < 0 || q1 >= kapa) break;
    int q2 = yanit.indexOf('"', q1 + 1);
    if (q2 < 0 || q2 > kapa) break;
    String cmd = yanit.substring(q1 + 1, q2);
    if (cmd.length() > 0) {
      Serial.println("[BULUT KOMUT] " + cmd);
      kuyrugaKomutEkle(cmd);
    }
    p = q2 + 1;
  }
}

// ---------------- CORE 0: BULUT TELEMETRİ GÖREVİ ----------------
void bulutTelemetriGorevi(void* pv) {
  WiFiClientSecure httpsClient;
  httpsClient.setInsecure(); // Render / HuggingFace SSL sertifikalarıyla kesintisiz çalışır
  WiFiClient httpClient;

  for (;;) {
    if (WiFi.status() == WL_CONNECTED && bulutUrl.length() > 6 && !yeniKurulumBekliyor) {
      String hedefEndpoint = bulutUrl + "/api/cihaz/telemetri";
      String payload = telemetriJsonUret();

      HTTPClient http;
      http.setTimeout(4500);
      http.setReuse(true);

      bool basladi = false;
      if (hedefEndpoint.startsWith("https://")) {
        basladi = http.begin(httpsClient, hedefEndpoint);
      } else {
        basladi = http.begin(httpClient, hedefEndpoint);
      }

      if (basladi) {
        http.addHeader("Content-Type", "application/json");
        http.addHeader("X-Cihaz-Anahtari", CIHAZ_ANAHTARI);
        int kod = http.POST(payload);
        if (kod == 200) {
          String yanit = http.getString();
          bulutKomutlariniCozumle(yanit);
        }
        http.end();
      }
    }
    vTaskDelay(pdMS_TO_TICKS(1100)); // ~1.1 saniyede bir bulut senkronizasyonu
  }
}

// ---------------- WI-FI KURULUM AP VE AĞ YÖNETİMİ ----------------
void kurulumApBaslat() {
  if (kurulumApAcik) return;
  WiFi.mode(WIFI_AP_STA);
  WiFi.softAP(KURULUM_AP_SSID, KURULUM_AP_SIFRE);
  kurulumApAcik = true;
  Serial.println("====================================================");
  Serial.println("[KURULUM AP AKTIF] Wi-Fi Agi: " + String(KURULUM_AP_SSID));
  Serial.println("[KURULUM AP SIFRE] " + String(KURULUM_AP_SIFRE));
  Serial.print("[KURULUM ADRESI]   http://");
  Serial.println(WiFi.softAPIP());
  Serial.println("====================================================");
}

void agAyarlariniSifirla() {
  Serial.println("[WIFI] Kayitli ag ve bulut ayarlari sifirlaniyor...");
  nvs.begin("ag", false);
  nvs.clear();
  nvs.end();
  delay(300);
  ESP.restart();
}

void wifiBaslat() {
  nvs.begin("ag", true);
  kayitliSsid  = nvs.getString("ssid", VARSAYILAN_WIFI_SSID);
  kayitliSifre = nvs.getString("pass", VARSAYILAN_WIFI_SIFRE);
  bulutUrl     = urlTemizle(nvs.getString("cloud", VARSAYILAN_BULUT_URL));
  nvs.end();

  if (kayitliSsid.length() == 0) {
    kurulumApBaslat();
    return;
  }

  WiFi.mode(WIFI_STA);
  WiFi.setHostname(MDNS_ADRES_ADI);
  WiFi.begin(kayitliSsid.c_str(), kayitliSifre.c_str());
  Serial.print("[WIFI] Ev agina baglaniliyor (" + kayitliSsid + ")");

  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - t0 < 15000)) {
    delay(350);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    wifiBagliydi = true;
    MDNS.begin(MDNS_ADRES_ADI);
    MDNS.addService("http", "tcp", 80);
    Serial.print("[WIFI] Baglandi! Yerel IP: ");
    Serial.println(WiFi.localIP());
    Serial.println("[BULUT] Hedef Sunucu: " + bulutUrl);
  } else {
    Serial.println("[WIFI] Ev agina ulasilamadi! Yedek Kurulum AP aciliyor...");
    kurulumApBaslat();
  }
}

void wifiVeBootKontrol() {
  // BOOT tuşuna 2.5 saniye basılı tutulursa Wi-Fi hafızasını sıfırla
  if (digitalRead(BOOT_PIN) == LOW) {
    if (bootBasiliT0 == 0) bootBasiliT0 = millis();
    else if (millis() - bootBasiliT0 > 2500) {
      agAyarlariniSifirla();
    }
  } else {
    bootBasiliT0 = 0;
  }

  // Yeni kurulum kaydedildiyse: ESP32-CAM ayarları çekene (veya 7 sn dolana) kadar AP'yi açık tut, sonra yeniden başlat
  if (yeniKurulumBekliyor) {
    if ((kameraKurulumAldi && millis() - kurulumKayitT0 > 1200) || (millis() - kurulumKayitT0 > 7500)) {
      Serial.println("[KURULUM] Ayarlar tamamlandi, ev Wi-Fi agina gecis icin yeniden baslatiliyor...");
      delay(200);
      ESP.restart();
    }
    return;
  }

  if (kayitliSsid.length() == 0) return;

  if (WiFi.status() == WL_CONNECTED) {
    if (!wifiBagliydi) {
      wifiBagliydi = true;
      MDNS.end();
      MDNS.begin(MDNS_ADRES_ADI);
      Serial.print("[WIFI] Yeniden baglandi: ");
      Serial.println(WiFi.localIP());
    }
    return;
  }

  wifiBagliydi = false;
  if (!mamaAktif && (millis() - sonWifiDenemeMs > 15000)) {
    sonWifiDenemeMs = millis();
    WiFi.begin(kayitliSsid.c_str(), kayitliSifre.c_str());
  }
}

// ---------------- YEREL VE KURULUM HTTP UÇ NOKTALARI ----------------
void webRotalariniTanimla() {
  server.onNotFound([]() {
    if (server.method() == HTTP_OPTIONS) {
      corsBasliklariEkle();
      server.send(204);
      return;
    }
    corsBasliklariEkle();
    server.send(404, "text/plain", "Bulunamadi");
  });

  // 1) Uygulama Kurulum Sekmesi: 192.168.4.1/wifitara
  server.on("/wifitara", HTTP_GET, []() {
    corsBasliklariEkle();
    int n = WiFi.scanNetworks(false, false);
    String j = "[";
    bool ilk = true;
    for (int i = 0; i < n; i++) {
      String s = WiFi.SSID(i);
      if (s.length() == 0 || s == KURULUM_AP_SSID) continue;
      if (!ilk) j += ",";
      j += "{\"ssid\":\"" + jsonKacis(s) + "\",\"rssi\":" + String(WiFi.RSSI(i)) + "}";
      ilk = false;
    }
    j += "]";
    WiFi.scanDelete();
    server.send(200, "application/json", j);
  });

  // 2) Uygulama Kurulum Sekmesi: 192.168.4.1/wifi?ssid=...&pass=...&cloud=...
  server.on("/wifi", HTTP_GET, []() {
    corsBasliklariEkle();
    String s = server.arg("ssid");
    String p = server.arg("pass");
    String c = urlTemizle(server.arg("cloud"));
    s.trim();

    if (s.length() == 0 || c.length() == 0) {
      server.send(400, "application/json", "{\"ok\":false,\"mesaj\":\"ssid ve cloud gerekli\"}");
      return;
    }

    kayitliSsid  = s;
    kayitliSifre = p;
    bulutUrl     = c;

    nvs.begin("ag", false);
    nvs.putString("ssid", kayitliSsid);
    nvs.putString("pass", kayitliSifre);
    nvs.putString("cloud", bulutUrl);
    nvs.end();

    kameraKurulumAldi   = false;
    yeniKurulumBekliyor = true;
    kurulumKayitT0      = millis();

    String html = "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                  "<body style='background:#0b1120;color:#34d399;font-family:sans-serif;padding:24px;text-align:center'>"
                  "<h2>ok: true — Eşleştirme Başarılı!</h2>"
                  "<p style='color:#e2e8f0'>Ana ESP32 ve ESP32-CAM ev Wi-Fi ağınıza (<b>" + s + "</b>) ve Bulut Sunucusuna bağlanıyor.</p>"
                  "<p style='color:#94a3b8;font-size:13px'>Bu sekmeyi kapatıp telefonunuzu normal internetinize alabilirsiniz.</p></body>";
    server.send(200, "text/html", html);
  });

  // 3) ESP32-CAM Otomatik Eşleşme Uç Noktası: 192.168.4.1/kurulum-bilgi
  server.on("/kurulum-bilgi", HTTP_GET, []() {
    corsBasliklariEkle();
    bool hazir = (kayitliSsid.length() > 0 && bulutUrl.length() > 0);
    if (hazir && server.arg("ack") == "1") {
      kameraKurulumAldi = true;
      Serial.println("[KURULUM] ESP32-CAM ag ve bulut ayarlarini teslim aldi!");
    }
    String j = "{";
    j += "\"hazir\":" + String(hazir ? "true" : "false");
    j += ",\"ssid\":\"" + jsonKacis(kayitliSsid) + "\"";
    j += ",\"pass\":\"" + jsonKacis(kayitliSifre) + "\"";
    j += ",\"cloud\":\"" + jsonKacis(bulutUrl) + "\"";
    j += ",\"key\":\"" + String(CIHAZ_ANAHTARI) + "\"";
    j += "}";
    server.send(200, "application/json", j);
  });

  // 4) Wi-Fi Sıfırlama: 192.168.4.1/wifisifirla
  server.on("/wifisifirla", HTTP_GET, []() {
    corsBasliklariEkle();
    server.send(200, "application/json", "{\"ok\":true,\"mesaj\":\"Wi-Fi sifirlaniyor\"}");
    delay(250);
    agAyarlariniSifirla();
  });

  // 5) Yerel Durum ve Doğrudan Kontrol Rotaları (LAN yedek erişim için)
  server.on("/durum", HTTP_GET, []() {
    corsBasliklariEkle();
    server.send(200, "application/json", telemetriJsonUret());
  });

  const char* yerelKomutlar[] = {
    "/ekle", "/doldur", "/mod", "/ayar", "/dara",
    "/mamadur", "/pompa", "/sudoldur", "/sudur", "/sifirla", "/durdur"
  };
  for (size_t i = 0; i < sizeof(yerelKomutlar) / sizeof(yerelKomutlar[0]); i++) {
    const char* rota = yerelKomutlar[i];
    server.on(rota, HTTP_GET, [rota]() {
      corsBasliklariEkle();
      String tam = String(rota);
      if (server.args() > 0) {
        tam += "?";
        for (int a = 0; a < server.args(); a++) {
          if (a > 0) tam += "&";
          tam += server.argName(a) + "=" + server.arg(a);
        }
      }
      String sonuc = komutuUygula(tam);
      server.send(200, "text/plain", sonuc);
    });
  }

  // Kalibrasyon katsayısını ağ üzerinden güncelleme (/cal?f=429.5)
  server.on("/cal", HTTP_GET, []() {
    corsBasliklariEkle();
    if (server.hasArg("f") && server.arg("f").toFloat() != 0.0f) {
      calFactor = server.arg("f").toFloat();
      scale.set_scale(calFactor);
      mamaAyarlariniKaydet();
    }
    server.send(200, "text/plain", "CAL_FACTOR=" + String(calFactor, 2));
  });
}

// ---------------- KURULUM (SETUP) ----------------
void setup() {
  // Güvenli başlangıç: pompa kapalı, step sürücü devre dışı
  pinMode(POMPA_PIN, OUTPUT);
  digitalWrite(POMPA_PIN, LOW);
  pinMode(EN_PIN, OUTPUT);
  digitalWrite(EN_PIN, HIGH);
  pinMode(STEP_PIN, OUTPUT);
  digitalWrite(STEP_PIN, LOW);
  pinMode(DIR_PIN, OUTPUT);
  digitalWrite(DIR_PIN, HIGH);

  pinMode(ALT_PIN, INPUT_PULLUP);
  pinMode(UST_PIN, INPUT_PULLUP);
  pinMode(DEPO_PIN, INPUT_PULLUP);
  pinMode(BOOT_PIN, INPUT_PULLUP);

  Serial.begin(115200);
  Serial.println("\n[SISTEM] Akilli Kedi Evi v10 — Ana ESP32 Baslatiliyor...");

  // Kayıtlı mama & kalibrasyon ayarlarını yükle
  nvs.begin("mama", true);
  otoMod    = nvs.getBool("oto", true);
  otoHedef  = nvs.getFloat("hedef", OTO_HEDEF_VARS);
  otoEsik   = nvs.getFloat("esik", OTO_ESIK_VARS);
  calFactor = nvs.getFloat("cal", CAL_FACTOR_VARS);
  nvs.end();

  // HX711 Tartı Başlatma
  scale.begin(HX_DT_PIN, HX_SCK_PIN);
  pinMode(HX_DT_PIN, INPUT_PULLUP);
  scale.set_scale(calFactor);
  hxVar = daraAl(10);
  if (hxVar) {
    gram = 0.0f;
    mamaDurum = "Hazir";
    Serial.printf("[HX711] Tarti hazir (CAL_FACTOR=%.2f)\n", calFactor);
  } else {
    mamaDurum = "HATA: HX711 tarti bagli degil";
    Serial.println("[HX711] UYARI: HX711 yanit vermiyor (DT=32, SCK=33)");
  }

  // BME280 Ortam Sensörü Başlatma (0x76 ve 0x77 otomatik dener)
  Wire.begin(SDA_PIN, SCL_PIN);
  bmeVar = bme.begin(0x76) || bme.begin(0x77);
  Serial.println(bmeVar ? "[BME280] Ortam sensoru aktif" : "[BME280] Sensor bulunamadi");

  // Wi-Fi ve Web Sunucusu
  wifiBaslat();
  webRotalariniTanimla();
  server.begin();

  // Bulut HTTPS haberleşmesini Core 0 üzerinde bağımsız görev olarak başlat
  xTaskCreatePinnedToCore(bulutTelemetriGorevi, "bulut_task", 8192, NULL, 1, NULL, 0);
}

// ---------------- ANA DÖNGÜ (CORE 1 — KESİNTİSİZ GERÇEK ZAMANLI KONTROL) ----------------
void loop() {
  server.handleClient();

  // Buluttan gelen komutları işle
  String bulutKomutu;
  while (kuyruktanKomutAl(bulutKomutu)) {
    komutuUygula(bulutKomutu);
  }

  // Motor adımları ve tartı takibi
  mamaAdimKontrol();
  if (!mamaAktif && (millis() - sonTartimMs > 300) && scale.is_ready()) {
    sonTartimMs = millis();
    hxVar = true;
    gram = scale.get_units(1);
  }

  otomatikMamaKontrol();
  suKontrol();
  bmeOku();
  wifiVeBootKontrol();
}
