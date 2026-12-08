// ============================================================================
//  AKILLI KEDİ EVİ v10 — BULUT AI KAMERA KARTI (AI Thinker ESP32-CAM OV2640)
// ============================================================================
//  Görevler:
//    1. Kablosuz Otomatik Eşleşme: Ana ESP32 ile arasında ekstra sinyal kablosu
//       gerekmez! İlk kurulumda "AkilliKulube-Kurulum" (Şifre: 12345678) ağına
//       otomatik bağlanıp Ev Wi-Fi ve Bulut Sunucu adresini Ana ESP32'den teslim alır
//       ve kalıcı hafızasına (NVS Flash) kaydeder.
//    2. Bulut Canlı Görüntü & YOLOv8 AI Akışı: Ev Wi-Fi ağı üzerinden bulut sunucusuna
//       (POST /api/cihaz/kare) HTTPS Keep-Alive ile kesintisiz JPEG kareleri gönderir.
//       Bulut sunucusu özel eğitilmiş YOLOv8 modeliyle kediyi tespit edip yeşil çerçeve
//       çizer ve kullanıcı uygulamasına anlık bildirim gönderir.
//    3. Yerel MJPEG Yayını: Aynı ağda http://kedikamera.local/ ve :81/stream üzerinden
//       yerel izleme sunucusu da çalıştırır.
//
//  Arduino IDE Kurulumu:
//    - Kart         : "AI Thinker ESP32-CAM" (esp32 by Espressif Systems)
//    - PSRAM        : "Enabled"
//    - Partition    : "Huge APP (3MB No OTA/1MB SPIFFS)"
//    - Ek Kütüphane : Gerekmez (tüm kütüphaneler ESP32 çekirdeğiyle hazır gelir)
//    - Yükleme      : ESP32-CAM-MB USB aparatı ile yüklenir; çalışırken 5V ve GND
//                     pinlerinden 5.0V regülatör hattıyla beslenir.
//    - Wi-Fi Sıfırla: İsteğe bağlı olarak GPIO 12 pinini 2.5 sn GND'ye değdirerek veya
//                     http://kedikamera.local/wifisifirla adresinden sıfırlanabilir.
// ============================================================================

#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>
#include <WiFiClient.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ESPmDNS.h>
#include <Preferences.h>

// ---------------- İSTEĞE BAĞLI VARSAYILAN AĞ / BULUT BİLGİLERİ ----------------
// Boş bırakırsanız Ana ESP32'nin "AkilliKulube-Kurulum" ağından otomatik alır!
#define VARSAYILAN_WIFI_SSID   ""
#define VARSAYILAN_WIFI_SIFRE  ""
#define VARSAYILAN_BULUT_URL   ""               // Örn: "https://kullanici-kedi-evi.hf.space"
#define VARSAYILAN_ANAHTAR     "akillikulube2026"

#define KURULUM_AP_SSID        "AkilliKulube-Kurulum"
#define KURULUM_AP_SIFRE       "12345678"
#define KURULUM_BILGI_URL      "http://192.168.4.1/kurulum-bilgi"
#define KAMERA_MDNS_ADI        "kedikamera"

// ---------------- AI THINKER ESP32-CAM (OV2640) PIN TANIMLARI ----------------
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

#define FLAS_LED_PIN       4   // Beyaz flaş LED (uygulamadan uzaktan açılıp kapatılabilir)
#define SIFIRLAMA_PIN     12   // İsteğe bağlı: 2.5 sn GND'ye çekilirse Wi-Fi hafızasını sıfırlar

Preferences nvs;
String kayitliSsid   = "";
String kayitliSifre  = "";
String bulutUrl      = "";
String cihazAnahtari = VARSAYILAN_ANAHTAR;
bool   flasAcik      = false;
bool   yerelFlasBildir = false;

httpd_handle_t sayfaSunucu = NULL;
httpd_handle_t yayinSunucu = NULL;
unsigned long sifirlaBasiliT0 = 0;

void flasAyarla(bool ac) {
  if (flasAcik == ac) return;
  flasAcik = ac;
  digitalWrite(FLAS_LED_PIN, flasAcik ? HIGH : LOW);
  Serial.println(flasAcik ? "[FLAS] Kamera flasi ACILDI" : "[FLAS] Kamera flasi KAPATILDI");
}

// ---------------- BASİT JSON ALAN OKUYUCU ----------------
String jsonDegerOku(const String& json, const String& alan) {
  String aranan = "\"" + alan + "\"";
  int p = json.indexOf(aranan);
  if (p < 0) return "";
  int ikiNokta = json.indexOf(':', p + aranan.length());
  if (ikiNokta < 0) return "";

  int i = ikiNokta + 1;
  while (i < (int)json.length() && (json[i] == ' ' || json[i] == '\t')) i++;
  if (i >= (int)json.length()) return "";

  if (json[i] == '"') {
    String sonuc = "";
    i++;
    while (i < (int)json.length()) {
      if (json[i] == '\\' && i + 1 < (int)json.length()) {
        i++;
        sonuc += json[i];
      } else if (json[i] == '"') {
        break;
      } else {
        sonuc += json[i];
      }
      i++;
    }
    return sonuc;
  }

  int son = i;
  while (son < (int)json.length() && json[son] != ',' && json[son] != '}' && json[son] != ' ') son++;
  return json.substring(i, son);
}

String urlTemizle(String u) {
  u.trim();
  while (u.endsWith("/")) u.remove(u.length() - 1);
  return u;
}

void agAyarlariniSifirla() {
  Serial.println("[ESP32-CAM] Wi-Fi ve Bulut hafizasi sifirlaniyor...");
  nvs.begin("ag", false);
  nvs.clear();
  nvs.end();
  delay(250);
  ESP.restart();
}

// ---------------- KAMERA DONANIM BAŞLATMA ----------------
bool kameraBaslat() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer   = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk     = XCLK_GPIO_NUM;
  c.pin_pclk     = PCLK_GPIO_NUM;
  c.pin_vsync    = VSYNC_GPIO_NUM;
  c.pin_href     = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM;
  c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn     = PWDN_GPIO_NUM;
  c.pin_reset    = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.grab_mode    = CAMERA_GRAB_LATEST;

  if (psramFound()) {
    // 480x320 (HVGA): Uygulama kamera kutusu ve 416x416 YOLOv8 modeliyle birebir uyumlu, yüksek FPS
    c.frame_size   = FRAMESIZE_HVGA;
    c.jpeg_quality = 12;
    c.fb_count     = 2;
    c.fb_location  = CAMERA_FB_IN_PSRAM;
  } else {
    c.frame_size   = FRAMESIZE_QVGA;
    c.jpeg_quality = 14;
    c.fb_count     = 1;
    c.fb_location  = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("[KAMERA HATA] Baslatilamadi: 0x%x\n", err);
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_brightness(s, 0);
    s->set_contrast(s, 0);
    s->set_saturation(s, 0);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_gain_ctrl(s, 1);
  }
  return true;
}

// ---------------- YEREL MJPEG VE YÖNETİM SUNUCUSU ----------------
#define PART_BOUNDARY "123456789000000000000987654321"
static const char* STREAM_TIPI  = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* STREAM_SINIR = "\r\n--" PART_BOUNDARY "\r\n";
static const char* STREAM_PARCA = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static esp_err_t yayinHandler(httpd_req_t* req) {
  char baslik[64];
  esp_err_t res = httpd_resp_set_type(req, STREAM_TIPI);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  while (true) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) { res = ESP_FAIL; break; }
    size_t n = snprintf(baslik, sizeof(baslik), STREAM_PARCA, (unsigned)fb->len);
    res = httpd_resp_send_chunk(req, STREAM_SINIR, strlen(STREAM_SINIR));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, baslik, n);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    if (res != ESP_OK) break;
  }
  return res;
}

static esp_err_t kareHandler(httpd_req_t* req) {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) { httpd_resp_send_500(req); return ESP_FAIL; }
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  esp_err_t res = httpd_resp_send(req, (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  return res;
}

static esp_err_t sifirlaHandler(httpd_req_t* req) {
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_sendstr(req, "{\"ok\":true,\"mesaj\":\"ESP32-CAM Wi-Fi sifirlaniyor\"}");
  delay(200);
  agAyarlariniSifirla();
  return ESP_OK;
}

static esp_err_t flasHandler(httpd_req_t* req) {
  char sorgu[32] = {0};
  bool yeni = !flasAcik;
  if (httpd_req_get_url_query_str(req, sorgu, sizeof(sorgu)) == ESP_OK) {
    char deger[8] = {0};
    if (httpd_query_key_value(sorgu, "ac", deger, sizeof(deger)) == ESP_OK) {
      yeni = (strcmp(deger, "0") != 0);
    }
  }
  flasAyarla(yeni);
  yerelFlasBildir = true;
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_sendstr(req, flasAcik ? "{\"ok\":true,\"flas\":true}" : "{\"ok\":true,\"flas\":false}");
  return ESP_OK;
}

static esp_err_t durumHandler(httpd_req_t* req) {
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_sendstr(req, flasAcik ? "{\"ok\":true,\"flas\":true}" : "{\"ok\":true,\"flas\":false}");
  return ESP_OK;
}

static esp_err_t sayfaHandler(httpd_req_t* req) {
  static const char html[] =
    "<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<title>ESP32-CAM Kedi Kamerasi</title>"
    "<body style='margin:0;background:#0b1120;color:#e2e8f0;font-family:sans-serif;text-align:center;padding:16px'>"
    "<h3>Akilli Kedi Evi — ESP32-CAM</h3>"
    "<img id='v' style='width:100%;max-width:520px;border-radius:14px;border:1px solid #2a3950;display:block;margin:0 auto 12px'/>"
    "<button id='fb' onclick='flas()' style='padding:12px 22px;border-radius:12px;border:1px solid #2a3950;background:#1e293b;color:#f8fafc;font-weight:800;font-size:14px;cursor:pointer'>Kamera Flasi: KAPALI</button>"
    "<script>"
    "document.getElementById('v').src='http://'+location.hostname+':81/stream';"
    "function ciz(a){var b=document.getElementById('fb');b.style.background=a?'#f59e0b':'#1e293b';b.style.color=a?'#111':'#f8fafc';b.textContent=a?'Kamera Flasi: ACIK (Kapat)':'Kamera Flasi: KAPALI (Ac)';}"
    "function flas(){fetch('/flas').then(r=>r.json()).then(j=>ciz(j.flas));}"
    "setInterval(()=>fetch('/durum').then(r=>r.json()).then(j=>ciz(j.flas)).catch(()=>{}),1500);"
    "</script></body>";
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, html, strlen(html));
}

void yerelSunuculariBaslat() {
  if (sayfaSunucu != NULL) return;

  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = 80;
  httpd_uri_t uKok     = { "/",            HTTP_GET, sayfaHandler,   NULL };
  httpd_uri_t uKare    = { "/capture",     HTTP_GET, kareHandler,    NULL };
  httpd_uri_t uFlas    = { "/flas",        HTTP_GET, flasHandler,    NULL };
  httpd_uri_t uDurum   = { "/durum",       HTTP_GET, durumHandler,   NULL };
  httpd_uri_t uSifirla = { "/wifisifirla", HTTP_GET, sifirlaHandler, NULL };
  if (httpd_start(&sayfaSunucu, &cfg) == ESP_OK) {
    httpd_register_uri_handler(sayfaSunucu, &uKok);
    httpd_register_uri_handler(sayfaSunucu, &uKare);
    httpd_register_uri_handler(sayfaSunucu, &uFlas);
    httpd_register_uri_handler(sayfaSunucu, &uDurum);
    httpd_register_uri_handler(sayfaSunucu, &uSifirla);
  }

  cfg.server_port = 81;
  cfg.ctrl_port  += 1;
  httpd_uri_t uYayin = { "/stream", HTTP_GET, yayinHandler, NULL };
  if (httpd_start(&yayinSunucu, &cfg) == ESP_OK) {
    httpd_register_uri_handler(yayinSunucu, &uYayin);
  }
}

// ---------------- ANA ESP32 KURULUM AP'SİNDEN OTOMATİK EŞLEŞME ----------------
bool kurulumAgindanAyarlariAl() {
  Serial.println("[KURULUM] Ana ESP32 Kurulum AP araniyor (" + String(KURULUM_AP_SSID) + ")...");
  WiFi.disconnect(true);
  delay(150);
  WiFi.mode(WIFI_STA);
  WiFi.begin(KURULUM_AP_SSID, KURULUM_AP_SIFRE);

  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - t0 < 12000)) {
    delay(350);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[KURULUM] Kurulum AP su an acik degil.");
    return false;
  }

  Serial.println("[KURULUM] Ana ESP32'ye baglandi! Telefondan Wi-Fi + Bulut eslestirmesi bekleniyor...");
  unsigned long bekleT0 = millis();
  while (WiFi.status() == WL_CONNECTED && (millis() - bekleT0 < 180000UL)) {
    WiFiClient client;
    HTTPClient http;
    http.setTimeout(2500);
    if (http.begin(client, KURULUM_BILGI_URL)) {
      int kod = http.GET();
      if (kod == 200) {
        String body = http.getString();
        http.end();

        if (jsonDegerOku(body, "hazir") == "true") {
          String s = jsonDegerOku(body, "ssid");
          String p = jsonDegerOku(body, "pass");
          String c = urlTemizle(jsonDegerOku(body, "cloud"));
          String k = jsonDegerOku(body, "key");

          if (s.length() > 0 && c.length() > 0) {
            // Ana ESP32'ye ayarları teslim aldığımızı bildir (ack=1)
            HTTPClient ackHttp;
            if (ackHttp.begin(client, String(KURULUM_BILGI_URL) + "?ack=1")) {
              ackHttp.GET();
              ackHttp.end();
            }

            kayitliSsid   = s;
            kayitliSifre  = p;
            bulutUrl      = c;
            if (k.length() > 0) cihazAnahtari = k;

            nvs.begin("ag", false);
            nvs.putString("ssid",  kayitliSsid);
            nvs.putString("pass",  kayitliSifre);
            nvs.putString("cloud", bulutUrl);
            nvs.putString("key",   cihazAnahtari);
            nvs.end();

            Serial.println("[KURULUM] Basarili! Ev Wi-Fi (" + kayitliSsid + ") ve Bulut (" + bulutUrl + ") kaydedildi.");
            WiFi.disconnect(true);
            delay(300);
            return true;
          }
        }
      } else {
        http.end();
      }
    }
    delay(1200);
  }
  return false;
}

bool evWifiBaglan() {
  if (kayitliSsid.length() == 0 || bulutUrl.length() == 0) return false;

  WiFi.mode(WIFI_STA);
  WiFi.setHostname(KAMERA_MDNS_ADI);
  WiFi.setSleep(false); // Canlı görüntü gecikmesini en aza indirir
  WiFi.begin(kayitliSsid.c_str(), kayitliSifre.c_str());

  Serial.print("[WIFI] Ev agina baglaniliyor (" + kayitliSsid + ")");
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - t0 < 16000)) {
    delay(350);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    MDNS.end();
    MDNS.begin(KAMERA_MDNS_ADI);
    MDNS.addService("http", "tcp", 80);
    yerelSunuculariBaslat();
    Serial.print("[WIFI] Baglandi! Kamera IP: ");
    Serial.println(WiFi.localIP());
    Serial.println("[BULUT] Canli yayin hedefi: " + bulutUrl + "/api/cihaz/kare");
    return true;
  }
  return false;
}

// ---------------- BULUTA CANLI JPEG KARESİ GÖNDERİMİ ----------------
WiFiClientSecure httpsClient;
WiFiClient httpClient;
HTTPClient bulutHttp;
String aktifEndpoint = "";

void bulutaKareGonder() {
  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    delay(40);
    return;
  }

  if (fb->len < 400 || fb->buf[0] != 0xFF || fb->buf[1] != 0xD8) {
    esp_camera_fb_return(fb);
    return;
  }

  String hedef = bulutUrl + "/api/cihaz/kare";
  if (aktifEndpoint != hedef) {
    bulutHttp.end();
    bulutHttp.setTimeout(4500);
    bulutHttp.setReuse(true); // Keep-Alive: yüksek FPS için bağlantıyı açık tutar
    aktifEndpoint = hedef;
  }

  bool hazir = false;
  if (hedef.startsWith("https://")) {
    hazir = bulutHttp.begin(httpsClient, hedef);
  } else {
    hazir = bulutHttp.begin(httpClient, hedef);
  }

  if (hazir) {
    bulutHttp.addHeader("Content-Type", "image/jpeg");
    bulutHttp.addHeader("X-Cihaz-Anahtari", cihazAnahtari);
    bulutHttp.addHeader("X-Kamera-IP", WiFi.localIP().toString());
    bool yerelGonderildi = yerelFlasBildir;
    if (yerelGonderildi) {
      bulutHttp.addHeader("X-Kamera-Flas-Yerel", flasAcik ? "1" : "0");
      yerelFlasBildir = false;
    }
    int kod = bulutHttp.POST(fb->buf, fb->len);
    if (kod == 200) {
      String yanit = bulutHttp.getString();
      if (!yerelGonderildi) {
        String bulutFlas = jsonDegerOku(yanit, "flas");
        if (bulutFlas == "true") flasAyarla(true);
        else if (bulutFlas == "false") flasAyarla(false);
      }
    } else if (kod <= 0) {
      bulutHttp.end();
      aktifEndpoint = "";
    }
  }

  esp_camera_fb_return(fb);
}

// ---------------- KURULUM (SETUP) ----------------
void setup() {
  // Flaş LED'i hemen kapat
  pinMode(FLAS_LED_PIN, OUTPUT);
  digitalWrite(FLAS_LED_PIN, LOW);
  pinMode(SIFIRLAMA_PIN, INPUT_PULLUP);

  Serial.begin(115200);
  Serial.println("\n[SISTEM] Akilli Kedi Evi v10 — ESP32-CAM Baslatiliyor...");

  if (!kameraBaslat()) {
    delay(3000);
    ESP.restart();
  }

  httpsClient.setInsecure(); // Render / HuggingFace SSL sertifikaları için

  nvs.begin("ag", true);
  kayitliSsid   = nvs.getString("ssid",  VARSAYILAN_WIFI_SSID);
  kayitliSifre  = nvs.getString("pass",  VARSAYILAN_WIFI_SIFRE);
  bulutUrl      = urlTemizle(nvs.getString("cloud", VARSAYILAN_BULUT_URL));
  cihazAnahtari = nvs.getString("key",   VARSAYILAN_ANAHTAR);
  nvs.end();

  if (!evWifiBaglan()) {
    // Kayıtlı ağ yoksa veya ulaşılamıyorsa Ana ESP32 kurulum ağını dinle
    if (kurulumAgindanAyarlariAl()) {
      evWifiBaglan();
    }
  }
}

// ---------------- ANA DÖNGÜ ----------------
void loop() {
  // Donanımsal sıfırlama pini (GPIO 12 -> GND 2.5 sn) kontrolü
  if (digitalRead(SIFIRLAMA_PIN) == LOW) {
    if (sifirlaBasiliT0 == 0) sifirlaBasiliT0 = millis();
    else if (millis() - sifirlaBasiliT0 > 2500) agAyarlariniSifirla();
  } else {
    sifirlaBasiliT0 = 0;
  }

  if (WiFi.status() == WL_CONNECTED && bulutUrl.length() > 6) {
    bulutaKareGonder();
    delay(120); // ~5-7 FPS akıcı bulut yayını ve düşük ağ tüketimi
    return;
  }

  // Bağlantı koptuysa veya henüz kurulmadıysa önce kayıtlı ağı, olmazsa Kurulum AP'sini dene
  if (!evWifiBaglan()) {
    kurulumAgindanAyarlariAl();
  }
  delay(1000);
}
