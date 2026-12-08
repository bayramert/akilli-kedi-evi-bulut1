#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AKILLI KEDİ EVİ v10 — RENDER ÜCRETSİZ BULUT SUNUCUSU (ONNX + ROBOFLOW MOTORU)
=============================================================================
Render.com Free Tier (Kredi Kartsız, 512 MB RAM) için özel optimize edilmiştir!
Ağır PyTorch (600 MB) yerine ultra-hızlı ONNX Runtime (~95 MB RAM) ve/veya
Roboflow Serverless API kullanır:
  1. Özel 'models/best.onnx' (Colab Roboflow eğitim çıktısı) veya canlı yüklenen .onnx
  2. İsteğe bağlı Roboflow API Key + Model ID (Roboflow bulut GPU'sunda çalıştırma)
  3. İlk kurulumda otomatik indirilen hazır hafif YOLOv8n ONNX modeli!
"""

import base64
import io
import json
import os
import threading
import time
import urllib.request
import zipfile
from collections import deque
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
import onnxruntime as ort
import requests
from fastapi import FastAPI, File, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image, ImageDraw

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
TMP_DIR = "/tmp/akilli_kulube" if os.name != "nt" else os.path.join(BASE_DIR, "tmp_veri")
UPLOADED_ONNX = os.path.join(TMP_DIR, "uploaded_best.onnx")
DEFAULT_ONNX = os.path.join(TMP_DIR, "yolov8n.onnx")
DATASET_DIR = os.path.join(TMP_DIR, "veri_seti")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)

CIHAZ_ANAHTARI = os.environ.get("CIHAZ_ANAHTARI", "akillikulube2026")
KEDI_ETIKETLERI = {"cat", "kedi", "cat_eating", "kedi_yiyor", "eating", "pet", "kitty", "kedi-yiyor"}

# Hazır hafif YOLOv8n ONNX yedek indirme adresi (Henüz best.onnx yüklenmeden önce de çalışması için)
HAZIR_ONNX_URL = "https://huggingface.co/SpotLab/YOLOv8Detection/resolve/3005c6751fb19cdeb6b10c066185908faf66a097/yolov8n.onnx"


class AkilliYoloMotoru:
    """Hem yerel ONNX (best.onnx / yolov8n.onnx) hem de Roboflow API destekli hafif AI motoru."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sess: Optional[ort.InferenceSession] = None
        self.input_name = ""
        self.img_size = 640
        self.ozel_model_mi = False
        self.siniflar = {}
        self.model_adi = "Hazırlanıyor..."

        # Opsiyonel Roboflow API bilgileri (arayüzden veya ortam değişkeninden verilebilir)
        self.rf_api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        self.rf_model_id = os.environ.get("ROBOFLOW_MODEL_ID", "").strip()  # Örn: kedi-tespiti/1

        threading.Thread(target=self.yukle, daemon=True).start()

    def yukle(self):
        # 1) Önce yüklenen veya models/ içindeki özel Roboflow ONNX modeline bak
        adaylar = [
            (UPLOADED_ONNX, True, "Roboflow Özel Model (Yüklenen best.onnx)"),
            (os.path.join(MODELS_DIR, "best.onnx"), True, "Roboflow Özel Model (models/best.onnx)"),
        ]

        # 2) Özel model henüz yoksa hafif yolov8n.onnx indir (~12 MB)
        if not any(os.path.isfile(p) for p, _, _ in adaylar):
            if not os.path.isfile(DEFAULT_ONNX):
                try:
                    print("[AI] Başlangıç YOLOv8n ONNX modeli indiriliyor (~12 MB)...")
                    req = urllib.request.Request(HAZIR_ONNX_URL, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=25) as r:
                        with open(DEFAULT_ONNX, "wb") as f:
                            f.write(r.read())
                except Exception as e:
                    print(f"[AI UYARI] Varsayılan ONNX indirilemedi: {e}")
            if os.path.isfile(DEFAULT_ONNX):
                adaylar.append((DEFAULT_ONNX, False, "Standart YOLOv8n ONNX (Roboflow best.onnx bekleniyor)"))

        for yol, ozel_mi, aciklama in adaylar:
            if not os.path.isfile(yol):
                continue
            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 2
                opts.inter_op_num_threads = 1
                sess = ort.InferenceSession(yol, sess_options=opts, providers=["CPUExecutionProvider"])
                inp = sess.get_inputs()[0]
                in_shape = inp.shape
                boyut = int(in_shape[2]) if len(in_shape) >= 4 and isinstance(in_shape[2], int) else 640

                # ONNX metadata içinde Roboflow/Ultralytics sınıf isimlerini oku
                isimler = {}
                try:
                    meta = sess.get_modelmeta().custom_metadata_map
                    if "names" in meta:
                        isimler = eval(meta["names"], {"__builtins__": {}})
                except Exception:
                    pass

                with self.lock:
                    self.sess = sess
                    self.input_name = inp.name
                    self.img_size = boyut
                    self.ozel_model_mi = ozel_mi
                    self.siniflar = isimler
                    self.model_adi = aciklama
                print(f"[AI] ONNX Motoru Aktif ({boyut}x{boyut}): {aciklama}")
                return
            except Exception as e:
                print(f"[AI HATA] {yol}: {e}")

        with self.lock:
            self.model_adi = "Roboflow API veya best.onnx bekleniyor"

    def tahmin_et(self, rgb_arr: np.ndarray, conf_esik: float = 0.35):
        """[(x1, y1, x2, y2, conf, etiket, kedi_mi), ...] döndürür."""
        # A) Eğer kullanıcı Roboflow API Key + Model ID girdiyse doğrudan Roboflow bulutundan çek!
        if self.rf_api_key and self.rf_model_id:
            try:
                ok_enc, jpg_buf = cv2.imencode(".jpg", cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR))
                if ok_enc:
                    b64 = base64.b64encode(jpg_buf.tobytes()).decode("ascii")
                    url = f"https://detect.roboflow.com/{self.rf_model_id}?api_key={self.rf_api_key}&confidence={int(conf_esik*100)}"
                    resp = requests.post(url, data=b64, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=3.0)
                    if resp.status_code == 200:
                        preds = resp.json().get("predictions", [])
                        kutular = []
                        for p in preds:
                            cx, cy, w, h = p["x"], p["y"], p["width"], p["height"]
                            x1, y1 = int(cx - w / 2), int(cy - h / 2)
                            x2, y2 = int(cx + w / 2), int(cy + h / 2)
                            cls_name = str(p.get("class", "kedi"))
                            conf = float(p.get("confidence", 0.5))
                            kedi_mi = True if len(preds) > 0 and cls_name.lower() in KEDI_ETIKETLERI else ("bowl" not in cls_name.lower() and "kap" not in cls_name.lower())
                            kutular.append((x1, y1, x2, y2, conf, cls_name, kedi_mi))
                        return kutular
            except Exception as e:
                print(f"[ROBOFLOW API HATA] {e}")

        # B) Yerel ONNX Runtime YOLOv8 Çıkarımı (~95 MB RAM, çok hızlı!)
        with self.lock:
            sess = self.sess
            in_name = self.input_name
            sz = self.img_size
            ozel_mi = self.ozel_model_mi
            siniflar = dict(self.siniflar)

        if sess is None:
            return []

        h0, w0 = rgb_arr.shape[:2]
        oran = min(sz / w0, sz / h0)
        nw, nh = int(round(w0 * oran)), int(round(h0 * oran))
        resized = cv2.resize(rgb_arr, (nw, nh), interpolation=cv2.INTER_LINEAR)

        tuval = np.full((sz, sz, 3), 114, dtype=np.uint8)
        dw, dh = (sz - nw) // 2, (sz - nh) // 2
        tuval[dh : dh + nh, dw : dw + nw] = resized

        girdi = tuval.transpose((2, 0, 1))[np.newaxis, ...].astype(np.float32) / 255.0
        cikti = sess.run(None, {in_name: girdi})[0]  # [1, 4+num_classes, 8400]
        preds = np.squeeze(cikti).T                   # [8400, 4+num_classes]

        if preds.ndim != 2 or preds.shape[1] < 5:
            return []

        skorlar_mat = preds[:, 4:]
        sinif_idleri = np.argmax(skorlar_mat, axis=1)
        en_iyi_skorlar = skorlar_mat[np.arange(len(preds)), sinif_idleri]

        maske = en_iyi_skorlar >= conf_esik
        if not ozel_mi:
            maske = maske & (sinif_idleri == 15)  # Standart COCO ise sadece class 15 = cat

        aday_kutular = preds[maske, :4]
        aday_skorlar = en_iyi_skorlar[maske]
        aday_siniflar = sinif_idleri[maske]

        if len(aday_kutular) == 0:
            return []

        nms_kutular = []
        for (cx, cy, bw, bh) in aday_kutular:
            x = float((cx - bw / 2 - dw) / oran)
            y = float((cy - bh / 2 - dh) / oran)
            w = float(bw / oran)
            h = float(bh / oran)
            nms_kutular.append([int(x), int(y), int(w), int(h)])

        indeksler = cv2.dnn.NMSBoxes(nms_kutular, aday_skorlar.tolist(), conf_esik, 0.45)
        sonuc = []
        if len(indeksler) > 0:
            for idx in np.array(indeksler).flatten():
                x, y, w, h = nms_kutular[idx]
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(w0, x + w), min(h0, y + h)
                cid = int(aday_siniflar[idx])
                conf = float(aday_skorlar[idx])
                isim = str(siniflar.get(cid, "kedi" if cid == 15 or ozel_mi else f"sinif_{cid}"))
                kedi_mi = (
                    (not ozel_mi and cid == 15)
                    or (ozel_mi and len(siniflar) <= 1)
                    or any(k in isim.lower() for k in KEDI_ETIKETLERI)
                )
                sonuc.append((x1, y1, x2, y2, conf, isim, kedi_mi))
        return sonuc


ai = AkilliYoloMotoru()


class BulutDurum:
    def __init__(self):
        self.lock = threading.Lock()
        self.son_esp32_t = 0.0
        self.son_kamera_t = 0.0
        self.esp32_yerel_ip = ""
        self.kamera_yerel_ip = ""
        self.wifi_ssid = ""

        self.komut_kuyrugu = deque(maxlen=25)
        self.kapasite = 100.0
        self.gram = 0.0
        self.hedef = 50.0
        self.mama_durum = "Evdeki ESP32 bekleniyor..."
        self.mama_aktif = False
        self.oto_mod = True
        self.oto_hedef = 50.0
        self.oto_esik = 1.0
        self.mama_hata = False
        self.tarti_var = False

        self.pompa_acik = False
        self.pompa_oto = True
        self.manuel_su = False
        self.su_durum = "Normal"
        self.alt_dusuk = False
        self.ust_dolu = False
        self.depo_bos = False

        self.sicaklik = None
        self.nem = None
        self.basinc = None

        self.son_ham_jpeg = None
        self.son_ham_id = 0
        self.son_cizilmis_jpeg = None
        self.son_cizilmis_id = -1

        self.kedi_tespit = False
        self.kedi_guven = 0.0
        self.algilanan_kutular = []
        self.son_kedi_t = 0.0
        self.conf_esigi = 0.35

        self.oto_veri_kayit = False
        self.son_veri_kayit_t = 0.0

        self.son_bildirim_t = 0.0
        self.bildirim_sayaci = 0
        self.bildirimler = []

    def bildirim_ekle(self, baslik, mesaj, tip="kedi", guven=None):
        with self.lock:
            self.bildirim_sayaci += 1
            kayit = {
                "id": self.bildirim_sayaci,
                "zaman": datetime.now().strftime("%H:%M:%S"),
                "baslik": baslik,
                "mesaj": mesaj,
                "tip": tip,
                "guven": round(guven * 100, 1) if guven else None,
                "gram": round(self.gram, 1),
            }
            self.bildirimler.insert(0, kayit)
            if len(self.bildirimler) > 40:
                self.bildirimler = self.bildirimler[:40]
            return kayit

    def komut_ekle(self, komut_yolu: str):
        with self.lock:
            self.komut_kuyrugu.append(komut_yolu)

    def veri_seti_sayisi(self):
        try:
            return len([f for f in os.listdir(DATASET_DIR) if f.endswith(".jpg")])
        except Exception:
            return 0

    def kareyi_veri_setine_kaydet(self, jpg_bytes: bytes) -> Optional[str]:
        if not jpg_bytes or len(jpg_bytes) < 400:
            return None
        mevcutlar = sorted([f for f in os.listdir(DATASET_DIR) if f.endswith(".jpg")])
        if len(mevcutlar) >= 250:
            try:
                os.remove(os.path.join(DATASET_DIR, mevcutlar[0]))
            except Exception:
                pass
        ad = datetime.now().strftime("esp32cam_%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
        with open(os.path.join(DATASET_DIR, ad), "wb") as f:
            f.write(jpg_bytes)
        return ad


durum = BulutDurum()


def goruntu_clahe(rgb_arr):
    try:
        lab = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
        return cv2.cvtColor(cv2.merge((cl, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    except Exception:
        return rgb_arr


def arka_plan_yolo_iscisi():
    son_id = -1
    while True:
        with durum.lock:
            kare = durum.son_ham_jpeg
            kid = durum.son_ham_id
            esik = durum.conf_esigi

        if not kare or kid == son_id:
            time.sleep(0.06)
            continue

        son_id = kid
        try:
            pil_img = Image.open(io.BytesIO(kare)).convert("RGB")
            rgb = goruntu_clahe(np.array(pil_img))
            kutular = ai.tahmin_et(rgb, conf_esik=esik)

            kedi_bulundu = False
            en_yuksek = 0.0
            for (_, _, _, _, conf, _, kedi_mi) in kutular:
                if kedi_mi and conf > en_yuksek:
                    kedi_bulundu = True
                    en_yuksek = conf

            simdi = time.time()
            bildirim_at = False
            with durum.lock:
                if kutular:
                    durum.algilanan_kutular = kutular
                    durum.son_cizilmis_id = -1
                if kedi_bulundu:
                    onceki = durum.kedi_tespit
                    durum.kedi_tespit = True
                    durum.kedi_guven = en_yuksek
                    durum.son_kedi_t = simdi
                    if not onceki or (simdi - durum.son_bildirim_t > 20.0):
                        if simdi - durum.son_bildirim_t > 5.0:
                            durum.son_bildirim_t = simdi
                            bildirim_at = True
                else:
                    if simdi - durum.son_kedi_t > 1.0:
                        durum.kedi_tespit = False
                        durum.kedi_guven = 0.0
                        if not kutular:
                            durum.algilanan_kutular = []
                            durum.son_cizilmis_id = -1

            if bildirim_at:
                durum.bildirim_ekle(
                    baslik="🐱 Kediniz Yemek Yiyor!",
                    mesaj=f"Kamerada kediniz algılandı (Doğruluk: %{int(en_yuksek * 100)}). Kaptaki mama: {durum.gram:.1f} g.",
                    tip="kedi",
                    guven=en_yuksek,
                )
        except Exception as e:
            print(f"[AI HATA] {e}")

        time.sleep(0.06)


threading.Thread(target=arka_plan_yolo_iscisi, daemon=True).start()


def guncel_jpeg_uret() -> bytes:
    with durum.lock:
        ham = durum.son_ham_jpeg
        ham_id = durum.son_ham_id
        kutular = list(durum.algilanan_kutular)
        yas = time.time() - durum.son_kamera_t
        cizilmis = durum.son_cizilmis_jpeg
        cizilmis_id = durum.son_cizilmis_id

    if ham and yas < 15.0:
        if not kutular:
            return ham
        if cizilmis and cizilmis_id == ham_id:
            return cizilmis
        try:
            img = Image.open(io.BytesIO(ham)).convert("RGB")
            d = ImageDraw.Draw(img)
            for (x1, y1, x2, y2, conf, etiket_adi, kedi_mi) in kutular:
                renk = (34, 197, 94) if kedi_mi else (56, 189, 248)
                for k in range(3):
                    d.rectangle([x1 - k, y1 - k, x2 + k, y2 + k], outline=renk)
                gosterim = f"{'KEDI' if kedi_mi else etiket_adi.upper()} %{int(conf * 100)}"
                ey1 = max(0, y1 - 22)
                kutu_en = max(105, len(gosterim) * 8 + 14)
                d.rectangle([x1, ey1, x1 + kutu_en, ey1 + 22], fill=renk)
                d.text((x1 + 6, ey1 + 5), gosterim, fill=(5, 25, 12))
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80)
            sonuc = buf.getvalue()
            with durum.lock:
                durum.son_cizilmis_jpeg = sonuc
                durum.son_cizilmis_id = ham_id
            return sonuc
        except Exception:
            return ham

    img = Image.new("RGB", (480, 320), (13, 18, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([14, 14, 466, 306], outline=(45, 60, 88), width=2)
    d.text((88, 118), "BULUT SUNUCUSU AKTIF — ESP32-CAM BEKLENIYOR", fill=(226, 232, 240))
    d.text((78, 155), "ESP32 ev Wi-Fi'ina baglandiginda canli goruntu baslar.", fill=(129, 140, 248))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=78)
    return buf.getvalue()


app = FastAPI(title="Akıllı Kedi Evi v10 — Bulut Sunucusu")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"ok": True}


def anahtar_dogrula(k: str = "", x_cihaz_anahtari: Optional[str] = Header(default=None)):
    gelen = (x_cihaz_anahtari or k or "").strip()
    if CIHAZ_ANAHTARI and gelen and gelen != CIHAZ_ANAHTARI:
        raise HTTPException(status_code=403, detail="Geçersiz cihaz anahtarı")


@app.post("/api/cihaz/telemetri")
async def cihaz_telemetri_al(request: Request, k: str = Query(default="")):
    anahtar_dogrula(k, request.headers.get("X-Cihaz-Anahtari"))
    veri = await request.json()
    with durum.lock:
        durum.son_esp32_t = time.time()
        durum.gram = float(veri.get("gram", durum.gram))
        durum.hedef = float(veri.get("hedef", durum.hedef))
        durum.mama_durum = str(veri.get("mama", "Hazır"))
        durum.mama_aktif = bool(veri.get("mamaAktif", False))
        durum.oto_mod = bool(veri.get("oto", durum.oto_mod))
        durum.oto_hedef = float(veri.get("otoHedef", durum.oto_hedef))
        durum.oto_esik = float(veri.get("esik", durum.oto_esik))
        durum.mama_hata = bool(veri.get("mamaHata", False))
        durum.tarti_var = bool(veri.get("tarti", False))
        durum.pompa_acik = bool(veri.get("pompa", False))
        durum.pompa_oto = bool(veri.get("pompaOto", True))
        durum.manuel_su = bool(veri.get("manuelSu", False))
        durum.su_durum = str(veri.get("su", "Normal"))
        durum.alt_dusuk = bool(veri.get("alt", False))
        durum.ust_dolu = bool(veri.get("ust", False))
        durum.depo_bos = bool(veri.get("depoBos", False))
        durum.sicaklik = veri.get("sicaklik")
        durum.nem = veri.get("nem")
        durum.basinc = veri.get("basinc")
        if veri.get("wifiSsid"):
            durum.wifi_ssid = str(veri["wifiSsid"])
        if veri.get("ip"):
            durum.esp32_yerel_ip = str(veri["ip"])
        bekleyen = list(durum.komut_kuyrugu)
        durum.komut_kuyrugu.clear()
    return {"ok": True, "komutlar": bekleyen}


@app.post("/api/cihaz/kare")
async def cihaz_kamera_karesi_al(request: Request, k: str = Query(default="")):
    anahtar_dogrula(k, request.headers.get("X-Cihaz-Anahtari"))
    jpg = await request.body()
    if not jpg or len(jpg) < 350 or not jpg.startswith(b"\xff\xd8"):
        return {"ok": False}
    simdi = time.time()
    oto_kaydet = False
    with durum.lock:
        durum.son_ham_jpeg = jpg
        durum.son_ham_id += 1
        durum.son_kamera_t = simdi
        if request.headers.get("X-Kamera-IP"):
            durum.kamera_yerel_ip = request.headers.get("X-Kamera-IP", "")
        if durum.oto_veri_kayit and (simdi - durum.son_veri_kayit_t >= 2.0):
            durum.son_veri_kayit_t = simdi
            oto_kaydet = True
    if oto_kaydet:
        durum.kareyi_veri_setine_kaydet(jpg)
    return {"ok": True, "kedi": durum.kedi_tespit}


@app.get("/durum")
@app.get("/api/durum")
def durum_getir():
    simdi = time.time()
    with durum.lock:
        esp_aktif = (simdi - durum.son_esp32_t) < 12.0
        kam_aktif = (simdi - durum.son_kamera_t) < 15.0
        kalan = round(max(0.0, durum.kapasite - max(0.0, durum.gram)), 1)
        aktif_etiket = f"Roboflow API ({ai.rf_model_id})" if (ai.rf_api_key and ai.rf_model_id) else ai.model_adi
        ozel_aktif = bool((ai.rf_api_key and ai.rf_model_id) or ai.ozel_model_mi)

        return {
            "gram": round(durum.gram, 1),
            "kapasite": durum.kapasite,
            "kalanKapasite": kalan,
            "hedef": round(durum.hedef, 0),
            "mama": durum.mama_durum if esp_aktif else "Evdeki ESP32 bekleniyor...",
            "mamaAktif": durum.mama_aktif,
            "mod": "oto" if durum.oto_mod else "manuel",
            "oto": durum.oto_mod,
            "otoHedef": round(durum.oto_hedef, 0),
            "esik": round(durum.oto_esik, 1),
            "mamaHata": durum.mama_hata,
            "tarti": durum.tarti_var,
            "pompa": durum.pompa_acik,
            "pompaOto": durum.pompa_oto,
            "manuelSu": durum.manuel_su,
            "su": durum.su_durum,
            "alt": durum.alt_dusuk,
            "ust": durum.ust_dolu,
            "depoBos": durum.depo_bos,
            "sicaklik": durum.sicaklik,
            "nem": durum.nem,
            "basinc": durum.basinc,
            "kamera": "/kamera-ekrani",
            "wifi": {
                "ssid": durum.wifi_ssid,
                "bagli": bool(esp_aktif or kam_aktif),
                "esp32Bagli": esp_aktif,
                "kameraBagli": kam_aktif,
                "esp32Ip": durum.esp32_yerel_ip,
                "kameraIp": durum.kamera_yerel_ip,
            },
            "yolo": {
                "model": aktif_etiket,
                "ozelModel": ozel_aktif,
                "confEsigi": durum.conf_esigi,
                "kameraBagli": kam_aktif,
                "kediTespit": durum.kedi_tespit,
                "guven": round(durum.kedi_guven * 100, 1) if durum.kedi_tespit else 0,
                "durumMetni": (
                    f"🐱 KEDİ TESPİT EDİLDİ (%{int(durum.kedi_guven * 100)}) — Kediniz yemek yiyor!"
                    if durum.kedi_tespit
                    else ("🟢 Uzaktan Canlı Yayın Aktif — AI İzliyor" if kam_aktif else "☁️ Bulut Sunucusu Hazır — ESP32-CAM Bekleniyor")
                ),
            },
            "roboflow": {
                "kayitliKareSayisi": durum.veri_seti_sayisi(),
                "otoKayitAktif": durum.oto_veri_kayit,
            },
            "bildirimler": durum.bildirimler[:20],
            "sonBildirimId": durum.bildirim_sayaci,
        }


@app.get("/api/kamera/kare")
def kamera_karesi():
    return Response(content=guncel_jpeg_uret(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/kamera-ekrani", response_class=HTMLResponse)
def kamera_oynatici():
    return """<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>html,body{margin:0;padding:0;width:100%;height:100%;background:#070a12;overflow:hidden;display:flex;align-items:center;justify-content:center}img{position:absolute;width:100%;height:100%;object-fit:contain}</style>
</head><body><img id="a" style="opacity:1"/><img id="b" style="opacity:0"/>
<script>
const a=document.getElementById('a'),b=document.getElementById('b');let f=a,bk=b;
function y(){bk.onload=()=>{bk.style.opacity='1';f.style.opacity='0';const t=f;f=bk;bk=t;setTimeout(y,130);};bk.onerror=()=>setTimeout(y,700);bk.src='/api/kamera/kare?t='+Date.now();}
y();
</script></body></html>"""


@app.get("/stream")
def mjpeg_stream():
    def uretici():
        while True:
            kare = guncel_jpeg_uret()
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(kare)).encode() + b"\r\n\r\n" + kare + b"\r\n"
            time.sleep(0.16)
    return StreamingResponse(uretici(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/ekle")
def uzaktan_ekle(g: float = 20.0):
    mevcut = max(0.0, durum.gram)
    maks = round(max(0.0, 100.0 - mevcut), 1)
    if g <= 0 or g > maks + 0.1:
        return Response(f"100 g Kapasite Sınırı! Kapta {mevcut:.1f} g var, en fazla {maks:.0f} g ekleyebilirsiniz.", status_code=400)
    durum.komut_ekle(f"/ekle?g={g}")
    return Response(f"Bulut komutu gönderildi: +{g:.0f} g mama dökülüyor...")


@app.get("/doldur")
def uzaktan_doldur(g: float = 50.0):
    if g < 1 or g > 100:
        return Response("1–100 g arası girin!", status_code=400)
    durum.komut_ekle(f"/doldur?g={g}")
    return Response(f"Kase {g:.0f} g'a dolduruluyor...")


@app.get("/mod")
def uzaktan_mod(m: str = "oto"):
    with durum.lock:
        durum.oto_mod = m == "oto"
    durum.komut_ekle(f"/mod?m={m}")
    return Response(f"Mod: {'OTOMATİK' if m == 'oto' else 'MANUEL'}")


@app.get("/ayar")
def uzaktan_ayar(hedef: float = 50.0, esik: float = 1.0):
    if hedef < 2 or hedef > 100 or esik < 0.5 or esik >= hedef:
        return Response("Geçersiz hedef/eşik!", status_code=400)
    with durum.lock:
        durum.oto_hedef = hedef
        durum.oto_esik = esik
        durum.oto_mod = True
    durum.komut_ekle(f"/ayar?hedef={hedef}&esik={esik}")
    return Response(f"Kaydedildi: < {esik:.1f} g olunca {hedef:.0f} g'a tamamlanacak.")


@app.get("/dara")
def uzaktan_dara():
    durum.komut_ekle("/dara")
    return Response("Dara komutu gönderildi.")


@app.get("/mamadur")
def uzaktan_mamadur():
    durum.komut_ekle("/mamadur")
    return Response("Motor durdurma komutu gönderildi.")


@app.get("/pompa")
def uzaktan_pompa(mod: str = "oto"):
    durum.komut_ekle(f"/pompa?mod={mod}")
    return Response(f"Oto su: {'AÇIK' if mod != 'kapat' else 'KAPALI'}")


@app.get("/sudoldur")
def uzaktan_sudoldur():
    durum.komut_ekle("/sudoldur")
    return Response("ÜST sınıra kadar su doldurma gönderildi.")


@app.get("/sudur")
def uzaktan_sudur():
    durum.komut_ekle("/sudur")
    return Response("Su pompası durduruldu.")


@app.get("/sifirla")
def uzaktan_sifirla():
    durum.komut_ekle("/sifirla")
    return Response("Hatalar sıfırlandı.")


@app.get("/durdur")
def uzaktan_acil_durdur():
    durum.komut_ekle("/durdur")
    return Response("🛑 ACİL DURDUR komutu evdeki ESP32'ye gönderildi!")


@app.post("/api/roboflow/kare-kaydet")
@app.get("/api/roboflow/kare-kaydet")
def roboflow_tek_kare_kaydet():
    with durum.lock:
        kare = durum.son_ham_jpeg
    if not kare:
        return JSONResponse({"ok": False, "mesaj": "Henüz ESP32-CAM'den görüntü gelmedi!"}, status_code=400)
    ad = durum.kareyi_veri_setine_kaydet(kare)
    return {"ok": True, "dosya": ad, "toplam": durum.veri_seti_sayisi(), "mesaj": f"Eğitim karesi kaydedildi ({durum.veri_seti_sayisi()} adet)"}


@app.get("/api/roboflow/oto-kayit")
def roboflow_oto_kayit(aktif: int = 1):
    with durum.lock:
        durum.oto_veri_kayit = bool(aktif)
    return {"ok": True, "otoKayitAktif": durum.oto_veri_kayit, "mesaj": "Otomatik kayıt BAŞLADI" if durum.oto_veri_kayit else "Otomatik kayıt DURDURULDU"}


@app.get("/api/roboflow/indir.zip")
def roboflow_zip_indir():
    dosyalar = sorted([f for f in os.listdir(DATASET_DIR) if f.endswith(".jpg")])
    if not dosyalar:
        return Response("Henüz kaydedilmiş fotoğraf yok!", status_code=404)
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in dosyalar:
            zf.write(os.path.join(DATASET_DIR, f), f)
    mem.seek(0)
    return Response(content=mem.getvalue(), media_type="application/zip", headers={"Content-Disposition": "attachment; filename=esp32cam_roboflow_veriseti.zip"})


@app.get("/api/roboflow/temizle")
def roboflow_temizle():
    for f in os.listdir(DATASET_DIR):
        if f.endswith(".jpg"):
            try:
                os.remove(os.path.join(DATASET_DIR, f))
            except Exception:
                pass
    return {"ok": True, "toplam": 0, "mesaj": "Fotoğraflar temizlendi."}


@app.post("/api/model/yukle")
async def ozel_onnx_yukle(file: UploadFile = File(...), conf: float = Query(default=0.35)):
    if not file.filename or not file.filename.endswith(".onnx"):
        return JSONResponse({"ok": False, "mesaj": "Lütfen Colab'dan indirdiğiniz .onnx (best.onnx) dosyasını seçin!"}, status_code=400)
    with open(UPLOADED_ONNX, "wb") as f:
        f.write(await file.read())
    with durum.lock:
        durum.conf_esigi = max(0.15, min(0.85, conf))
    ai.yukle()
    return {"ok": True, "model": ai.model_adi, "mesaj": f"Yeni Roboflow ONNX modeli aktif edildi: {ai.model_adi}"}


@app.get("/api/model/roboflow-api")
def roboflow_api_bagla(apiKey: str = "", modelId: str = ""):
    ai.rf_api_key = apiKey.strip()
    ai.rf_model_id = modelId.strip()
    return {"ok": True, "mesaj": f"Roboflow API ayarlandı: {ai.rf_model_id}" if ai.rf_model_id else "Yerel ONNX modeline dönüldü."}


@app.get("/api/model/esik")
def model_guven_esigi_ayarla(conf: float = 0.35):
    with durum.lock:
        durum.conf_esigi = max(0.10, min(0.90, conf))
    return {"ok": True, "confEsigi": durum.conf_esigi}


@app.get("/")
def ana_sayfa():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/{dosya_adi:path}")
def statik_dosya(dosya_adi: str):
    temiz = dosya_adi.replace("..", "").lstrip("/")
    tam = os.path.join(STATIC_DIR, temiz)
    if os.path.isfile(tam):
        return FileResponse(tam)
    return Response("Bulunamadı", status_code=404)
