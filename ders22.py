# ders22.py - YOLOv8 + ByteTrack ile serit bazli arac sayimi ve yogunluk (hocada _22_Ders.py)
# Her araca kalici ID veriliyor (model.track, persist=True). Merkez hangi serit poligonundaysa o seride sayiliyor.
# 'toplam' = seritte gorulen benzersiz ID sayisi -> ID degisirse (oklusyon) ayni arac iki kez sayilabilir.
# Kare atlama FPS'i arttirir ama takip kararliligini dusurur.
# Kurulum: uv pip install ultralytics lap
# Kaynak: video/trafik.mp4, yoksa kamera. Rapor ciktilar/trafik_analizi.json
# Tuslar: a / z kare atlama, + / - guven esigi, q cikis

import time
import json
import os
from collections import defaultdict

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("[!] ultralytics kurulu degil.  ->  uv pip install ultralytics lap")
    raise SystemExit(1)

try:
    import lap
except ImportError:
    print("[!] Takip icin 'lap' paketi gerekli.  ->  uv pip install lap")
    raise SystemExit(1)


PENCERE = "Ders 22 - Gercek Zamanli Yol Guvenligi Analizi"
ARAC_SINIFLARI = [2, 3, 5, 7]
SINIF_ADLARI = {2: "otomobil", 3: "motosiklet", 5: "otobus", 7: "kamyon"}


class Serit:
    def __init__(self, ad, poligon, renk):
        self.ad = ad
        self.poligon = np.array(poligon, dtype=np.int32)
        self.renk = renk
        self.gorulen_kimlikler = set()
        self.anlik = 0

    def icinde_mi(self, nokta):
        return cv2.pointPolygonTest(
            self.poligon, (float(nokta[0]), float(nokta[1])), False) >= 0

    def ciz(self, kare):
        cv2.polylines(kare, [self.poligon], True, self.renk, 2)
        ortu = kare.copy()
        cv2.fillPoly(ortu, [self.poligon], self.renk)
        cv2.addWeighted(ortu, 0.10, kare, 0.90, 0, kare)
        x, y = int(self.poligon[0][0]) + 4, int(self.poligon[0][1]) - 8
        cv2.putText(kare, self.ad, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.renk, 2)
        return kare

    @property
    def toplam(self):
        return len(self.gorulen_kimlikler)


def yogunluk_etiketi(anlik):
    if anlik >= 8:
        return "YOGUN", (0, 0, 255)
    if anlik >= 4:
        return "ORTA", (0, 165, 255)
    return "AKICI", (0, 255, 0)


def calistir(kaynak, model_adi="yolov8s.pt",
             hedef_genislik=960, kare_atlama=2, conf=0.4):
    print("[i] Model yukleniyor...")
    model = YOLO(model_adi)

    kap = cv2.VideoCapture(kaynak)
    if not kap.isOpened():
        print("[!] Kaynak acilamadi: {}".format(kaynak))
        return
    kamera_mi = isinstance(kaynak, int)

    ok, ilk = kap.read()
    if not ok:
        print("[!] Kare okunamadi.")
        return

    h0, w0 = ilk.shape[:2]
    olcek = min(1.0, hedef_genislik / w0)
    GEN, YUK = int(w0 * olcek), int(h0 * olcek)
    if not kamera_mi:
        kap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    seritler = [
        Serit("SOL SERIT", [(int(GEN * 0.04), int(YUK * 0.44)),
                            (int(GEN * 0.44), int(YUK * 0.44)),
                            (int(GEN * 0.40), int(YUK * 0.97)),
                            (int(GEN * 0.02), int(YUK * 0.97))], (0, 255, 0)),
        Serit("SAG SERIT", [(int(GEN * 0.55), int(YUK * 0.42)),
                            (int(GEN * 0.97), int(YUK * 0.42)),
                            (int(GEN * 0.98), int(YUK * 0.97)),
                            (int(GEN * 0.52), int(YUK * 0.97))], (0, 0, 255)),
    ]

    izler = defaultdict(list)
    sure_gecmisi = []
    son_sonuc = None
    cikarim_ms = 0.0
    fps = 0.0
    kare_no = 0
    kayit = []
    onceki_zaman = time.perf_counter()

    print("""
    ------------------------------------------------------
     GERCEK ZAMANLI YOL GUVENLIGI ANALIZI
       Kaynak       : {}
       Cozunurluk   : {}x{}  ->  {}x{}
       Kare atlama  : her {} karede bir cikarim
       Guven esigi  : {}

     KONTROLLER
       a / z : kare atlama +/-      (FPS etkisini canli gorun)
       + / - : guven esigi +/-
       q     : cikis   (pencereyi X ile kapatmak da olur)
    ------------------------------------------------------
    """.format(kaynak, w0, h0, GEN, YUK, kare_atlama, conf))

    while True:
        ok, kare = kap.read()
        if not ok:
            if kamera_mi:
                print("[!] Kameradan kare alinamadi, cikiliyor.")
                break
            kap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, kare = kap.read()
            if not ok:
                break

        if olcek < 1.0:
            kare = cv2.resize(kare, (GEN, YUK), interpolation=cv2.INTER_AREA)
        kare_no += 1

        yeni_cikarim = kare_no % kare_atlama == 0 or son_sonuc is None
        if yeni_cikarim:
            t0 = time.perf_counter()
            # persist=True: onceki karelerdeki izleri hatirla -> ayni araca ayni ID
            son_sonuc = model.track(
                kare,
                persist=True,
                conf=conf,
                classes=ARAC_SINIFLARI,
                tracker="bytetrack.yaml",
                verbose=False,
            )[0]
            cikarim_ms = (time.perf_counter() - t0) * 1000

        cizim = kare.copy()
        for serit in seritler:
            serit.anlik = 0
            cizim = serit.ciz(cizim)

        toplam_arac = 0
        aktif = set()
        if son_sonuc.boxes is not None and son_sonuc.boxes.id is not None:
            for kutu in son_sonuc.boxes:
                x1, y1, x2, y2 = map(int, kutu.xyxy[0])
                kimlik = int(kutu.id[0])
                sinif = int(kutu.cls[0])
                guven = float(kutu.conf[0])
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                toplam_arac += 1
                aktif.add(kimlik)

                renk = (200, 200, 200)
                for serit in seritler:
                    if serit.icinde_mi((cx, cy)):
                        serit.anlik += 1
                        serit.gorulen_kimlikler.add(kimlik)
                        renk = serit.renk
                        break

                cv2.rectangle(cizim, (x1, y1), (x2, y2), renk, 2)
                etiket = "id:{} {} {:.2f}".format(kimlik, SINIF_ADLARI.get(sinif, "?"), guven)
                (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                cv2.rectangle(cizim, (x1, y1 - th - 7), (x1 + tw + 6, y1), renk, -1)
                cv2.putText(cizim, etiket, (x1 + 3, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

                if yeni_cikarim:
                    izler[kimlik].append((cx, cy))
                    izler[kimlik] = izler[kimlik][-22:]
                for i in range(1, len(izler[kimlik])):
                    cv2.line(cizim, izler[kimlik][i - 1], izler[kimlik][i], renk, 2)

        if yeni_cikarim:
            for kimlik in list(izler):
                if kimlik not in aktif:
                    del izler[kimlik]

        simdi = time.perf_counter()
        sure_gecmisi.append(simdi - onceki_zaman)
        onceki_zaman = simdi
        sure_gecmisi = sure_gecmisi[-30:]
        fps = len(sure_gecmisi) / sum(sure_gecmisi)

        cv2.rectangle(cizim, (0, 0), (GEN, 96), (0, 0, 0), -1)
        cv2.putText(cizim, "FPS: {:5.1f}   cikarim: {:4.0f} ms   atlama: {}   "
                           "conf: {:.2f}   ekranda: {} arac".format(
                               fps, cikarim_ms, kare_atlama, conf, toplam_arac),
                    (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        panel_y = 0
        for serit in seritler:
            durum, durum_renk = yogunluk_etiketi(serit.anlik)
            cv2.circle(cizim, (18, 51 + panel_y), 6, durum_renk, -1)
            cv2.putText(cizim, "{}: {} anlik / {} toplam  [{}]".format(
                            serit.ad, serit.anlik, serit.toplam, durum),
                        (32, 56 + panel_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, serit.renk, 2)
            panel_y += 26

        cv2.imshow(PENCERE, cizim)

        if kare_no % 30 == 0:
            kayit.append({
                "kare": kare_no,
                "fps": round(fps, 1),
                "seritler": {s.ad: {"anlik": s.anlik, "toplam": s.toplam}
                             for s in seritler},
            })

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("a"):
            kare_atlama = min(10, kare_atlama + 1)
        elif tus == ord("z"):
            kare_atlama = max(1, kare_atlama - 1)
        elif tus in (ord("+"), ord("=")):
            conf = min(0.95, conf + 0.05)
        elif tus == ord("-"):
            conf = max(0.05, conf - 0.05)
        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break

    kap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye

    print("\n" + "=" * 62)
    print(" ANALIZ RAPORU")
    print("=" * 62)
    for serit in seritler:
        print("  {:12} -> toplam {} benzersiz arac".format(serit.ad, serit.toplam))
    print("  Son FPS       : {:.1f}".format(fps))
    print("  Islenen kare  : {}".format(kare_no))

    if kayit:
        os.makedirs("ciktilar", exist_ok=True)
        with open("ciktilar/trafik_analizi.json", "w", encoding="utf-8") as f:
            json.dump(kayit, f, ensure_ascii=False, indent=2)
        print("\n  [✓] ciktilar/trafik_analizi.json yazildi.")


if __name__ == "__main__":
    KAYNAK = "video/trafik.mp4"
    if not os.path.exists(KAYNAK):
        print("[i] {} bulunamadi, kamera deneniyor...".format(KAYNAK))
        KAYNAK = 0
    calistir(KAYNAK, kare_atlama=2, hedef_genislik=960, conf=0.4)
