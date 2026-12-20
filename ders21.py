# ders21.py - YOLOv8 ile canli nesne tespiti (hocada _21_Ders.py)
# Kurulum: uv pip install ultralytics  (PyTorch ile birlikte ~2 GB, ilk calistirmada yolov8s.pt indirilir)
# Menu: 1 kamera, 2 resim (guven esigi + model hiz kiyaslamasi), 3 video
# Mac'te CUDA yok; Apple Silicon'da model(..., device="mps") ile hizlanabilir.
# DIKKAT: ultralytics AGPL-3.0 lisansli. Ticari / kapali urunde kullanmak icin ayri lisans gerekir.
# .pt dosyalari pickle -> sadece resmi kaynaktan indirilen modeli yukle, repoya koyma (.gitignore).
# Tuslar (canli): + / - guven esigi, t sadece trafik / tum siniflar, q cikis

import os
import time

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("""
    ============================================================
     [!] ultralytics kurulu degil.

     Kurulum:
         uv pip install ultralytics

     NOT: Bu paket, PyTorch'u da kurar (~2 GB).
     Internetiniz yavassa bu islem uzun surebilir; bu yuzden
     ders oncesi kurmaniz istenmisti.
    ============================================================
    """)
    raise SystemExit(1)


PENCERE = "Ders 21 - YOLOv8 Canli Tespit"

TRAFIK_SINIFLARI = {
    0: "yaya", 1: "bisiklet", 2: "otomobil", 3: "motosiklet",
    5: "otobus", 7: "kamyon", 9: "trafik_lambasi", 11: "dur_tabelasi",
}

SINIF_RENKLERI = {
    0: (255, 120, 60), 1: (60, 220, 220), 2: (60, 255, 120),
    3: (220, 120, 255), 5: (255, 200, 60), 7: (60, 140, 255),
    9: (200, 200, 255), 11: (120, 120, 255),
}


def ekrana_sigdir(g, azami_gen=1000, azami_yuk=680):
    h, w = g.shape[:2]
    olcek = min(1.0, azami_gen / w, azami_yuk / h)
    if olcek == 1.0:
        return g
    return cv2.resize(g, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA)


def kutuya_sigdir(g, gen, yuk, zemin=(30, 30, 30)):
    h, w = g.shape[:2]
    olcek = min(gen / w, yuk / h)
    yeni = cv2.resize(g, (int(w * olcek), int(h * olcek)), interpolation=cv2.INTER_AREA)
    tuval = np.full((yuk, gen, 3), zemin, dtype=np.uint8)
    oy, ox = (yuk - yeni.shape[0]) // 2, (gen - yeni.shape[1]) // 2
    tuval[oy:oy + yeni.shape[0], ox:ox + yeni.shape[1]] = yeni
    return tuval


def resmi_oku(yol):
    try:
        return cv2.imdecode(np.fromfile(yol, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None


def dosya_sec(baslik, turler):
    try:
        import tkinter as tk
        from tkinter import filedialog
        kok = tk.Tk()
        kok.withdraw()
        kok.attributes("-topmost", True)
        yol = filedialog.askopenfilename(title=baslik, filetypes=turler)
        kok.destroy()
        return yol
    except Exception:
        return input("  Dosya yolu: ").strip().strip('"')


def ornek_resim_yolu():
    if os.path.exists("resim/trafik.jpg"):
        return "resim/trafik.jpg"
    import ultralytics
    return os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg")


def kutulari_ciz(kare, sonuc, sadece_trafik=True, yazi=0.5):
    cizim = kare.copy()
    sayim = {}
    kalinlik = max(1, int(round(yazi * 2)))

    for kutu in sonuc.boxes:
        sinif = int(kutu.cls[0])
        guven = float(kutu.conf[0])

        if sadece_trafik and sinif not in TRAFIK_SINIFLARI:
            continue

        x1, y1, x2, y2 = map(int, kutu.xyxy[0])
        ad = TRAFIK_SINIFLARI.get(sinif, sonuc.names.get(sinif, str(sinif)))
        renk = SINIF_RENKLERI.get(sinif, (200, 200, 200))

        cv2.rectangle(cizim, (x1, y1), (x2, y2), renk, kalinlik + 1)

        etiket = "{} {:.2f}".format(ad, guven)
        (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, yazi, kalinlik)
        ey = y1 if y1 - th - 8 >= 0 else y1 + th + 8
        cv2.rectangle(cizim, (x1, ey - th - 8), (x1 + tw + 6, ey), renk, -1)
        cv2.putText(cizim, etiket, (x1 + 3, ey - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, yazi, (0, 0, 0), kalinlik)

        sayim[ad] = sayim.get(ad, 0) + 1

    return cizim, sayim


def guven_esigi_deneyi(model, kare):
    parcalar = []

    print("=" * 62)
    print(" GUVEN ESIGININ ETKISI")
    print("=" * 62)

    h, w = kare.shape[:2]
    panel_olcek = min(640 / w, 400 / h)
    yazi = 0.5 / panel_olcek

    for conf in [0.15, 0.35, 0.55, 0.75]:
        sonuc = model(kare, conf=conf, verbose=False)[0]
        cizim, sayim = kutulari_ciz(kare, sonuc, yazi=yazi)
        toplam = sum(sayim.values())

        panel = kutuya_sigdir(cizim, 640, 400)
        cv2.rectangle(panel, (0, 0), (640, 32), (0, 0, 0), -1)
        cv2.putText(panel, "conf = {}   ->   {} tespit".format(conf, toplam),
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        parcalar.append(panel)

        print("  conf={}  ->  {:>3} tespit   {}".format(conf, toplam, sayim))

    print("\n  Dusuk esik: hicbir seyi kacirmaz ama yanlis alarm uretir.")
    print("  Yuksek esik: temiz sonuc ama emin olunamayan (kucuk, uzak,")
    print("  kismen gorunen) nesneleri kacirir.")
    print("  Trafik sayiminda genelde 0.35 - 0.50 arasi iyi calisir.")
    print("\n[i] Devam etmek icin pencerede bir tusa basin.\n")

    ust = np.hstack(parcalar[:2])
    alt = np.hstack(parcalar[2:])
    cv2.imshow("Ders 21 - Guven esigi karsilastirmasi", ekrana_sigdir(np.vstack([ust, alt])))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye


def model_kiyaslama(kare, modeller=("yolov8n.pt", "yolov8s.pt")):
    print("=" * 62)
    print(" MODEL BOYUTU / HIZ KIYASLAMASI")
    print("=" * 62)

    for ad in modeller:
        try:
            m = YOLO(ad)
        except Exception as e:
            print("  {:14} -> yuklenemedi ({})".format(ad, e))
            continue

        m(kare, verbose=False)
        t0 = time.perf_counter()
        for _ in range(8):
            sonuc = m(kare, conf=0.35, verbose=False)[0]
        sure = (time.perf_counter() - t0) / 8

        adet = len([k for k in sonuc.boxes if int(k.cls[0]) in TRAFIK_SINIFLARI])
        print("  {:14} -> {:6.1f} ms/kare   ({:5.1f} FPS)   {} tespit".format(
            ad, sure * 1000, 1 / sure, adet))

    print("\n  Not: CPU'da calisiyorsaniz bu sureler yuksektir.")
    print("  GPU (CUDA) varsa 5-10 kat hizlanma gorursunuz.\n")


def canli_tespit(model, kaynak=0, conf=0.4):
    kap = cv2.VideoCapture(kaynak)
    if not kap.isOpened():
        print("[!] Kaynak acilamadi.")
        return
    kamera_mi = isinstance(kaynak, int)

    sadece_trafik = True
    fps_gecmisi = []

    print("""
    ------------------------------------------------------
     KONTROLLER
       + / - : guven esigi
       t     : sadece trafik siniflari / tum siniflar
       q     : cikis   (pencereyi X ile kapatmak da olur)
    ------------------------------------------------------
    """)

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

        kare = ekrana_sigdir(kare, 960, 600)

        t0 = time.perf_counter()
        sonuc = model(kare, conf=conf, verbose=False)[0]
        gecen = time.perf_counter() - t0

        fps_gecmisi.append(1 / gecen if gecen > 0 else 0)
        fps_gecmisi = fps_gecmisi[-30:]
        fps = sum(fps_gecmisi) / len(fps_gecmisi)

        cizim, sayim = kutulari_ciz(kare, sonuc, sadece_trafik)

        cv2.rectangle(cizim, (0, 0), (cizim.shape[1], 62), (0, 0, 0), -1)
        cv2.putText(cizim, "YOLOv8   conf={:.2f}   FPS: {:.1f}   cikarim: {:.0f} ms".format(
                        conf, fps, gecen * 1000),
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        ozet = "  ".join("{}:{}".format(k, v) for k, v in sorted(sayim.items()))
        cv2.putText(cizim, ozet or "tespit yok", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 1)

        cv2.imshow(PENCERE, cizim)

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        elif tus in (ord("+"), ord("=")):
            conf = min(0.95, conf + 0.05)
        elif tus == ord("-"):
            conf = max(0.05, conf - 0.05)
        elif tus == ord("t"):
            sadece_trafik = not sadece_trafik
        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break

    kap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye


if __name__ == "__main__":
    print("[i] Model yukleniyor (ilk seferde indirilir)...")
    model = YOLO("yolov8s.pt")
    print("[✓] Model hazir. Tanidigi sinif sayisi: {}\n".format(len(model.names)))

    print("""
    ======================================================
     DERS 21 - YOLOv8
    ------------------------------------------------------
       1 : Canli kamera
       2 : Bilgisayardan resim sec  (guven esigi + model kiyaslama)
       3 : Bilgisayardan video sec
    ======================================================
    """)
    secim = input("  Seciminiz (1/2/3): ").strip()

    if secim == "2":
        yol = dosya_sec("Resim secin",
                        [("Resim", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tumu", "*.*")])
        if not yol:
            yol = ornek_resim_yolu()
            print("  [i] Resim secilmedi, ornek kullaniliyor: " + yol)
        resim = resmi_oku(yol)
        if resim is None:
            print("[!] Resim okunamadi: " + yol)
        else:
            guven_esigi_deneyi(model, resim)
            model_kiyaslama(resim)
    elif secim == "3":
        yol = dosya_sec("Video secin",
                        [("Video", "*.mp4 *.avi *.mov *.mkv"), ("Tumu", "*.*")])
        if yol:
            canli_tespit(model, kaynak=yol, conf=0.4)
        else:
            print("[!] Video secilmedi.")
    else:
        canli_tespit(model, kaynak=0, conf=0.4)
