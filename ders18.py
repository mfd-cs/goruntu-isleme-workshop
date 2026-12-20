# ders18.py - KVKK maskeleme: yuz (Haar cascade) ve plaka adayi bulup bulaniklastirma / mozaik / kapatma (hocada _18_Ders.py)
# Yuz modeli once OpenCV'nin kendi klasorunden (cv2.data.haarcascades), yoksa modeller/ klasorunden okunuyor.
# Plaka: Canny + yatay kapama + en/boy orani 2-6 olan dikdortgen konturlar (sadece aday, kesin degil).
# DIKKAT: Haar yandan yuzleri, plaka sezgisi egik/uzak plakalari kacirabilir -> otomatik maskelemeye
# korukorune guvenme, paylasmadan once gozle kontrol et. Mozaik kucuk bloklarla geri cozulebilir;
# kesin cozum duz kapatma.
# Tuslar (kamera/resim): y yontem degistir, i kutulari goster/gizle, s kaydet (ciktilar/), q cikis

import os
import time

import cv2
import numpy as np

PENCERE = "Ders 18 - KVKK Maskeleme"
YONTEMLER = ["blur", "mozaik", "kapat"]
MODEL_ADI = "haarcascade_frontalface_default.xml"


def _kutu_kirp(kare, kutu):
    x, y, w, h = [int(v) for v in kutu]
    H, W = kare.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _genislet(kutu, oran=0.10):
    x, y, w, h = [int(v) for v in kutu]
    px, py = max(3, int(w * oran)), max(3, int(h * oran))
    return (x - px, y - py, w + 2 * px, h + 2 * py)


def ekrana_sigdir(g, azami_gen=1000, azami_yuk=680):
    h, w = g.shape[:2]
    olcek = min(1.0, azami_gen / w, azami_yuk / h)
    if olcek == 1.0:
        return g
    return cv2.resize(g, (int(w * olcek), int(h * olcek)),
                      interpolation=cv2.INTER_AREA)


def bulaniklastir(kare, kutu, siddet=0.6):
    kirp = _kutu_kirp(kare, kutu)
    if kirp is None:
        return kare
    x0, y0, x1, y1 = kirp
    roi = kare[y0:y1, x0:x1]

    k = max(3, int(min(x1 - x0, y1 - y0) * siddet))
    k = k if k % 2 == 1 else k + 1
    kare[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
    return kare


def piksellestir(kare, kutu, blok=8):
    kirp = _kutu_kirp(kare, kutu)
    if kirp is None:
        return kare
    x0, y0, x1, y1 = kirp
    roi = kare[y0:y1, x0:x1]
    h, w = roi.shape[:2]

    kucuk = cv2.resize(roi, (max(1, w // blok), max(1, h // blok)),
                       interpolation=cv2.INTER_LINEAR)
    kare[y0:y1, x0:x1] = cv2.resize(kucuk, (w, h),
                                    interpolation=cv2.INTER_NEAREST)
    return kare


def duz_kapat(kare, kutu, renk=(20, 20, 20)):
    kirp = _kutu_kirp(kare, kutu)
    if kirp is None:
        return kare
    x0, y0, x1, y1 = kirp
    cv2.rectangle(kare, (x0, y0), (x1, y1), renk, -1)
    cv2.putText(kare, "KVKK", (x0 + 3, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, min(0.5, (x1 - x0) / 120), (90, 90, 90), 1)
    return kare


_siniflandirici = None
_model_uyarisi = False


def _yuz_modeli():
    global _siniflandirici, _model_uyarisi
    if _siniflandirici is not None:
        return _siniflandirici

    adaylar = [os.path.join("modeller", MODEL_ADI)]
    if hasattr(cv2, "data"):
        adaylar.insert(0, os.path.join(cv2.data.haarcascades, MODEL_ADI))

    for yol in adaylar:
        if os.path.exists(yol):
            s = cv2.CascadeClassifier(yol)
            if not s.empty():
                _siniflandirici = s
                return s

    if not _model_uyarisi:
        _model_uyarisi = True
        print("\n  [!] YUZ MODELI BULUNAMADI -> YUZLER MASKELENMEYECEK!")
        print("      " + MODEL_ADI + " dosyasini indirip suraya koyun:")
        print("      modeller/" + MODEL_ADI)
        print("      Adres: https://github.com/opencv/opencv/tree/4.x/data/haarcascades\n")
    return None


def yuz_bul(kare):
    siniflandirici = _yuz_modeli()
    if siniflandirici is None:
        return []

    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    gri = cv2.equalizeHist(gri)
    yuzler = siniflandirici.detectMultiScale(
        gri, scaleFactor=1.12, minNeighbors=5, minSize=(36, 36))
    return [tuple(int(v) for v in y) for y in yuzler]


def _cakisanlari_ele(kutular, esik=0.6):
    kutular = sorted(kutular, key=lambda k: k[2] * k[3], reverse=True)
    kalan = []
    for (x, y, w, h) in kutular:
        ayni = False
        for (X, Y, W, H) in kalan:
            ix = max(0, min(x + w, X + W) - max(x, X))
            iy = max(0, min(y + h, Y + H) - max(y, Y))
            if ix * iy >= esik * w * h:
                ayni = True
                break
        if not ayni:
            kalan.append((x, y, w, h))
    return kalan


def plaka_adaylari_bul(kare, en_boy_alt=2.0, en_boy_ust=6.0,
                       asgari_alan=600, azami_alan=26000):
    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    gri = cv2.bilateralFilter(gri, 11, 17, 17)
    kenar = cv2.Canny(gri, 40, 200)

    cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5))
    kapali = cv2.morphologyEx(kenar, cv2.MORPH_CLOSE, cekirdek)

    konturlar, _ = cv2.findContours(kapali, cv2.RETR_LIST,
                                    cv2.CHAIN_APPROX_SIMPLE)
    adaylar = []
    for kontur in konturlar:
        alan = cv2.contourArea(kontur)
        if not (asgari_alan < alan < azami_alan):
            continue

        x, y, w, h = cv2.boundingRect(kontur)
        if h == 0:
            continue
        oran = w / h
        if not (en_boy_alt <= oran <= en_boy_ust):
            continue

        doluluk = alan / (w * h)
        if doluluk < 0.35:
            continue

        adaylar.append((x, y, w, h))

    return _cakisanlari_ele(adaylar), kapali


def tespit_et(kare, yuz=True, plaka=True):
    return {"yuz": yuz_bul(kare) if yuz else [],
            "plaka": plaka_adaylari_bul(kare)[0] if plaka else []}


def maskele(kare, kutular, yontem="blur"):
    sonuc = kare.copy()
    uygula = {"blur": bulaniklastir,
              "mozaik": piksellestir,
              "kapat": duz_kapat}[yontem]
    for tur in ("yuz", "plaka"):
        for kutu in kutular[tur]:
            sonuc = uygula(sonuc, _genislet(kutu))
    return sonuc


def anonimlestir(kare, yontem="blur", yuz=True, plaka=True):
    kutular = tespit_et(kare, yuz, plaka)
    rapor = {"yuz": len(kutular["yuz"]), "plaka": len(kutular["plaka"]),
             "kutular": kutular}
    return maskele(kare, kutular, yontem), rapor


def isaretle(gorsel, kutular, olcek=1.0):
    for tur, renk, ad in [("yuz", (255, 200, 0), "YUZ"),
                          ("plaka", (0, 200, 255), "PLAKA?")]:
        for (x, y, w, h) in kutular[tur]:
            x, y, w, h = [int(v * olcek) for v in (x, y, w, h)]
            cv2.rectangle(gorsel, (x, y), (x + w, y + h), renk, 2)
            cv2.putText(gorsel, ad, (x, max(y - 6, 50)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)


def bilgi_seridi(gorsel, yontem, rapor, ek=""):
    cv2.rectangle(gorsel, (0, 0), (gorsel.shape[1], 36), (0, 0, 0), -1)
    metin = "KVKK  |  yontem: {}  |  yuz: {}  plaka adayi: {}{}".format(
        yontem.upper(), rapor["yuz"], rapor["plaka"], ek)
    cv2.putText(gorsel, metin, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 2)


def kaydet(gorsel, onek):
    os.makedirs("ciktilar", exist_ok=True)
    ad = os.path.join("ciktilar", "{}_{}.png".format(onek, int(time.time())))
    cv2.imwrite(ad, gorsel)
    print("  [✓] Kaydedildi: " + ad)


def pencere_kapandi():
    return cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1


def calistir_video(kaynak=0, yontem="blur"):
    kap = cv2.VideoCapture(kaynak)
    if not kap.isOpened():
        print("[!] Kaynak acilamadi.")
        return
    kamera_mi = isinstance(kaynak, int)

    indeks = YONTEMLER.index(yontem)
    goster = True

    print("""
    ------------------------------------------------------
     KONTROLLER
       y : yontem degistir (blur / mozaik / kapat)
       i : tespit kutularini goster / gizle
       s : maskelenmis kareyi kaydet (ciktilar/)
       q : cikis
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

        kare = ekrana_sigdir(kare, 760, 470)
        if kamera_mi:
            kare = cv2.flip(kare, 1)

        temiz, rapor = anonimlestir(kare, YONTEMLER[indeks])

        gosterim = temiz.copy()
        if goster:
            isaretle(gosterim, rapor["kutular"])
        bilgi_seridi(gosterim, YONTEMLER[indeks], rapor)
        cv2.imshow(PENCERE, gosterim)

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("y"):
            indeks = (indeks + 1) % len(YONTEMLER)
        elif tus == ord("i"):
            goster = not goster
        elif tus == ord("s"):
            kaydet(temiz, "kamera")
        if pencere_kapandi():
            break

    kap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye


def resim_sec():
    try:
        import tkinter as tk
        from tkinter import filedialog
        kok = tk.Tk()
        kok.withdraw()
        kok.attributes("-topmost", True)
        yol = filedialog.askopenfilename(
            title="Maskelenecek resmi secin",
            filetypes=[("Resim", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tumu", "*.*")])
        kok.destroy()
        return yol
    except Exception:
        return input("  Resim dosyasinin yolu: ").strip().strip('"')


def resmi_oku(yol):
    try:
        veri = np.fromfile(yol, dtype=np.uint8)
        return cv2.imdecode(veri, cv2.IMREAD_COLOR)
    except Exception:
        return None


def calistir_resim(yol=None, yontem="blur"):
    if not yol:
        yol = resim_sec()
    if not yol:
        print("[!] Resim secilmedi.")
        return
    resim = resmi_oku(yol)
    if resim is None:
        print("[!] Resim okunamadi: " + yol)
        return

    kutular = tespit_et(resim)
    rapor = {"yuz": len(kutular["yuz"]), "plaka": len(kutular["plaka"])}
    print("  Resim: {}  ({}x{})".format(os.path.basename(yol),
                                        resim.shape[1], resim.shape[0]))
    print("  Bulunan -> yuz: {}   plaka adayi: {}".format(rapor["yuz"], rapor["plaka"]))

    indeks = YONTEMLER.index(yontem)
    goster = True
    print("""
    ------------------------------------------------------
     KONTROLLER
       y : yontem degistir (blur / mozaik / kapat)
       i : tespit kutularini goster / gizle
       s : maskelenmis resmi TAM BOYUTTA kaydet (ciktilar/)
       q : cikis
    ------------------------------------------------------
    """)

    while True:
        temiz = maskele(resim, kutular, YONTEMLER[indeks])

        gosterim = ekrana_sigdir(temiz)
        olcek = gosterim.shape[1] / temiz.shape[1]
        gosterim = gosterim.copy()
        if goster:
            isaretle(gosterim, kutular, olcek)
        bilgi_seridi(gosterim, YONTEMLER[indeks], rapor)
        cv2.imshow(PENCERE, gosterim)

        tus = cv2.waitKey(50) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("y"):
            indeks = (indeks + 1) % len(YONTEMLER)
        elif tus == ord("i"):
            goster = not goster
        elif tus == ord("s"):
            kaydet(temiz, "resim")
        if pencere_kapandi():
            break

    cv2.destroyAllWindows()

    cv2.waitKey(1)  # mac'te pencere kapansin diye


def ornek_sahne():
    ornek = np.full((300, 800, 3), 60, dtype=np.uint8)
    for x in [60, 300, 540]:
        cv2.rectangle(ornek, (x, 100), (x + 180, 210), (110, 110, 120), -1)
        cv2.rectangle(ornek, (x + 40, 170), (x + 140, 196), (240, 240, 240), -1)
        cv2.putText(ornek, "34 ABC 12", (x + 44, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1)
    return ornek


def yontem_karsilastir():
    ornek = ornek_sahne()
    parcalar = [ornek.copy()]
    cv2.putText(parcalar[0], "ORIJINAL", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    for yontem, ad in [("blur", "BULANIKLASTIRMA"), ("mozaik", "PIKSELLESTIRME"),
                       ("kapat", "DUZ KAPATMA")]:
        maskeli, rapor = anonimlestir(ornek, yontem, yuz=False, plaka=True)
        cv2.putText(maskeli, ad, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
        cv2.putText(maskeli, "{} bolge maskelendi".format(rapor["plaka"]), (10, 290),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 2)
        parcalar.append(maskeli)

    print("=" * 62)
    print(" KVKK MASKELEME YONTEMLERI")
    print("=" * 62)
    print("  blur   : dogal gorunur, hafif uygulanirsa geri alinabilir")
    print("  mozaik : maskelendigi belli olur, guvenli")
    print("  kapat  : geri dondurulemez, en guvenli")
    print("\n[i] Kapatmak icin bir tusa basin.")

    cv2.imshow("Ders 18 - Maskeleme yontemleri", ekrana_sigdir(np.vstack(parcalar)))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye


if __name__ == "__main__":
    print("""
    ======================================================
     DERS 18 - KVKK MASKELEME
    ------------------------------------------------------
       1 : Canli kamera
       2 : Bilgisayardan resim sec
       3 : Yontem karsilastirmasi (yapay plaka sahnesi)
    ======================================================
    """)
    secim = input("  Seciminiz (1/2/3): ").strip()

    if secim == "1":
        calistir_video(0)
    elif secim == "2":
        calistir_resim()
    else:
        yontem_karsilastir()
