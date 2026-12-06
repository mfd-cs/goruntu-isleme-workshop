# ders12.py - esikleme: sabit, Otsu, adaptif (hocada _12_ders.py)
# Deney: kameraya yazili bir kagit tut, ustune yandan isik dusur. 4 paneli karsilastir.
# Ust: orijinal | sabit esik     Alt: Otsu (otomatik) | adaptif
# Tuslar: w/s sabit esik, e/d blok boyutu, r/f sabit C, m GAUSSIAN <-> MEAN, q cikis

import cv2
import numpy as np

PENCERE = "Ders 12 - Adaptif Esikleme"
YEDEK_VIDEO = "video/ornek.mp4"  # hocada veri/video/ornek.mp4


def etiketle(g, metin, alt=""):
    r = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if len(g.shape) == 2 else g.copy()
    cv2.putText(r, metin, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 255, 255), 2)
    if alt:
        cv2.putText(r, alt, (8, 292), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (160, 255, 160), 1)
    return r


def calistir(kaynak=0):
    kap = cv2.VideoCapture(kaynak)
    kamera_mi = isinstance(kaynak, int)

    if not kap.isOpened():
        print("[!] Kaynak acilamadi, yedek video deneniyor...")
        kap = cv2.VideoCapture(YEDEK_VIDEO)
        kamera_mi = False
        if not kap.isOpened():
            print("[!] Goruntu kaynagi yok.")
            return

    sabit_esik = 127
    blok = 21      # adaptif esikte her pikselin bakilan komsuluk boyutu (tek sayi)
    sabit_c = 8    # yerel ortalamadan cikarilan sabit
    gauss_mi = True

    print("""
    ------------------------------------------------------
     DENEY: Kameraya yazili bir kagit tutun ve ustune
            yandan isik dusurun. Dort paneli karsilastirin.

     KONTROLLER
       w / s : sabit esik  (+/-)
       e / d : blok boyutu (+/-)
       r / f : sabit C     (+/-)
       m     : adaptif yontem (GAUSSIAN <-> MEAN)
       q     : cikis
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
                print("[!] Video okunamiyor, cikiliyor.")
                break

        kare = cv2.resize(kare, (400, 300))
        if kamera_mi:
            kare = cv2.flip(kare, 1)

        gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
        gri = cv2.GaussianBlur(gri, (5, 5), 0)  # gurultu esikte noktacik yapmasin

        # sabit esik: her yerde ayni sayi. yandan isikta golgeli taraf tamamen siyah olur
        _, sabit = cv2.threshold(gri, sabit_esik, 255, cv2.THRESH_BINARY)

        # Otsu: histogramdaki iki tepeyi en iyi ayiran esigi kendisi buluyor (0 verilen deger yok sayilir)
        # ama yine TEK esik -> dengesiz isikta yetmez
        otsu_deger, otsu = cv2.threshold(gri, 0, 255,
                                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # adaptif: her piksel icin esik = komsulugun (blok x blok) ortalamasi - C
        # isik degisse de yazi kendi cevresinden koyu oldugu surece okunur
        b = blok if blok % 2 == 1 else blok + 1
        yontem = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if gauss_mi else cv2.ADAPTIVE_THRESH_MEAN_C
        adaptif = cv2.adaptiveThreshold(
            gri, 255,
            yontem,
            cv2.THRESH_BINARY,
            b, sabit_c
        )

        yontem_adi = "GAUSSIAN" if gauss_mi else "MEAN"
        ust = np.hstack([
            etiketle(kare, "ORIJINAL"),
            etiketle(sabit, "SABIT ESIK", f"esik = {sabit_esik}"),
        ])
        alt_sira = np.hstack([
            etiketle(otsu, "OTSU (otomatik)", f"secilen esik = {otsu_deger:.0f}"),
            etiketle(adaptif, f"ADAPTIF {yontem_adi}", f"blok={b}  C={sabit_c}"),
        ])
        cv2.imshow(PENCERE, np.vstack([ust, alt_sira]))  # 2x2 panel

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("w"):
            sabit_esik = min(255, sabit_esik + 5)
        elif tus == ord("s"):
            sabit_esik = max(0, sabit_esik - 5)
        elif tus == ord("e"):
            blok = min(101, blok + 2)
        elif tus == ord("d"):
            blok = max(3, blok - 2)
        elif tus == ord("r"):
            sabit_c = min(50, sabit_c + 1)
        elif tus == ord("f"):
            sabit_c = max(-20, sabit_c - 1)
        elif tus == ord("m"):
            gauss_mi = not gauss_mi

        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break

    kap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye


if __name__ == "__main__":
    calistir(0)
