# ders10.py - canli gurultu temizleme (hocada _10_ders.py)
# Kameradan (yoksa video/ornek.mp4) kare alip secilen filtreyi uyguluyorum.
# 3 panel: orijinal | filtreli | filtrenin sildigi (fark, 6 kat parlatilmis)
# Keskinlik olcusu: Laplacian varyansi (bulaniklastikca duser).
# Tuslar: 1 yok, 2 ortalama, 3 gauss, 4 medyan, 5 bilateral, + / - cekirdek, q cikis

import time

import cv2
import numpy as np

PENCERE = "Ders 10 - Canli Gurultu Temizleme"
YEDEK_VIDEO = "video/ornek.mp4"  # hocada veri/video/ornek.mp4


def keskinlik_olc(bgr):
    # Laplacian 2. turev -> kenarlarda buyuk deger. varyansi buyukse goruntu keskin
    # (odak/bulaniklik olcmek icin yaygin yontem)
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gri, cv2.CV_64F).var()


def filtre_uygula(kare, filtre, k):
    if filtre == "ortalama":
        return cv2.blur(kare, (k, k))
    if filtre == "gauss":
        return cv2.GaussianBlur(kare, (k, k), 0)
    if filtre == "medyan":
        return cv2.medianBlur(kare, k)
    if filtre == "bilateral":
        # kenar koruyan: hem yakin hem renkce benzer pikselleri ortalar,
        # kenarin obur tarafindaki farkli renkli pikselleri katmaz. en yavas olani
        return cv2.bilateralFilter(kare, k, 75, 75)
    return kare.copy()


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

    filtre = "yok"
    cekirdek = 5

    onceki_zaman = time.perf_counter()
    fps = 0.0

    print("""
    ------------------------------------------------------
     KONTROLLER
       1 : filtre yok        2 : ortalama (blur)
       3 : gauss             4 : medyan
       5 : bilateral (kenar koruyan)
       + / - : cekirdek boyutu
       q : cikis
    ------------------------------------------------------
    """)

    while True:
        ok, kare = kap.read()
        if not ok:
            if kamera_mi:
                print("[!] Kameradan kare alinamadi, cikiliyor.")
                break
            kap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # video bitti -> basa sar
            ok, kare = kap.read()
            if not ok:
                print("[!] Video okunamiyor, cikiliyor.")
                break

        kare = cv2.resize(kare, (420, 320))
        if kamera_mi:
            kare = cv2.flip(kare, 1)

        k = cekirdek if cekirdek % 2 == 1 else cekirdek + 1  # cekirdek tek sayi olmali

        temiz = filtre_uygula(kare, filtre, k)

        # filtrenin sildigi kisim. 6 kat parlatiyorum ki gorulsun
        # burada kenarlar gorunuyorsa filtre detay da siliyor demek
        fark = cv2.absdiff(kare, temiz)
        fark = cv2.convertScaleAbs(fark, alpha=6.0)

        keskin_orj = keskinlik_olc(kare)
        keskin_temiz = keskinlik_olc(temiz)

        # FPS: iki kare arasi sure. 0.9/0.1 ile yumusatiyorum (ustel ortalama) yoksa sayi titrer
        simdi = time.perf_counter()
        anlik_fps = 1.0 / max(simdi - onceki_zaman, 1e-6)
        onceki_zaman = simdi
        fps = anlik_fps if fps == 0 else 0.9 * fps + 0.1 * anlik_fps

        cv2.putText(kare, "ORIJINAL", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
        cv2.putText(kare, f"keskinlik: {keskin_orj:.0f}", (10, 310),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 2)

        cv2.putText(temiz, f"{filtre.upper()}  k={k}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(temiz, f"FPS: {fps:.0f}", (320, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 120), 2)
        cv2.putText(temiz, f"keskinlik: {keskin_temiz:.0f}", (10, 310),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 2)

        cv2.putText(fark, "FILTRENIN SILDIGI", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(fark, "(kenarlar gorunuyorsa detay kaybi var)",
                    (10, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        cv2.imshow(PENCERE, np.hstack([kare, temiz, fark]))

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("1"):
            filtre = "yok"
        elif tus == ord("2"):
            filtre = "ortalama"
        elif tus == ord("3"):
            filtre = "gauss"
        elif tus == ord("4"):
            filtre = "medyan"
        elif tus == ord("5"):
            filtre = "bilateral"
        elif tus in (ord("+"), ord("=")):  # = tusu: shift'e basmadan + icin
            cekirdek = min(31, cekirdek + 2)
        elif tus == ord("-"):
            cekirdek = max(3, cekirdek - 2)

        # pencere carpidan kapatildiysa cik
        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break

    kap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye


if __name__ == "__main__":
    calistir(0)
