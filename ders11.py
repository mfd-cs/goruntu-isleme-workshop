# ders11.py - kenar bulma: neden once bulaniklastiriyoruz, Sobel, Canny esikleri (hocada _11_ders.py)
# 1. panel: gurultulu goruntude Canny bulaniksiz vs Gauss sonrasi
# 2. panel: Sobel X (dikey kenar), Sobel Y (yatay kenar), buyukluk
# 3. panel: 4 farkli Canny esik cifti
# Her pencereyi kapatmak icin herhangi bir tus.

import cv2
import numpy as np


def test_gorseli():
    # farkli parlaklikta sekiller (zemine gore kontrast +160, +90, +55, +32, +18) + gurultu
    rng = np.random.default_rng(42)

    g = np.full((300, 400), 40, dtype=np.uint8)
    cv2.rectangle(g, (30, 40), (130, 150), 200, -1)
    cv2.circle(g, (220, 95), 55, 130, -1)
    cv2.rectangle(g, (300, 40), (380, 150), 95, -1)
    cv2.circle(g, (90, 225), 45, 72, -1)
    cv2.ellipse(g, (230, 225), (70, 38), 0, 0, 360, 58, -1)
    cv2.line(g, (0, 282), (400, 282), 240, 3)

    gurultu = rng.normal(0, 12, g.shape).astype(np.float32)
    return np.clip(g.astype(np.float32) + gurultu, 0, 255).astype(np.uint8)


def etiketle(gri, metin, alt_metin=""):
    g = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR) if len(gri.shape) == 2 else gri.copy()
    cv2.putText(g, metin, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 255, 255), 2)
    if alt_metin:
        cv2.putText(g, alt_metin, (8, 44), cv2.FONT_HERSHEY_SIMPLEX,
                    0.48, (150, 255, 150), 1)
    return g


if __name__ == "__main__":
    gri = cv2.imread("resim/ornek.jpg", cv2.IMREAD_GRAYSCALE)  # hocada veri/resim/ornek.jpg
    if gri is None:
        gri = test_gorseli()
    gri = cv2.resize(gri, (400, 300))

    canny_bulaniksiz = cv2.Canny(gri, 80, 160)

    # Canny kendi icinde bulaniklastirma yapmiyor -> gurultuyu kenar saniyor
    bulanik = cv2.GaussianBlur(gri, (5, 5), 0)
    canny_bulanikli = cv2.Canny(bulanik, 80, 160)

    print("=" * 64)
    print(" BULANIKLASTIRMANIN ETKISI")
    print("=" * 64)
    print(f"  Bulaniklastirmadan  : {np.count_nonzero(canny_bulaniksiz):>7,} kenar pikseli")
    print(f"  Bulaniklastirdiktan : {np.count_nonzero(canny_bulanikli):>7,} kenar pikseli")
    print("  -> Aradaki fark, kenar sanilan GURULTU'dur.")
    print("  -> cv2.Canny kendi icinde bulaniklastirma YAPMAZ!")

    panel1 = np.hstack([
        etiketle(gri, "1. ORIJINAL (gurultulu)"),
        etiketle(canny_bulaniksiz, "2. CANNY (bulaniksiz) - KIRLI"),
        etiketle(bulanik, "3. GAUSS BULANIK"),
        etiketle(canny_bulanikli, "4. CANNY (bulanikli) - TEMIZ"),
    ])
    cv2.imshow("Ders 11 - Neden once bulaniklastiriyoruz?", panel1)
    print("\n[i] Devam icin bir tusa basin...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye

    # Sobel: yonlu turev. (1,0) x yonunde -> dikey kenarlar, (0,1) y yonunde -> yatay kenarlar
    # CV_64F: turev negatif cikabilir, uint8 olsa negatifler 0'a kirpilir (yarisi kaybolur)
    sobel_x = cv2.Sobel(bulanik, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(bulanik, cv2.CV_64F, 0, 1, ksize=3)

    # gostermek icin mutlak deger + 0-255 (convertScaleAbs)
    sx = cv2.convertScaleAbs(sobel_x)
    sy = cv2.convertScaleAbs(sobel_y)
    buyukluk = cv2.convertScaleAbs(np.sqrt(sobel_x ** 2 + sobel_y ** 2))  # gradyan buyuklugu

    panel2 = np.hstack([
        etiketle(bulanik, "GIRDI"),
        etiketle(sx, "SOBEL X (dikey kenar)"),
        etiketle(sy, "SOBEL Y (yatay kenar)"),
        etiketle(buyukluk, "BUYUKLUK sqrt(x2+y2)"),
    ])
    print("[i] Sobel X dikey cizgileri, Sobel Y yatay cizgileri yakalar.")
    print("[i] Dairede her iki yon de vardir: X yanlarini, Y ust-altini gorur.")
    cv2.imshow("Ders 11 - Sobel yonlu turev", panel2)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)

    # Canny iki esik: ust esigi gecen kesin kenar, alt-ust arasi sadece kesin kenara bagliysa kenar
    esikler = [(20, 60), (50, 150), (100, 200), (180, 300)]
    parcalar = []

    print("\n" + "=" * 64)
    print(" CANNY ESIK DEGERLERI")
    print("=" * 64)
    for alt, ust in esikler:
        e = cv2.Canny(bulanik, alt, ust)
        adet = np.count_nonzero(e)
        print(f"  ({alt:3}, {ust:3})  ->  {adet:>6,} kenar pikseli")
        parcalar.append(etiketle(e, f"({alt}, {ust})", f"{adet:,} piksel"))

    print("\n  Dusuk esik  -> cok kenar, gurultu de dahil")
    print("  Yuksek esik -> az kenar, zayif kenarlar kaybolur")
    print("  Kural: alt ~ ust / 2")
    print("  Test goruntusunde nesnelerin zemine gore kontrasti:")
    print("  +160, +90, +55, +32, +18  -> esik arttikca EN ZAYIFTAN baslayarak kaybolurlar.")
    cv2.imshow("Ders 11 - Canny esik karsilastirmasi", np.hstack(parcalar))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
