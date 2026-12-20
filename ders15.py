# ders15.py - kontur, bounding box, centroid ve alan filtresi (hocada _15_Ders.py)
# Esikleme + morfoloji sonrasi findContours ile nesneleri buluyorum.
# Alan filtresi: en buyuk gurultuden buyuk, en kucuk nesneden kucuk olmali.
# Merkez (centroid) momentlerden: cx = m10/m00, cy = m01/m00
# Kapatmak icin herhangi bir tus.

import cv2
import numpy as np


def sahne_uret():
    g = np.full((360, 520, 3), 30, dtype=np.uint8)

    cv2.rectangle(g, (60, 70), (190, 200), (80, 200, 90), -1)
    cv2.circle(g, (300, 130), 58, (90, 160, 230), -1)
    cv2.rectangle(g, (390, 90), (470, 175), (200, 120, 80), -1)
    cv2.circle(g, (150, 285), 34, (170, 90, 200), -1)

    np.random.seed(11)
    for _ in range(120):
        x, y = np.random.randint(0, 520), np.random.randint(0, 360)
        cv2.circle(g, (x, y), np.random.randint(1, 4),
                   (200, 200, 200), -1)
    return g


ASGARI_ALAN = 800


def nesneleri_bul(kare, asgari_alan=ASGARI_ALAN):
    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    gri = cv2.GaussianBlur(gri, (5, 5), 0)

    _, maske = cv2.threshold(gri, 60, 255, cv2.THRESH_BINARY)

    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)

    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)

    nesneler = []
    for kontur in konturlar:
        alan = cv2.contourArea(kontur)

        if alan < asgari_alan:
            continue

        x, y, w, h = cv2.boundingRect(kontur)

        # agirlik merkezi: momentlerden. m00 = alan, 0 ise bolme hatasi olmasin diye atla
        M = cv2.moments(kontur)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        nesneler.append((x, y, w, h, alan, (cx, cy)))

    nesneler.sort(key=lambda n: n[4], reverse=True)
    return nesneler, maske, len(konturlar)


def ciz(kare, nesneler):
    g = kare.copy()
    for i, (x, y, w, h, alan, (cx, cy)) in enumerate(nesneler):
        cv2.rectangle(g, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(g, (cx, cy), 5, (0, 0, 255), -1)
        cv2.line(g, (cx - 12, cy), (cx + 12, cy), (0, 0, 255), 1)
        cv2.line(g, (cx, cy - 12), (cx, cy + 12), (0, 0, 255), 1)
        etiket = f"#{i}  alan:{int(alan)}"
        ey = y if y >= 22 else y + 22
        cv2.rectangle(g, (x, ey - 22), (x + len(etiket) * 8 + 6, ey), (0, 255, 0), -1)
        cv2.putText(g, etiket, (x + 3, ey - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 1)
        cv2.putText(g, f"en/boy:{w / h:.2f}", (x + 3, y + h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 0), 1)
    return g


if __name__ == "__main__":
    kare = cv2.imread("resim/ornek.jpg")
    if kare is None:
        kare = sahne_uret()
    kare = cv2.resize(kare, (520, 360))

    print("=" * 66)
    print(" ALAN FILTRESININ ONEMI")
    print("=" * 66)

    for esik in [0, 20, 50, 800, 5000]:
        nesneler, _, ham_adet = nesneleri_bul(kare, esik)
        print(f"  asgari_alan = {esik:>5}  ->  ham kontur: {ham_adet:>3}   "
              f"kabul edilen nesne: {len(nesneler):>2}")

    print("\n  -> Filtresiz her gurultu noktasi 'nesne' sayiliyor.")
    print("  -> Cok yuksek esikte gercek nesneler de eleniyor.")
    print("  -> Dogru deger, sahneye gore AYARLANIR:")
    print("     en buyuk gurultuden buyuk, en kucuk nesneden kucuk olmali.\n")

    nesneler, maske, _ = nesneleri_bul(kare)
    sonuc = ciz(kare, nesneler)

    print("=" * 66)
    print(" BULUNAN NESNELER  (alana gore buyukten kucuge)")
    print("=" * 66)
    for i, (x, y, w, h, alan, (cx, cy)) in enumerate(nesneler):
        print(f"  #{i}  kutu=({x:>3},{y:>3},{w:>3},{h:>3})  "
              f"alan={int(alan):>6}  merkez=({cx:>3},{cy:>3})  "
              f"en/boy={w / h:.2f}")

    print("\n[i] Daire kutularina dikkat: yapisan gurultu lekeleri kutuyu")
    print("    birkac piksel buyutur. Morfoloji + alan filtresi bile")
    print("    MUKEMMEL degildir; gercek sistemler bu payi tolere eder.")

    maske3 = cv2.cvtColor(maske, cv2.COLOR_GRAY2BGR)
    cv2.putText(maske3, "MORFOLOJI SONRASI MASKE", (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 2)
    cv2.putText(maske3, "(lekeler hala var -> alan filtresi sart)", (10, 350),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 255, 150), 1)
    cv2.putText(sonuc, f"{len(nesneler)} NESNE BULUNDU", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    print("\n[i] Kapatmak icin herhangi bir tusa basin.")
    cv2.imshow("Ders 15 - Kontur, Bounding Box, Centroid",
               np.hstack([maske3, sonuc]))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye
