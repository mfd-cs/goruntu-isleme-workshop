# ders13.py - morfolojik islemler: asinma, genisleme, acma, kapama (hocada _13_Ders.py)
# Bilerek bozuk bir maske uretiyorum (disarida lekeler, icinde delikler, ortada catlak)
# ve her islemden sonra parca/delik sayisina bakiyorum. Ideal: 1 parca, 0 delik.
# Recete: once ACMA (lekeleri sil) sonra KAPAMA (delik ve catlagi doldur).
# Kapatmak icin herhangi bir tus.

import cv2
import numpy as np


def sorunlu_maske():
    rng = np.random.default_rng(7)

    m = np.zeros((300, 380), dtype=np.uint8)

    cv2.rectangle(m, (70, 70), (300, 230), 255, -1)

    for (x, y, r) in [(120, 120, 5), (220, 160, 6), (260, 105, 4),
                      (150, 195, 3), (250, 200, 5)]:
        cv2.circle(m, (x, y), r, 0, -1)

    adet = 0
    while adet < 60:
        x, y = int(rng.integers(5, 375)), int(rng.integers(5, 295))
        if 55 < x < 315 and 55 < y < 245:
            continue
        cv2.circle(m, (x, y), int(rng.integers(1, 3)), 255, -1)
        adet += 1

    cv2.line(m, (185, 70), (185, 230), 0, 3)
    return m


def etiketle(gri, metin, alt="", alt2=""):
    g = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)
    cv2.putText(g, metin, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 255, 255), 2)
    serit = np.full((40, g.shape[1], 3), 45, dtype=np.uint8)
    if alt:
        cv2.putText(serit, alt, (8, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (150, 255, 150), 1)
    if alt2:
        cv2.putText(serit, alt2, (8, 33), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (210, 210, 210), 1)
    return np.vstack([g, serit])


def nesne_say(maske):
    # RETR_CCOMP: 2 seviye hiyerarsi. ebeveyni olmayan = parca, ebeveyni olan = delik
    _, hiyerarsi = cv2.findContours(maske, cv2.RETR_CCOMP,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if hiyerarsi is None:
        return 0, 0
    ebeveyn = hiyerarsi[0][:, 3]
    parca = int((ebeveyn == -1).sum())
    delik = int((ebeveyn != -1).sum())
    return parca, delik


def ozet(maske):
    p, d = nesne_say(maske)
    return f"{p} parca, {d} delik"


if __name__ == "__main__":
    maske = sorunlu_maske()

    k_kucuk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_buyuk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    # asinma: beyaz kuculur (lekeler gider), genisleme: beyaz buyur (delikler kapanir)
    asinma = cv2.erode(maske, k_kucuk, iterations=1)
    genisleme = cv2.dilate(maske, k_kucuk, iterations=1)

    # acma = asinma + genisleme (disaridaki kucuk lekeleri siler)
    # kapama = genisleme + asinma (icerideki delik ve catlaklari doldurur)
    acma = cv2.morphologyEx(maske, cv2.MORPH_OPEN, k_kucuk)
    kapama = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, k_buyuk)

    recete = cv2.morphologyEx(maske, cv2.MORPH_OPEN, k_kucuk)
    recete = cv2.morphologyEx(recete, cv2.MORPH_CLOSE, k_buyuk)

    print("=" * 64)
    print(" MORFOLOJIK ISLEMLER - PARCA ve DELIK SAYISI")
    print("=" * 64)
    print("  (Ideal sonuc: 1 parca, 0 delik.)\n")
    for ad, m in [("Orijinal maske", maske), ("Asinma 5x5", asinma),
                  ("Genisleme 5x5", genisleme), ("Acma 5x5", acma),
                  ("Kapama 13x13", kapama), ("RECETE (acma+kapama)", recete)]:
        p, d = nesne_say(m)
        print(f"  {ad:24} -> {p:>3} parca  {d:>2} delik   "
              f"beyaz oran: %{100 * m.mean() / 255:5.1f}")

    ust = np.hstack([
        etiketle(maske, "1. HAM MASKE", ozet(maske), "lekeler + delikler + catlak"),
        etiketle(asinma, "2. ASINMA 5x5", ozet(asinma), "lekeler gitti, delikler buyudu"),
        etiketle(genisleme, "3. GENISLEME 5x5", ozet(genisleme), "delikler kuculdu, lekeler buyudu"),
    ])
    alt_sira = np.hstack([
        etiketle(acma, "4. ACMA 5x5", ozet(acma), "disarisi temiz, catlak duruyor"),
        etiketle(kapama, "5. KAPAMA 13x13", ozet(kapama), "icerisi dolu, lekeler duruyor"),
        etiketle(recete, "6. ACMA + KAPAMA", ozet(recete), "HEDEF"),
    ])

    print("\n[i] Acma tek basina catlagi, kapama tek basina lekeleri cozemez.")
    print("[i] 6. panel, 5. haftada kullanacagimiz standart recetedir.")
    print("[i] Kapatmak icin herhangi bir tusa basin.")
    cv2.imshow("Ders 13 - Morfolojik Islemler", np.vstack([ust, alt_sira]))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye
