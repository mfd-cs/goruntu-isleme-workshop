# ders14.py - HSV renk maskesi + morfoloji, canli (hocada _14_Ders.py)
# Kaydiricilarla H/S/V araligini ayarliyorum, p ile ekran ortasindaki cismin rengini ogreniyorum.
# Kirmizi H ekseninde 0/179 sinirinda -> H alt > H ust ise iki aralik birlestiriliyor.
# Renk ogrenirken H ortalamasi dairesel aliniyor (179 ile 1 birbirine yakin).
# Tuslar: p rengi ogren, m morfoloji ac/kapa, q cikis

import cv2
import numpy as np

PENCERE = "Ders 14 - Renk Maskesi + Morfoloji"
AYAR = "Ayarlar"
YEDEK_VIDEO = "video/ornek.mp4"


def bos(x):
    pass


def kaydirici_penceresi(ad=AYAR):
    cv2.namedWindow(ad, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ad, 420, 300)
    for etiket, baslangic, azami in [
        ("H alt", 35, 179), ("H ust", 85, 179),
        ("S alt", 70, 255), ("S ust", 255, 255),
        ("V alt", 60, 255), ("V ust", 255, 255),
        ("Cekirdek", 5, 21),
    ]:
        cv2.createTrackbar(etiket, ad, baslangic, azami, bos)
    return ad


def kaydirici_oku(ad):
    g = lambda e: cv2.getTrackbarPos(e, ad)
    alt = np.array([g("H alt"), g("S alt"), g("V alt")])
    ust = np.array([g("H ust"), g("S ust"), g("V ust")])
    k = max(1, g("Cekirdek"))
    if k % 2 == 0:
        k += 1
    return alt, ust, k


def kaydirici_yaz(ad, alt, ust):
    for etiket, deger in zip(["H alt", "S alt", "V alt"], alt):
        cv2.setTrackbarPos(etiket, ad, int(deger))
    for etiket, deger in zip(["H ust", "S ust", "V ust"], ust):
        cv2.setTrackbarPos(etiket, ad, int(deger))


def renk_maskesi(hsv, alt, ust):
    if alt[0] <= ust[0]:
        return cv2.inRange(hsv, alt, ust)
    ust_uc = cv2.inRange(hsv, np.array([alt[0], alt[1], alt[2]]),
                         np.array([179, ust[1], ust[2]]))
    alt_uc = cv2.inRange(hsv, np.array([0, alt[1], alt[2]]),
                         np.array([ust[0], ust[1], ust[2]]))
    return cv2.bitwise_or(ust_uc, alt_uc)


def renk_ogren(hsv, merkez_kutu=30):
    h, w = hsv.shape[:2]
    cy, cx = h // 2, w // 2
    parca = hsv[cy - merkez_kutu:cy + merkez_kutu,
                cx - merkez_kutu:cx + merkez_kutu].reshape(-1, 3).astype(np.float64)

    # OpenCV'de H 0-179 (derece/2). dairesel ortalama: 178 ile 2'nin ortalamasi 0 olmali, 90 degil
    aci = np.deg2rad(parca[:, 0] * 2.0)
    ort_aci = np.arctan2(np.sin(aci).mean(), np.cos(aci).mean())
    ort_h = (np.rad2deg(ort_aci) / 2.0) % 180

    ort_s = parca[:, 1].mean()
    ort_v = parca[:, 2].mean()

    h_alt = int(round(ort_h - 12)) % 180
    h_ust = int(round(ort_h + 12)) % 180
    s_alt = int(np.clip(max(60, ort_s - 70), 0, 255))
    v_alt = int(np.clip(max(50, ort_v - 80), 0, 255))

    alt = np.array([h_alt, s_alt, v_alt])
    ust = np.array([h_ust, 255, 255])

    if ort_s < 60 or ort_v < 50:
        print("  [!] Cisim cok soluk ya da karanlik: renk tonu (H) guvenilmez olabilir.")
    return alt, ust


def parca_delik_say(maske):
    _, hiyerarsi = cv2.findContours(maske, cv2.RETR_CCOMP,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if hiyerarsi is None:
        return 0, 0
    ebeveyn = hiyerarsi[0][:, 3]
    return int((ebeveyn == -1).sum()), int((ebeveyn != -1).sum())


def etiketle(g, metin, alt_metin=""):
    r = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) if len(g.shape) == 2 else g.copy()
    cv2.putText(r, metin, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 255, 255), 2)
    if alt_metin:
        cv2.putText(r, alt_metin, (8, r.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 255, 160), 1)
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

    ayar = kaydirici_penceresi()
    morfoloji_acik = True

    print("""
    ------------------------------------------------------
     KONTROLLER
       p : ekran ortasindaki cismin rengini OGREN
       m : morfolojiyi ac / kapa   (farki gorun!)
       q : cikis
     Kaydiricilarla H/S/V araligini ince ayar yapabilirsiniz.
     H alt > H ust ise (kirmizi icin) iki aralik birlestirilir.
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

        kare = cv2.resize(kare, (420, 320))
        if kamera_mi:
            kare = cv2.flip(kare, 1)

        hsv = cv2.cvtColor(kare, cv2.COLOR_BGR2HSV)
        alt, ust, k = kaydirici_oku(ayar)

        ham = renk_maskesi(hsv, alt, ust)

        if morfoloji_acik:
            cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            temiz = cv2.morphologyEx(ham, cv2.MORPH_OPEN, cekirdek)
            temiz = cv2.morphologyEx(temiz, cv2.MORPH_CLOSE, cekirdek)
        else:
            temiz = ham.copy()

        ham_p, ham_d = parca_delik_say(ham)
        temiz_p, temiz_d = parca_delik_say(temiz)

        sonuc = cv2.bitwise_and(kare, kare, mask=temiz)

        h, w = kare.shape[:2]
        gosterim = kare.copy()
        cv2.rectangle(gosterim, (w // 2 - 30, h // 2 - 30),
                      (w // 2 + 30, h // 2 + 30), (255, 255, 255), 2)
        cv2.putText(gosterim, "p ile rengi ogren", (w // 2 - 78, h // 2 + 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        ust_sira = np.hstack([
            etiketle(gosterim, "1. KAMERA", f"HSV {alt.tolist()} - {ust.tolist()}"),
            etiketle(ham, "2. HAM MASKE (inRange)", f"{ham_p} parca, {ham_d} delik"),
        ])
        alt_sira = np.hstack([
            etiketle(temiz, f"3. MORFOLOJI ({'ACIK' if morfoloji_acik else 'KAPALI'}) k={k}",
                     f"{temiz_p} parca, {temiz_d} delik"),
            etiketle(sonuc, "4. SONUC", "maske orijinale uygulandi"),
        ])

        cv2.imshow(PENCERE, np.vstack([ust_sira, alt_sira]))

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("p"):
            yeni_alt, yeni_ust = renk_ogren(hsv)
            kaydirici_yaz(ayar, yeni_alt, yeni_ust)
            sarmal = "  (kirmizi: iki aralik)" if yeni_alt[0] > yeni_ust[0] else ""
            print(f"  [✓] Renk ogrenildi -> alt={yeni_alt.tolist()}  "
                  f"ust={yeni_ust.tolist()}{sarmal}")
        elif tus == ord("m"):
            morfoloji_acik = not morfoloji_acik
            print(f"  Morfoloji: {'ACIK' if morfoloji_acik else 'KAPALI'}")

        if (cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1 or
                cv2.getWindowProperty(ayar, cv2.WND_PROP_VISIBLE) < 1):
            break

    kap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye


if __name__ == "__main__":
    calistir(0)
