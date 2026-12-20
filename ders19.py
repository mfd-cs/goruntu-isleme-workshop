# ders19.py - su ustu hedef tespiti: renk, hareket (MOG2) ve ikisinin kesisimi (hocada _19_Ders.py)
# Su rengini alt bolgeden ogreniyorum (ortalama +- 2.2 std, HSV), su olmayan her sey hedef adayi.
# Gunes parlamasi (V > 238) ve ufuk ustu maskeden siliniyor.
# Hareket maskesi arka plan cikarma (MOG2) ile. Kesisim = renkle bulunan ve hareket eden parcalar.
# Kaynak yoksa sentetik deniz sahnesi.
# Tuslar: 1 renk, 2 hareket, 3 kesisim, o su rengini yeniden ogren, u/j ufuk, q cikis

import cv2
import numpy as np

PENCERE = "Ders 19 - Su Ustu Hedef Tespiti"


def dengele(kare):
    lab = cv2.cvtColor(kare, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def ufuk_ustunu_sil(maske, ufuk_orani):
    maske[:int(maske.shape[0] * ufuk_orani), :] = 0
    return maske


def su_rengini_ogren(kare, alt_oran=0.62):
    h, w = kare.shape[:2]
    su_bolgesi = dengele(kare)[int(h * alt_oran):, :]
    hsv = cv2.cvtColor(su_bolgesi, cv2.COLOR_BGR2HSV)

    piksel = hsv.reshape(-1, 3).astype(np.float64)
    ort = piksel.mean(axis=0)
    std = piksel.std(axis=0)

    # su rengi araligi: ortalama +- 2.2 std (H 0-179, S ve V 0-255 sinirlarina kirpiliyor)
    alt = np.clip(ort - 2.2 * std, [0, 0, 0], [179, 255, 255])
    ust = np.clip(ort + 2.2 * std, [0, 0, 0], [179, 255, 255])
    return alt.astype(np.uint8), ust.astype(np.uint8)


def hedef_maskesi_renk(kare, su_alt, su_ust, ufuk_orani=0.40, parlama_esigi=238):
    hsv = cv2.cvtColor(dengele(kare), cv2.COLOR_BGR2HSV)

    su_maskesi = cv2.inRange(hsv, su_alt, su_ust)
    hedef = cv2.bitwise_not(su_maskesi)

    _, parlama = cv2.threshold(hsv[:, :, 2], parlama_esigi, 255,
                               cv2.THRESH_BINARY)
    parlama = cv2.dilate(parlama, np.ones((5, 5), np.uint8), iterations=2)
    hedef = cv2.bitwise_and(hedef, cv2.bitwise_not(parlama))

    hedef = ufuk_ustunu_sil(hedef, ufuk_orani)

    hedef = cv2.morphologyEx(
        hedef, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=2)
    hedef = cv2.morphologyEx(
        hedef, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    return hedef, parlama


def arkaplan_cikarici():
    return cv2.createBackgroundSubtractorMOG2(
        history=320, varThreshold=42, detectShadows=False)


def hedef_maskesi_hareket(cikarici, kare, ufuk_orani=0.40):
    maske = cikarici.apply(kare)
    maske = ufuk_ustunu_sil(maske, ufuk_orani)
    maske = cv2.morphologyEx(
        maske, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=2)
    maske = cv2.morphologyEx(
        maske, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return maske


def kesisim_maskesi(renk_maske, hareket_maske, asgari_hareket=30):
    adet, etiketler = cv2.connectedComponents(renk_maske)
    if adet <= 1:
        return np.zeros_like(renk_maske)

    hareketli = etiketler[hareket_maske > 0]
    sayilar = np.bincount(hareketli, minlength=adet)

    tutulacak = np.where(sayilar >= asgari_hareket)[0]
    tutulacak = tutulacak[tutulacak != 0]
    return np.isin(etiketler, tutulacak).astype(np.uint8) * 255


def hedefleri_bul(maske, asgari_alan=550, azami_en_boy=6.0):
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    hedefler = []
    for kontur in konturlar:
        alan = cv2.contourArea(kontur)
        if alan < asgari_alan:
            continue

        x, y, w, h = cv2.boundingRect(kontur)
        if h == 0 or w == 0:
            continue

        oran = max(w / h, h / w)
        if oran > azami_en_boy:
            continue

        doluluk = alan / (w * h)
        if doluluk < 0.22:
            continue

        M = cv2.moments(kontur)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        hedefler.append({"kutu": (x, y, w, h), "merkez": (cx, cy),
                         "alan": alan, "doluluk": doluluk})

    hedefler.sort(key=lambda t: t["alan"], reverse=True)
    return hedefler


def deniz_sahnesi(kare_no, gen=640, yuk=400):
    g = np.zeros((yuk, gen, 3), dtype=np.uint8)

    g[:int(yuk * 0.38)] = (185, 168, 150)
    g[int(yuk * 0.38):] = (120, 95, 60)

    rng = np.random.default_rng(kare_no)
    for _ in range(320):
        x = int(rng.integers(0, gen))
        y = int(rng.integers(int(yuk * 0.38), yuk))
        cv2.line(g, (x, y), (x + int(rng.integers(4, 16)), y), (150, 125, 88), 1)

    for i in range(26):
        x = int(gen * 0.72 + 22 * np.sin(kare_no * 0.14 + i))
        y = int(yuk * 0.5 + i * 7)
        cv2.circle(g, (x, y), int(rng.integers(3, 9)), (250, 250, 248), -1)

    tx = int((kare_no * 3.2) % (gen + 160)) - 80
    ty = int(yuk * 0.58)
    if -80 < tx < gen:
        cv2.rectangle(g, (tx, ty), (tx + 74, ty + 30), (48, 48, 52), -1)
        pts = np.array([[tx, ty], [tx + 74, ty], [tx + 62, ty - 20],
                        [tx + 16, ty - 20]], np.int32)
        cv2.fillPoly(g, [pts], (235, 235, 232))
        cv2.line(g, (tx - 40, ty + 30), (tx, ty + 26), (200, 195, 190), 3)
    return g


def kucuk_panel(m, ad):
    k = cv2.cvtColor(cv2.resize(m, (320, 200)), cv2.COLOR_GRAY2BGR)
    cv2.putText(k, ad, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (0, 255, 255), 1)
    return k


def calistir(kaynak=None):
    kap = None
    kamera_mi = isinstance(kaynak, int)
    if kaynak is not None:
        kap = cv2.VideoCapture(kaynak)
        if not kap.isOpened():
            print("[!] Kaynak acilamadi, benzetim sahnesine geciliyor.")
            kap = None

    cikarici = arkaplan_cikarici()
    su_alt = su_ust = None
    kip = "renk"
    ufuk = 0.40

    print("""
    ------------------------------------------------------
     KONTROLLER
       1 : RENK tabanli tespit
       2 : HAREKET tabanli tespit (MOG2)
       3 : KESISIM (ikisinin ortak karari - en saglami)
       o : su rengini YENIDEN ogren
       u / j : ufuk cizgisini yukari / asagi tasi
       q : cikis   (pencereyi X ile kapatmak da olur)
    ------------------------------------------------------
    """)

    kare_no = 0
    while True:
        if kap is not None:
            ok, kare = kap.read()
            if not ok:
                if kamera_mi:
                    print("[!] Kameradan kare alinamadi, cikiliyor.")
                    break
                kap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, kare = kap.read()
                if not ok:
                    break
            kare = cv2.resize(kare, (640, 400))
        else:
            kare = deniz_sahnesi(kare_no)
        kare_no += 1

        if su_alt is None:
            su_alt, su_ust = su_rengini_ogren(kare)
            print("  [i] Su rengi ogrenildi -> HSV alt={} ust={}".format(
                su_alt.tolist(), su_ust.tolist()))

        renk_maske, parlama = hedef_maskesi_renk(kare, su_alt, su_ust, ufuk)
        hareket_maske = hedef_maskesi_hareket(cikarici, kare, ufuk)

        if kip == "renk":
            maske = renk_maske
        elif kip == "hareket":
            maske = hareket_maske
        else:
            maske = kesisim_maskesi(renk_maske, hareket_maske)

        hedefler = hedefleri_bul(maske)

        cizim = kare.copy()
        uy = int(kare.shape[0] * ufuk)
        cv2.line(cizim, (0, uy), (kare.shape[1], uy), (255, 255, 0), 1)
        cv2.putText(cizim, "UFUK", (kare.shape[1] - 52, uy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        for i, hedef in enumerate(hedefler[:5]):
            x, y, w, h = hedef["kutu"]
            renk = (0, 0, 255) if i == 0 else (0, 200, 255)
            cv2.rectangle(cizim, (x, y), (x + w, y + h), renk, 2)
            cv2.circle(cizim, hedef["merkez"], 4, renk, -1)
            etiket = "BIRINCIL HEDEF" if i == 0 else "aday {}".format(i)
            cv2.putText(cizim, "{}  A:{}".format(etiket, int(hedef["alan"])),
                        (x, max(y - 8, 46)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, renk, 2)

        cv2.rectangle(cizim, (0, 0), (640, 34), (0, 0, 0), -1)
        cv2.putText(cizim, "KIP: {}   Hedef: {}".format(kip.upper(), len(hedefler)),
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        sag = np.vstack([kucuk_panel(renk_maske, "RENK MASKESI"),
                         kucuk_panel(hareket_maske, "HAREKET MASKESI")])
        cv2.imshow(PENCERE, np.hstack([cizim, sag]))

        tus = cv2.waitKey(30) & 0xFF
        if tus == ord("q"):
            break
        elif tus == ord("1"):
            kip = "renk"
        elif tus == ord("2"):
            kip = "hareket"
        elif tus == ord("3"):
            kip = "kesisim"
        elif tus == ord("o"):
            su_alt, su_ust = su_rengini_ogren(kare)
            print("  [i] Yeniden ogrenildi -> alt={}".format(su_alt.tolist()))
        elif tus == ord("u"):
            ufuk = max(0.0, ufuk - 0.02)
        elif tus == ord("j"):
            ufuk = min(0.9, ufuk + 0.02)

        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break

    if kap is not None:
        kap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye


if __name__ == "__main__":
    calistir(None)
