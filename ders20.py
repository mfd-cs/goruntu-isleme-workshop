# ders20.py - otonom karar destek: hedef secme, yon komutu, hiz/mesafe tahmini, yasak bolge alarmi (hocada _20_Ders.py)
# Birincil hedef = en buyuk alanli hedef. Hedef merkezi ekran ortasindan tolerans kadar saparsa SOLA/SAGA DON.
# Mesafe: igne deligi kamera modeli, mesafe = odak_px * gercek_boy / piksel_genislik
# Hiz: piksel kaymasi * (metre/piksel) / sure. Hedef boyu (12 m) ve FPS (25) VARSAYIM -> gercek video
# FPS'i farkliysa hiz yanlis cikar. Komutta histerezis yok, sinirda SOLA/SAGA arasinda titreyebilir.
# Sadece egitim/demo icin; gercek aracta kullanilacak bir karar sistemi degil.
# Telemetri ciktilar/telemetri.json'a yaziliyor. q ile cikis.

import os
import json
import math
from collections import deque

import cv2
import numpy as np

PENCERE = "Ders 20 - Otonom Karar Destek Sistemi"


class MerkezIzleyici:
    def __init__(self, sabir=15, azami_mesafe=90):
        self.sabir = sabir
        self.azami_mesafe = azami_mesafe
        self.sonraki_id = 0
        self.merkezler, self.kutular, self.kayip = {}, {}, {}

    @staticmethod
    def _merkez_hesapla(kutu):
        x, y, w, h = kutu
        return (x + w // 2, y + h // 2)

    def _ekle(self, kutu):
        nesne_id = self.sonraki_id
        self.merkezler[nesne_id] = self._merkez_hesapla(kutu)
        self.kutular[nesne_id] = kutu
        self.kayip[nesne_id] = 0
        self.sonraki_id += 1
        return nesne_id

    def _kayip_artir(self, nesne_id):
        self.kayip[nesne_id] += 1
        if self.kayip[nesne_id] > self.sabir:
            del self.merkezler[nesne_id], self.kutular[nesne_id], self.kayip[nesne_id]

    def merkez(self, nesne_id):
        return self.merkezler[nesne_id]

    def guncelle(self, kutular):
        gorulen = {}
        if len(kutular) == 0:
            for nesne_id in list(self.kayip):
                self._kayip_artir(nesne_id)
            return gorulen

        yeni_merkezler = [self._merkez_hesapla(k) for k in kutular]
        if len(self.merkezler) == 0:
            for kutu in kutular:
                gorulen[self._ekle(kutu)] = kutu
            return gorulen

        kimlikler = list(self.merkezler)
        eski = np.array([self.merkezler[i] for i in kimlikler], dtype=float)
        yeni = np.array(yeni_merkezler, dtype=float)
        D = np.linalg.norm(eski[:, None, :] - yeni[None, :, :], axis=2)

        kullanilan_eski, kullanilan_yeni = set(), set()
        for d in np.argsort(D, axis=None):
            i, j = np.unravel_index(d, D.shape)
            if D[i, j] > self.azami_mesafe:
                break
            if i in kullanilan_eski or j in kullanilan_yeni:
                continue
            nesne_id = kimlikler[i]
            self.merkezler[nesne_id] = yeni_merkezler[j]
            self.kutular[nesne_id] = kutular[j]
            self.kayip[nesne_id] = 0
            gorulen[nesne_id] = kutular[j]
            kullanilan_eski.add(i)
            kullanilan_yeni.add(j)

        for i, nesne_id in enumerate(kimlikler):
            if i not in kullanilan_eski:
                self._kayip_artir(nesne_id)
        for j, kutu in enumerate(kutular):
            if j not in kullanilan_yeni:
                gorulen[self._ekle(kutu)] = kutu
        return gorulen


def dengele(kare):
    lab = cv2.cvtColor(kare, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def su_rengini_ogren(kare, alt_oran=0.62):
    h = kare.shape[0]
    hsv = cv2.cvtColor(dengele(kare)[int(h * alt_oran):, :], cv2.COLOR_BGR2HSV)
    piksel = hsv.reshape(-1, 3).astype(np.float64)
    ort, std = piksel.mean(axis=0), piksel.std(axis=0)
    alt = np.clip(ort - 2.2 * std, [0, 0, 0], [179, 255, 255])
    ust = np.clip(ort + 2.2 * std, [0, 0, 0], [179, 255, 255])
    return alt.astype(np.uint8), ust.astype(np.uint8)


def hedef_maskesi_renk(kare, su_alt, su_ust, ufuk_orani=0.40, parlama_esigi=238):
    hsv = cv2.cvtColor(dengele(kare), cv2.COLOR_BGR2HSV)
    hedef = cv2.bitwise_not(cv2.inRange(hsv, su_alt, su_ust))

    _, parlama = cv2.threshold(hsv[:, :, 2], parlama_esigi, 255, cv2.THRESH_BINARY)
    parlama = cv2.dilate(parlama, np.ones((5, 5), np.uint8), iterations=2)
    hedef = cv2.bitwise_and(hedef, cv2.bitwise_not(parlama))

    hedef[:int(hedef.shape[0] * ufuk_orani), :] = 0

    hedef = cv2.morphologyEx(hedef, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                             iterations=2)
    hedef = cv2.morphologyEx(hedef, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return hedef, parlama


def hedefleri_bul(maske, asgari_alan=550, azami_en_boy=6.0):
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hedefler = []
    for kontur in konturlar:
        alan = cv2.contourArea(kontur)
        if alan < asgari_alan:
            continue
        x, y, w, h = cv2.boundingRect(kontur)
        if h == 0 or w == 0 or max(w / h, h / w) > azami_en_boy:
            continue
        if alan / (w * h) < 0.22:
            continue
        M = cv2.moments(kontur)
        if M["m00"] == 0:
            continue
        hedefler.append({"kutu": (x, y, w, h),
                         "merkez": (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])),
                         "alan": alan})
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


class KomutUretici:
    def __init__(self, goruntu_genisligi, tolerans_orani=0.10):
        self.merkez_x = goruntu_genisligi // 2
        self.tolerans = int(goruntu_genisligi * tolerans_orani)

    def uret(self, hedef_merkez):
        if hedef_merkez is None:
            return "HEDEF YOK - TARAMA", 0, (120, 120, 120)

        sapma = hedef_merkez[0] - self.merkez_x

        if sapma < -self.tolerans:
            return "SOLA DON", sapma, (0, 200, 255)
        if sapma > self.tolerans:
            return "SAGA DON", sapma, (0, 200, 255)
        return "ILERI GIT", sapma, (0, 255, 0)


class Kalibrasyon:
    def __init__(self, hedef_boyu_m=12.0, gorus_acisi=60.0, goruntu_gen=640, fps=25.0):
        self.hedef_boyu_m = hedef_boyu_m
        self.fps = fps
        # odak uzakligi piksel cinsinden: f = (W/2) / tan(FOV/2)
        self.odak_px = (goruntu_gen / 2) / math.tan(math.radians(gorus_acisi / 2))

    def metre_bolu_piksel(self, hedef_piksel_genislik):
        return self.hedef_boyu_m / max(hedef_piksel_genislik, 1)

    def mesafe_m(self, hedef_piksel_genislik):
        return self.odak_px * self.hedef_boyu_m / max(hedef_piksel_genislik, 1)

    def hiz_kmh(self, piksel_farki, kare_farki, hedef_piksel_genislik):
        if kare_farki <= 0:
            return 0.0
        metre = piksel_farki * self.metre_bolu_piksel(hedef_piksel_genislik)
        saniye = kare_farki / self.fps
        return (metre / saniye) * 3.6


class HizTakipcisi:
    def __init__(self, kalibrasyon, pencere=8):
        self.kalibrasyon = kalibrasyon
        self.gecmis = {}
        self.pencere = pencere

    def guncelle(self, nesne_id, merkez, piksel_genislik):
        self.gecmis.setdefault(nesne_id, deque(maxlen=self.pencere))
        self.gecmis[nesne_id].append(merkez)

        noktalar = self.gecmis[nesne_id]
        if len(noktalar) < 2:
            return 0.0

        ilk, son = noktalar[0], noktalar[-1]
        piksel = math.hypot(son[0] - ilk[0], son[1] - ilk[1])
        return self.kalibrasyon.hiz_kmh(piksel, len(noktalar) - 1, piksel_genislik)

    def temizle(self, aktif_kimlikler):
        for nesne_id in list(self.gecmis):
            if nesne_id not in aktif_kimlikler:
                del self.gecmis[nesne_id]


class YasakBolge:
    def __init__(self, poligon):
        self.poligon = np.array(poligon, dtype=np.int32)

    def ihlal_mi(self, nokta):
        return cv2.pointPolygonTest(
            self.poligon, (float(nokta[0]), float(nokta[1])), False) >= 0

    def ciz(self, kare, alarm=False):
        renk = (0, 0, 255) if alarm else (0, 140, 255)
        cv2.polylines(kare, [self.poligon], True, renk, 3 if alarm else 2)
        ortu = kare.copy()
        cv2.fillPoly(ortu, [self.poligon], renk)
        cv2.addWeighted(ortu, 0.18 if alarm else 0.08, kare,
                        0.82 if alarm else 0.92, 0, kare)
        return kare


def hud_ciz(kare, komut, sapma, renk, hedef, hiz, mesafe, alarm, tolerans):
    h, w = kare.shape[:2]
    mx = w // 2

    cv2.line(kare, (mx, 0), (mx, h), (90, 90, 90), 1)
    cv2.line(kare, (mx - tolerans, 0), (mx - tolerans, h), (60, 60, 60), 1)
    cv2.line(kare, (mx + tolerans, 0), (mx + tolerans, h), (60, 60, 60), 1)

    if hedef is not None:
        cv2.line(kare, (mx, h), hedef, renk, 2)
        cv2.circle(kare, hedef, 9, renk, 2)
        cv2.line(kare, (hedef[0] - 16, hedef[1]), (hedef[0] + 16, hedef[1]), renk, 1)
        cv2.line(kare, (hedef[0], hedef[1] - 16), (hedef[0], hedef[1] + 16), renk, 1)

    cv2.rectangle(kare, (0, 0), (w, 74), (0, 0, 0), -1)
    cv2.putText(kare, "KOMUT: " + komut, (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, renk, 2)
    mesafe_metni = "~{:.0f} m".format(mesafe) if mesafe is not None else "-"
    cv2.putText(kare, "Sapma: {:+d} px   Hiz: {:.1f} km/h   Mesafe: {}".format(
                    sapma, hiz, mesafe_metni),
                (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 220, 255), 1)

    if alarm:
        cv2.rectangle(kare, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
        metin = "!!! ALARM: YASAK BOLGE IHLALI !!!"
        (tw, _), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        cv2.putText(kare, metin, ((w - tw) // 2, h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
    return kare


def calistir(kaynak=None):
    kap = None
    kamera_mi = isinstance(kaynak, int)
    if kaynak is not None:
        kap = cv2.VideoCapture(kaynak)
        if not kap.isOpened():
            print("[!] Kaynak acilamadi, benzetim sahnesine geciliyor.")
            kap = None

    GEN, YUK = 640, 400
    komutcu = KomutUretici(GEN, tolerans_orani=0.10)
    kalibrasyon = Kalibrasyon(hedef_boyu_m=12.0, gorus_acisi=60.0, goruntu_gen=GEN, fps=25.0)
    hizci = HizTakipcisi(kalibrasyon)
    izleyici = MerkezIzleyici(sabir=18, azami_mesafe=110)

    yasak = YasakBolge([(int(GEN * 0.52), int(YUK * 0.46)),
                        (int(GEN * 0.97), int(YUK * 0.52)),
                        (int(GEN * 0.90), int(YUK * 0.96)),
                        (int(GEN * 0.45), int(YUK * 0.88))])

    su_alt = su_ust = None
    kayit = []
    onceki_komut = None
    komut_degisimi = 0

    print("""
    ------------------------------------------------------
     OTONOM KARAR DESTEK SISTEMI
       Turuncu poligon : yasak bolge
       Kirmizi cerceve : ihlal alarmi
       'q' ile cikis  (pencereyi X ile kapatmak da olur)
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
            kare = cv2.resize(kare, (GEN, YUK))
        else:
            kare = deniz_sahnesi(kare_no, GEN, YUK)
        kare_no += 1

        if su_alt is None:
            su_alt, su_ust = su_rengini_ogren(kare)

        maske, _ = hedef_maskesi_renk(kare, su_alt, su_ust)
        hedefler = hedefleri_bul(maske, asgari_alan=550)

        kutular = [h["kutu"] for h in hedefler[:6]]
        takip = izleyici.guncelle(kutular)

        hizlar = {}
        for nesne_id, (x, y, w, h) in takip.items():
            hizlar[nesne_id] = hizci.guncelle(nesne_id, izleyici.merkez(nesne_id), w)
        hizci.temizle(izleyici.merkezler)

        birincil_id = None
        birincil_merkez = None
        birincil_genislik = None
        if hedefler:
            birincil_kutu = hedefler[0]["kutu"]
            birincil_merkez = hedefler[0]["merkez"]
            birincil_genislik = birincil_kutu[2]
            for nesne_id, kutu in takip.items():
                if tuple(kutu) == tuple(birincil_kutu):
                    birincil_id = nesne_id
                    break

        komut, sapma, renk = komutcu.uret(birincil_merkez)
        if onceki_komut is not None and komut != onceki_komut:
            komut_degisimi += 1
        onceki_komut = komut

        hiz = hizlar.get(birincil_id, 0.0)
        mesafe = kalibrasyon.mesafe_m(birincil_genislik) if birincil_genislik else None

        alarm = birincil_merkez is not None and yasak.ihlal_mi(birincil_merkez)

        cizim = kare.copy()
        cizim = yasak.ciz(cizim, alarm)

        for nesne_id, (x, y, w, h) in takip.items():
            merkez = izleyici.merkez(nesne_id)
            ihlal = yasak.ihlal_mi(merkez)
            kutu_renk = (0, 0, 255) if ihlal else (0, 255, 120)
            cv2.rectangle(cizim, (x, y), (x + w, y + h), kutu_renk, 2)
            etiket = ("IHLAL id:{}" if ihlal else "id:{}").format(nesne_id)
            cv2.putText(cizim, etiket, (x, max(y - 8, 88)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, kutu_renk, 2)
            cv2.putText(cizim, "{:.0f} km/h".format(hizlar[nesne_id]), (x, y + h + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        cizim = hud_ciz(cizim, komut, sapma, renk, birincil_merkez,
                        hiz, mesafe, alarm, komutcu.tolerans)

        if kare_no % 10 == 0:
            kayit.append({"kare": kare_no, "komut": komut, "sapma": int(sapma),
                          "hiz_kmh": round(float(hiz), 1),
                          "mesafe_m": round(float(mesafe), 1) if mesafe else None,
                          "hedef_id": birincil_id, "alarm": bool(alarm)})

        maske3 = cv2.cvtColor(cv2.resize(maske, (320, 400)), cv2.COLOR_GRAY2BGR)
        cv2.putText(maske3, "HEDEF MASKESI", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow(PENCERE, np.hstack([cizim, maske3]))
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break

    if kap is not None:
        kap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye

    if kayit:
        os.makedirs("ciktilar", exist_ok=True)
        with open("ciktilar/telemetri.json", "w", encoding="utf-8") as f:
            json.dump(kayit, f, ensure_ascii=False, indent=2)
        ihlal_sayisi = sum(1 for k in kayit if k["alarm"])
        print("\n  [OZET] {} telemetri kaydi  |  {} ihlal ani  |  "
              "{} komut degisimi".format(len(kayit), ihlal_sayisi, komut_degisimi))
        print("  [✓] ciktilar/telemetri.json yazildi.")


if __name__ == "__main__":
    calistir(None)
