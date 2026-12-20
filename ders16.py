# ders16.py - nesne takibi (merkez tabanli izleyici) + cizgi sayaci (hocada _16_Ders.py)
# Her karede bulunan kutularin merkezlerini bir onceki karedekilere en yakin olacak sekilde
# eslestirip ID'yi sabit tutuyorum. Nesne 'sabir' kadar kare kaybolursa ID siliniyor.
# Sari cizgiyi gecen nesneler asagi / yukari diye sayiliyor. Sahne sentetik.
# q ile cikis.

import cv2
import numpy as np


class MerkezIzleyici:
    def __init__(self, sabir=15, azami_mesafe=90):
        self.sabir = sabir
        self.azami_mesafe = azami_mesafe
        self.sonraki_id = 0
        self.merkezler = {}
        self.kutular = {}
        self.kayip = {}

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

    def _sil(self, nesne_id):
        del self.merkezler[nesne_id]
        del self.kutular[nesne_id]
        del self.kayip[nesne_id]

    def _kayip_artir(self, nesne_id):
        self.kayip[nesne_id] += 1
        if self.kayip[nesne_id] > self.sabir:
            self._sil(nesne_id)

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
        # tum eski-yeni merkez ciftleri arasi uzaklik matrisi (broadcasting)
        # en kucuk uzakliktan baslayip acgozlu eslestiriyorum, azami_mesafe ustu eslesmez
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


class CizgiSayaci:
    def __init__(self, cizgi_y=260):
        self.cizgi_y = cizgi_y
        self.asagi = 0
        self.yukari = 0
        self.onceki_y = {}
        self.sayilanlar = set()

    def guncelle(self, izleyici):
        for nesne_id, (cx, cy) in izleyici.merkezler.items():
            if nesne_id in self.onceki_y and nesne_id not in self.sayilanlar:
                py = self.onceki_y[nesne_id]
                if py < self.cizgi_y <= cy:
                    self.asagi += 1
                    self.sayilanlar.add(nesne_id)
                elif py >= self.cizgi_y > cy:
                    self.yukari += 1
                    self.sayilanlar.add(nesne_id)
            self.onceki_y[nesne_id] = cy

        for nesne_id in list(self.onceki_y):
            if nesne_id not in izleyici.merkezler:
                del self.onceki_y[nesne_id]
                self.sayilanlar.discard(nesne_id)

        return self.asagi, self.yukari


PENCERE = "Ders 16 - Nesne Takibi (Tracking)"


def hareketli_sahne(kare_no, genislik=640, yukseklik=400):
    g = np.full((yukseklik, genislik, 3), 35, dtype=np.uint8)

    cv2.rectangle(g, (20, 0), (300, yukseklik), (55, 55, 55), -1)
    cv2.line(g, (160, 0), (160, yukseklik), (0, 75, 100), 2)
    for x in (90, 230):
        for y in range(0, yukseklik, 50):
            cv2.line(g, (x, y), (x, y + 25), (75, 75, 75), 2)

    araclar = [
        (40, 4, 0, 44, 78, (90, 180, 240), 1),
        (110, 6, 260, 44, 85, (120, 220, 130), 1),
        (180, 3, 120, 46, 80, (200, 130, 220), -1),
        (250, 5, 380, 42, 74, (240, 190, 90), -1),
    ]
    tur = yukseklik + 200
    for (x, hiz, faz, w, h, renk, yon) in araclar:
        konum = (kare_no * hiz + faz) % tur - 100
        y = konum if yon == 1 else yukseklik - konum - h

        # bilerek kisa sure kaybolan arac: izleyicinin 'sabir' ile ID'yi koruyup korumadigini test ediyor
        if x == 250 and 90 <= y <= 104:
            continue

        cv2.rectangle(g, (x, y), (x + w, y + h), renk, -1)
        cam = y + h - 22 if yon == 1 else y + 8
        cv2.rectangle(g, (x + 6, cam), (x + w - 6, cam + 14), (30, 30, 30), -1)
    return g


def nesneleri_bul(kare, asgari_alan=900):
    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    gri = cv2.GaussianBlur(gri, (5, 5), 0)
    _, maske = cv2.threshold(gri, 80, 255, cv2.THRESH_BINARY)

    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)

    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    kutular = []
    for k in konturlar:
        if cv2.contourArea(k) < asgari_alan:
            continue
        kutular.append(cv2.boundingRect(k))
    return kutular, maske


def id_rengi(nesne_id):
    rng = np.random.default_rng(nesne_id * 977 + 13)
    return tuple(int(c) for c in rng.integers(70, 255, 3))


def calistir(kaynak=None):
    kap = None
    kamera_mi = isinstance(kaynak, int)
    if kaynak is not None:
        kap = cv2.VideoCapture(kaynak)
        if not kap.isOpened():
            print("[!] Kaynak acilamadi, yapay sahneye geciliyor.")
            kap = None

    izleyici = MerkezIzleyici(sabir=15, azami_mesafe=90)
    sayac = CizgiSayaci(cizgi_y=260)
    izler = {}

    print("""
    ------------------------------------------------------
     IZLEYIN:
       * Her nesnenin kimligi (ID) kareler boyunca SABIT kaliyor
       * Arkalarinda yorunge izi ciziliyor
       * Sari cizgiyi gecen nesneler SAYILIYOR
       'q' ile cikis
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
                    print("[!] Video okunamiyor, cikiliyor.")
                    break
            kare = cv2.resize(kare, (640, 400))
        else:
            kare = hareketli_sahne(kare_no)

        kare_no += 1

        kutular, maske = nesneleri_bul(kare)

        takip_edilen = izleyici.guncelle(kutular)

        asagi, yukari = sayac.guncelle(izleyici)

        cv2.line(kare, (0, sayac.cizgi_y), (kare.shape[1], sayac.cizgi_y),
                 (0, 220, 255), 2)
        cv2.putText(kare, "SAYIM CIZGISI", (10, sayac.cizgi_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)

        for nesne_id, (x, y, w, h) in takip_edilen.items():
            renk = id_rengi(nesne_id)
            merkez = izleyici.merkez(nesne_id)

            cv2.rectangle(kare, (x, y), (x + w, y + h), renk, 2)
            cv2.circle(kare, merkez, 4, renk, -1)

            etiket = "id:{}".format(nesne_id)
            cv2.rectangle(kare, (x, y - 20), (x + 62, y), renk, -1)
            cv2.putText(kare, etiket, (x + 4, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            izler.setdefault(nesne_id, []).append(merkez)
            izler[nesne_id] = izler[nesne_id][-28:]
            for i in range(1, len(izler[nesne_id])):
                cv2.line(kare, izler[nesne_id][i - 1], izler[nesne_id][i],
                         renk, 2)

        for eski_id in list(izler):
            if eski_id not in takip_edilen:
                del izler[eski_id]

        cv2.rectangle(kare, (0, 0), (kare.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(kare, "Aktif nesne: {}   Toplam kimlik: {}   "
                          "Gecen: {} asagi / {} yukari".format(
                              len(takip_edilen), izleyici.sonraki_id, asagi, yukari),
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        maske3 = cv2.cvtColor(cv2.resize(maske, (320, 200)), cv2.COLOR_GRAY2BGR)
        cv2.putText(maske3, "TESPIT MASKESI", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        kare[kare.shape[0] - 200:, kare.shape[1] - 320:] = maske3

        cv2.imshow(PENCERE, kare)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
        if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
            break

    if kap is not None:
        kap.release()
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye

    print("\n  [OZET] Uretilen toplam kimlik : {}".format(izleyici.sonraki_id))
    print("         Cizgiyi gecen           : {} asagi, {} yukari".format(
        sayac.asagi, sayac.yukari))


if __name__ == "__main__":
    calistir(None)
