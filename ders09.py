# ders09.py - gurultu ve filtreler: ortalama, Gauss, medyan (hocada _9_Ders.py)
# Temiz goruntuye bilerek gurultu ekleyip uc filtreyi PSNR ile yaristiriyorum.
# Deney 1: Gaussian gurultu (sensor kumlanmasi)
# Deney 2: tuz-biber gurultusu (bozuk piksel) -> medyan acik ara kazaniyor
# Her pencereyi kapatmak icin herhangi bir tus.

import cv2
import numpy as np

np.random.seed(42)  # sabit tohum -> her calistirmada ayni gurultu, sonuclar karsilastirilabilir


def gaussian_gurultu(gorsel, siddet=25):
    # her piksele ortalamasi 0, std'si siddet olan rastgele sayi ekliyorum
    # uint8'de toplarsam tasar (250+20=14) -> once float, sonra 0-255'e kirpiyorum
    gurultu = np.random.normal(0, siddet, gorsel.shape).astype(np.float32)
    kirli = gorsel.astype(np.float32) + gurultu
    return np.clip(kirli, 0, 255).astype(np.uint8)


def tuz_biber_gurultu(gorsel, oran=0.04):
    # piksellerin %oran'ini rastgele tam beyaz (tuz) ya da tam siyah (biber) yapiyorum
    kirli = gorsel.copy()  # copy olmazsa orijinal de bozulur
    toplam = gorsel.shape[0] * gorsel.shape[1]
    adet = int(toplam * oran / 2)  # yarisi tuz, yarisi biber

    ys = np.random.randint(0, gorsel.shape[0], adet)
    xs = np.random.randint(0, gorsel.shape[1], adet)
    kirli[ys, xs] = 255

    ys = np.random.randint(0, gorsel.shape[0], adet)
    xs = np.random.randint(0, gorsel.shape[1], adet)
    kirli[ys, xs] = 0

    return kirli


def psnr(orijinal, islenmis):
    # PSNR = 20 * log10(255 / sqrt(MSE)), dB cinsinden, buyuk = temize daha yakin
    # float64'e ceviriyorum, uint8'de cikarma negatife dusunce basa sarar
    mse = np.mean((orijinal.astype(np.float64) - islenmis.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")  # birebir ayni goruntu
    return 20 * np.log10(255.0 / np.sqrt(mse))


def etiketle(gorsel, metin, alt_metin=""):
    g = gorsel.copy()
    if len(g.shape) == 2:  # gri ise yazilar renkli olsun diye 3 kanala cevir
        g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    cv2.putText(g, metin, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 2)
    if alt_metin:
        cv2.putText(g, alt_metin, (8, g.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 255, 160), 2)
    return g


def temiz_uret(gen=340, yuk=260):
    # resim yoksa kullanilan yedek: gecisli zemin + daire + kare + yazi
    t = np.tile(np.linspace(60, 200, gen), (yuk, 1)).astype(np.uint8)
    cv2.circle(t, (170, 130), 70, 230, -1)
    cv2.rectangle(t, (30, 30), (110, 100), 40, -1)
    t = cv2.GaussianBlur(t, (0, 0), 6)  # ksize (0,0) -> pencere sigma'dan hesaplaniyor
    cv2.putText(t, "OpenCV", (105, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 30, 2)
    return t


def filtre_yarismasi(temiz, kirli):
    sonuc = {
        "Ortalama": cv2.blur(kirli, (5, 5)),             # 5x5 komsulugun duz ortalamasi
        "Gauss": cv2.GaussianBlur(kirli, (5, 5), 0),     # merkeze yakin pikseller daha agirlikli
        "Medyan": cv2.medianBlur(kirli, 5),              # komsulugun ortanca degeri, uc degerleri atar
    }
    puan = {ad: psnr(temiz, g) for ad, g in sonuc.items()}

    print(f"  {'Kirli':10} PSNR = {psnr(temiz, kirli):5.2f} dB")
    for ad in sonuc:
        print(f"  {ad:10} PSNR = {puan[ad]:5.2f} dB")

    kazanan = max(puan, key=puan.get)  # en yuksek PSNR
    return sonuc, puan, kazanan


if __name__ == "__main__":
    temiz = cv2.imread("resim/ornek.jpg", cv2.IMREAD_GRAYSCALE)  # hocada veri/resim/ornek.jpg
    if temiz is None:
        temiz = temiz_uret()
    temiz = cv2.resize(temiz, (340, 260))

    print("=" * 66)
    print(" DENEY 1 : GAUSSIAN GURULTU (sensor kumlanmasi)")
    print("=" * 66)

    kirli_g = gaussian_gurultu(temiz, 28)
    sonuc_g, puan_g, kazanan_g = filtre_yarismasi(temiz, kirli_g)

    panel1 = np.hstack([
        etiketle(temiz, "1. TEMIZ"),
        etiketle(kirli_g, "2. GAUSSIAN GURULTU", f"PSNR {psnr(temiz, kirli_g):.1f} dB"),
        etiketle(sonuc_g["Gauss"], "3. GAUSS FILTRE", f"PSNR {puan_g['Gauss']:.1f} dB"),
        etiketle(sonuc_g["Medyan"], "4. MEDYAN FILTRE", f"PSNR {puan_g['Medyan']:.1f} dB"),
    ])

    fark = abs(puan_g["Gauss"] - puan_g["Medyan"])
    print(f"\n[i] Kazanan: {kazanan_g}.  Gauss-Medyan farki: {fark:.2f} dB")
    if fark < 1.0:
        print("[i] Fark 1 dB'in altinda: Gaussian gurultude ikisi de is gorur.")
        print("    Gozle bakin: medyan dokuyu 'yagli boya' gibi duzlestirir,")
        print("    Gauss daha dogal ama kenarlari biraz yumusatir.")
    cv2.imshow("Deney 1 - Gaussian gurultu", panel1)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye

    print("\n" + "=" * 66)
    print(" DENEY 2 : TUZ-BIBER GURULTUSU (bozuk piksel)")
    print("=" * 66)

    kirli_tb = tuz_biber_gurultu(temiz, 0.05)
    sonuc_tb, puan_tb, kazanan_tb = filtre_yarismasi(temiz, kirli_tb)

    def baslik(no, ad):
        return f"{no}. {ad.upper()}" + ("  <-- KAZANAN" if ad == kazanan_tb else "")

    panel2 = np.hstack([
        etiketle(kirli_tb, "1. TUZ-BIBER", f"PSNR {psnr(temiz, kirli_tb):.1f} dB"),
        etiketle(sonuc_tb["Ortalama"], baslik(2, "Ortalama"), f"PSNR {puan_tb['Ortalama']:.1f} dB"),
        etiketle(sonuc_tb["Gauss"], baslik(3, "Gauss"), f"PSNR {puan_tb['Gauss']:.1f} dB"),
        etiketle(sonuc_tb["Medyan"], baslik(4, "Medyan"), f"PSNR {puan_tb['Medyan']:.1f} dB"),
    ])

    print(f"\n[i] Kazanan: {kazanan_tb}. Ortalama filtre beyaz/siyah noktalari")
    print("    yok etmez, komsularina 'yayarak' gri lekelere cevirir.")
    cv2.imshow("Deney 2 - Tuz-biber gurultusu", panel2)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
