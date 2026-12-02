# ders07.py - kontrast iyilestirme: germe, histogram esitleme, CLAHE (hocada _7_Ders.py)
# Deney A: duzgun isik + dusuk kontrast -> germe bile yetiyor
# Deney B: dengesiz isik + gunes yansimasi -> sadece CLAHE iki tarafi da okunur yapiyor
# Son panel: renkli goruntude yanlis yol (BGR kanallarini ayri esitleme) vs dogru yol (LAB + CLAHE)
# Her pencereyi kapatmak icin herhangi bir tus.

import cv2
import numpy as np

# histogram fonksiyonlari ders06'dan geliyor (hocada d03_01_histogram_analizi)
from ders06 import histogram_ciz, ornek_uret


def germe(gri):
    # en koyu piksel 0, en acik 255 olacak sekilde dogrusal olcekliyorum
    # tek bir parlak nokta (yansima) varsa max zaten 255 -> hicbir sey degismez
    return cv2.normalize(gri, None, 0, 255, cv2.NORM_MINMAX)


def esitleme(gri):
    # histogrami tum araliga yayiyor (global) -> bazi bolgeler yanabilir
    return cv2.equalizeHist(gri)


def clahe_uygula(gri, limit=2.5, kare=(8, 8)):
    # CLAHE: goruntuyu 8x8 karolara bolup her karoda ayri esitleme yapiyor (lokal)
    # clipLimit gurultunun asiri buyumesini engelliyor
    clahe = cv2.createCLAHE(clipLimit=limit, tileGridSize=kare)
    return clahe.apply(gri)


def renkli_clahe(bgr, limit=2.5, kare=(8, 8)):
    # dogru yol: LAB'a cevirip sadece L (parlaklik) kanalina CLAHE uyguluyorum,
    # a ve b (renk) kanallarina dokunmuyorum -> renkler bozulmuyor
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=limit, tileGridSize=kare)
    l_yeni = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_yeni, a, b]), cv2.COLOR_LAB2BGR)


def renkli_yanlis_yol(bgr):
    # yanlis yol: B, G, R'yi ayri ayri esitleyince kanallarin orani bozuluyor -> renk kayiyor
    b, g, r = cv2.split(bgr)
    return cv2.merge([cv2.equalizeHist(b),
                      cv2.equalizeHist(g),
                      cv2.equalizeHist(r)])


def zor_ornek_uret(gen=320, yuk=240):
    rng = np.random.default_rng(7)  # sabit tohum -> her calistirmada ayni sahne

    sahne = np.full((yuk, gen), 128, np.uint8)
    for _ in range(40):
        x = int(rng.integers(10, gen - 10))
        y = int(rng.integers(10, yuk - 10))
        r = int(rng.integers(6, 18))
        cv2.circle(sahne, (x, y), r, int(rng.choice([95, 165])), -1)
    cv2.putText(sahne, "SOL", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 165, 3)
    cv2.putText(sahne, "SAG", (200, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 95, 3)

    # soldan saga 0.10 -> 1.45 isik carpani: sol karanlik, sag fazla aydinlik
    isik = np.tile(np.linspace(0.10, 1.45, gen, dtype=np.float32), (yuk, 1))
    gri = np.clip(sahne * isik, 0, 255).astype(np.uint8)  # carpimdan once float, sonra 0-255'e kirp

    cv2.circle(gri, (285, 35), 12, 255, -1)  # gunes yansimasi: tek parlak nokta
    return gri


def lokal_kontrast(gri, pencere=15):
    # her pikselin 15x15 komsulugundaki standart sapmanin ortalamasi
    # var = E[x^2] - E[x]^2, blur ile pencere ortalamalarini hizli hesapliyorum
    f = gri.astype(np.float32)
    ort = cv2.blur(f, (pencere, pencere))
    ort_kare = cv2.blur(f * f, (pencere, pencere))
    varyans = np.maximum(ort_kare - ort * ort, 0)  # yuvarlama yuzunden negatif olmasin
    return float(np.sqrt(varyans).mean())


def sutun(gri, baslik):
    ust = cv2.cvtColor(cv2.resize(gri, (256, 200)), cv2.COLOR_GRAY2BGR)
    cv2.putText(ust, baslik, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 255), 2)
    return np.vstack([ust, histogram_ciz(gri)])  # ustte goruntu, altta histogram


def deney(gri, pencere_adi, baslik):
    sonuclar = [
        ("1. ORIJINAL", gri),
        ("2. GERME", germe(gri)),
        ("3. ESITLEME", esitleme(gri)),
        ("4. CLAHE", clahe_uygula(gri)),
    ]

    print("=" * 66)
    print(f" {baslik}")
    print("=" * 66)
    for ad, g in sonuclar:
        print(f"  {ad:12} ->  ortalama={g.mean():6.1f}   "
              f"global std={g.std():5.1f}   yerel kontrast={lokal_kontrast(g):5.1f}")

    panel = np.hstack([sutun(g, ad) for ad, g in sonuclar])
    cv2.imshow(pencere_adi, panel)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # mac'te pencere kapansin diye


if __name__ == "__main__":
    deney(ornek_uret("dusuk_kontrast"),
          "Deney A - Duzgun isik, dusuk kontrast",
          "DENEY A : DUZGUN ISIK, DUSUK KONTRAST")
    print("\n[i] Basit durumda GERME bile yeterli. CLAHE burada pek")
    print("    fark yaratmaz; cunku duzeltilecek LOKAL bir sorun yok.")
    print("[i] Kapatmak icin herhangi bir tusa basin.\n")

    deney(zor_ornek_uret(),
          "Deney B - Dengesiz isik + yansima",
          "DENEY B : DENGESIZ ISIK + GUNES YANSIMASI")
    print("\n[i] GERME: yansima yuzunden max zaten 255 -> neredeyse degismez.")
    print("[i] ESITLEME: global std en yuksek, ama sag taraf yanar,")
    print("    sol taraf karanlikta kalir.")
    print("[i] CLAHE: global std dusuk gorunebilir, ama YEREL kontrast")
    print("    en yuksek: iki taraftaki detay da okunur.")
    print("[i] Ders: tek bir sayiya (global std) koru korune guvenmeyin!\n")

    renkli = cv2.imread("resim/ornek.jpg")  # hocada veri/resim/ornek.jpg
    if renkli is None:
        # resim yoksa sentetik sahneyi renklendirip kullaniyorum
        renkli = cv2.applyColorMap(zor_ornek_uret(), cv2.COLORMAP_OCEAN)
    renkli = cv2.resize(renkli, (320, 240))

    kiyas = np.hstack([renkli, renkli_yanlis_yol(renkli), renkli_clahe(renkli)])
    for metin, x in [("ORIJINAL", 10), ("YANLIS: BGR esitleme", 330),
                     ("DOGRU: LAB + CLAHE", 650)]:
        cv2.putText(kiyas, metin, (x, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 2)

    print("[i] Ortadaki panelde renklerin nasil bozulduguna dikkat edin.")
    cv2.imshow("Renkli goruntude dogru ve yanlis yol", kiyas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)
