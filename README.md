# Görüntü İşleme Workshop

**OpenCV ile Bilgisayarlı Görü Uygulamaları — Veriyi İşle, Geleceği Kodla** workshop'unda (İYC Tech Workshop Serisi, eğitmen: Ali Çetinkaya) yazdığım kodlar.

## Kurulum

Python 3.12+ ve [uv](https://github.com/astral-sh/uv) gerekiyor.

```bash
git clone https://github.com/mfd-cs/goruntu-isleme-workshop.git
cd goruntu-isleme-workshop
uv venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

Kodlar **kök dizinden** çalıştırılır:

```bash
python ders04.py
```

## Klasör yapısı

```
goruntu-isleme-workshop/
├── ilk-kurulum.py      # kurulum testi
├── ders01.py           # görsel okuma
├── ders02.py           # resim / kamera / video fonksiyonları
├── ders03.py           # ROI, döndürme, dijital zoom
├── ders04.py           # görüntü aritmetiği + canlı filigran
├── ders05.py           # Canny kenar bulma + video kaydı
├── ders06.py           # histogram analizi
├── ders07.py           # kontrast iyileştirme: germe, eşitleme, CLAHE
├── ders08.py           # canlı histogram
├── ders09.py           # gürültü ve filtreler (PSNR)
├── ders10.py           # canlı gürültü temizleme
├── ders11.py           # kenar bulma: bulanıklaştırma, Sobel, Canny eşikleri
├── ders12.py           # eşikleme: sabit, Otsu, adaptif
├── resim/              # örnek görseller
├── video/              # örnek videolar (repoya eklenmiyor)
└── requirements.txt
```

---

## ilk-kurulum.py — Kurulum testi
Kütüphane sürümlerini yazdırır, siyah bir tuvale daire ve yazı çizip gösterir. Kurulum doğru mu diye kontrol etmek için.

## ders01.py — Görsel okuma
- `cv2.imread` ile resim okur. Dosya yoksa `None` döner; o durumda kod kendi yedek görselini çizer.
- `shape` ile boyut bilgisini yazdırır (yükseklik, genişlik, kanal).
- `cv2.rectangle`, `cv2.circle` ile çizim.

## ders02.py — Resim, kamera ve video
- Kod fonksiyonlara bölündü: `resim_alma()`, `kamera_alma()`, `video_alma()`.
- Kamera ve video aynı döngüyle okunur (`VideoCapture` → `read` → `imshow`).
- Çıkmak için `q`.

## ders03.py — ROI, döndürme, dijital zoom
Tek bir resim üzerinde 4 işlem yapıp 2×2 panelde gösterir:
1. **ROI seçimi:** resmin bir parçasını dilimleme ile alma (`gorsel[y1:y2, x1:x2]`)
2. **Sadece ROI'yi bulanıklaştırma:** yüz/plaka kapatma mantığı
3. **Döndürme:** `getRotationMatrix2D` + `warpAffine`
4. **Dijital zoom:** ortadan kırpıp eski boyuta büyütme

Kapatmak için herhangi bir tuş.

## ders04.py — Görüntü aritmetiği ve canlı filigran
- **Aritmetik tuzağı:** NumPy ile `250 + 20 = 14` (taşma), `cv2.add` ile `255` (doyma). Görüntüde toplama/çıkarma için `cv2.add` / `cv2.subtract` kullanılmalı.
- Kamera görüntüsünün üzerine `cv2.addWeighted` ile yarı saydam filigran basar.

| Tuş | İşlev |
|---|---|
| `+` / `-` | filigran saydamlığı |
| `w` / `s` | parlaklık artır / azalt |
| `k` | kareyi `ciktilar/` klasörüne kaydet |
| `q` | çık |

## ders05.py — Kenar bulma ve video kaydı
- Her karede: gri → Gaussian bulanıklaştırma → **Canny** kenar bulma → kenarları yeşile boyayıp görüntünün üstüne bindirme.
- İşlenmiş görüntüyü `VideoWriter` ile 10 saniye boyunca `ciktilar/islenmis_video.mp4` dosyasına kaydeder.
- Terminalde ilerleme çubuğu gösterir. Erken bitirmek için `q`.

## ders06.py — Histogram analizi
- 4 farklı pozlamada (karanlık, düşük kontrast, normal, parlak) sentetik görüntü üretir.
- `cv2.calcHist` ile histogramı hesaplayıp çizer; ortalama ve standart sapmaya bakarak teşhis koyar: ortalama < 70 karanlık, > 185 parlak, std < 40 düşük kontrast.
- Üst sırada görüntüler, alt sırada histogramları. Kapatmak için herhangi bir tuş.
- `ders07.py` ve `ders08.py` buradaki fonksiyonları kullanıyor.

## ders07.py — Kontrast iyileştirme
- **Germe** (`cv2.normalize`), **histogram eşitleme** (`cv2.equalizeHist`) ve **CLAHE** (karolara bölünmüş, lokal eşitleme) karşılaştırması.
- **Deney A:** düzgün ışık, düşük kontrast → germe bile yeterli.
- **Deney B:** dengesiz ışık + güneş yansıması → germe işe yaramaz (max zaten 255), eşitleme bir tarafı yakar, CLAHE iki tarafı da okunur yapar. Ders: tek bir global sayıya (global std) güvenme, yerel kontrasta bak.
- **Renkli görüntü:** B, G, R kanallarını ayrı ayrı eşitlemek renkleri bozar; doğrusu LAB'a çevirip sadece L (parlaklık) kanalına CLAHE uygulamak.
- Her pencereyi kapatmak için herhangi bir tuş.

## ders08.py — Canlı histogram
Kamera görüntüsünü griye çevirip seçilen yöntemi uygular; solda görüntü ve teşhis, sağda canlı histogram.

| Tuş | İşlev |
|---|---|
| `o` | orijinal |
| `g` | germe |
| `e` | histogram eşitleme |
| `c` | CLAHE |
| `q` | çık |

## ders09.py — Gürültü ve filtreler
- Temiz görüntüye bilerek gürültü ekleyip **ortalama**, **Gauss** ve **medyan** filtreyi **PSNR** (dB, büyük = temize daha yakın) ile yarıştırır.
- **Gaussian gürültü** (sensör kumlanması): Gauss ve medyan başa baş.
- **Tuz-biber gürültüsü** (bozuk piksel): medyan açık ara kazanır; ortalama filtre noktaları yok etmez, gri lekelere yayar.
- Her pencereyi kapatmak için herhangi bir tuş.

## ders10.py — Canlı gürültü temizleme
- 3 panel: orijinal | filtreli | filtrenin sildiği kısım (fark, 6 kat parlatılmış; burada kenarlar görünüyorsa filtre detay da siliyor).
- **Bilateral filtre:** kenarı koruyarak yumuşatır, en yavaş olanı.
- Keskinlik ölçüsü: Laplacian varyansı (bulanıklaştıkça düşer). Ekranda FPS de gösteriliyor.

| Tuş | İşlev |
|---|---|
| `1` | filtre yok |
| `2` | ortalama |
| `3` | Gauss |
| `4` | medyan |
| `5` | bilateral |
| `+` / `-` | çekirdek boyutu |
| `q` | çık |

## ders11.py — Kenar bulma: bulanıklaştırma, Sobel, Canny eşikleri
- **Neden önce bulanıklaştırıyoruz:** `cv2.Canny` kendi içinde gürültü silmez. Test görüntüsünde Gauss sonrası kenar pikseli 11.693'ten 2.002'ye iniyor; aradaki fark kenar sanılan gürültü.
- **Sobel:** X yönü dikey, Y yönü yatay kenarları yakalar; büyüklük `sqrt(x² + y²)`. Türev negatif çıkabildiği için `CV_64F` kullanılıyor.
- **Canny eşikleri:** düşük eşik çok kenar (gürültü dahil), yüksek eşik az kenar (zayıf kenarlar kaybolur). Kural: alt ≈ üst / 2.
- Her pencereyi kapatmak için herhangi bir tuş.

## ders12.py — Eşikleme: sabit, Otsu, adaptif
- Deney: kameraya yazılı bir kâğıt tut, üstüne yandan ışık düşür.
- **Sabit eşik:** her yerde aynı sayı; gölgeli taraf tamamen siyah olur.
- **Otsu:** en iyi tek eşiği kendisi bulur, ama dengesiz ışıkta tek eşik yetmez.
- **Adaptif:** her piksel için eşik = komşuluğun ortalaması − C; ışık değişse de yazı okunur.

| Tuş | İşlev |
|---|---|
| `w` / `s` | sabit eşik artır / azalt |
| `e` / `d` | blok boyutu artır / azalt |
| `r` / `f` | C sabiti artır / azalt |
| `m` | adaptif yöntem: Gaussian ↔ Mean |
| `q` | çık |

---

## Notlar
- Kamera açılmazsa kodlar `video/ornek.mp4` dosyasını dener.
- `resim/ornek.jpg` yoksa `ders07`, `ders09` ve `ders11` sentetik test görüntüsüyle çalışır.
- `ders07.py` ve `ders08.py`, `ders06.py`'yi import eder; üçü aynı klasörde olmalı.
- `cv2.putText` Türkçe karakter basamadığı için ekrandaki yazılar Türkçe karaktersiz.
- Mac'te kamera izni: Sistem Ayarları → Gizlilik ve Güvenlik → Kamera → Terminal / VS Code.

## Bu eğitimden çıkan proje
[VerdureVision](https://github.com/mfd-cs/verdure-vision): IP kamera görüntüsü ve çevre sensörlerini birleştiren bahçe izleme sistemi.
