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

`ders17`, `ders21` ve `ders22` için ek paketler (isteğe bağlı, ultralytics PyTorch ile birlikte büyük bir kurulum):

```bash
uv pip install customtkinter pillow   # ders17
uv pip install ultralytics lap        # ders21, ders22
```

Kodlar **kök dizinden** çalıştırılır:

```bash
python ders04.py
```

## Klasör yapısı

- [`ilk-kurulum.py`](ilk-kurulum.py) — kurulum testi
- [`ders01.py`](ders01.py) — görsel okuma
- [`ders02.py`](ders02.py) — resim / kamera / video fonksiyonları
- [`ders03.py`](ders03.py) — ROI, döndürme, dijital zoom
- [`ders04.py`](ders04.py) — görüntü aritmetiği + canlı filigran
- [`ders05.py`](ders05.py) — Canny kenar bulma + video kaydı
- [`ders06.py`](ders06.py) — histogram analizi
- [`ders07.py`](ders07.py) — kontrast iyileştirme: germe, eşitleme, CLAHE
- [`ders08.py`](ders08.py) — canlı histogram
- [`ders09.py`](ders09.py) — gürültü ve filtreler (PSNR)
- [`ders10.py`](ders10.py) — canlı gürültü temizleme
- [`ders11.py`](ders11.py) — kenar bulma: bulanıklaştırma, Sobel, Canny eşikleri
- [`ders12.py`](ders12.py) — eşikleme: sabit, Otsu, adaptif
- [`ders13.py`](ders13.py) — morfoloji: aşınma, genişleme, açma, kapama
- [`ders14.py`](ders14.py) — HSV renk maskesi + morfoloji (canlı)
- [`ders15.py`](ders15.py) — kontur, bounding box, centroid
- [`ders16.py`](ders16.py) — nesne takibi + çizgi sayacı
- [`ders17.py`](ders17.py) — customtkinter arayüz iskeleti
- [`ders18.py`](ders18.py) — KVKK maskeleme: yüz ve plaka
- [`ders19.py`](ders19.py) — su üstü hedef tespiti: renk + hareket
- [`ders20.py`](ders20.py) — otonom karar destek: komut, mesafe, hız, yasak bölge
- [`ders21.py`](ders21.py) — YOLOv8 ile nesne tespiti
- [`ders22.py`](ders22.py) — YOLOv8 + ByteTrack ile şerit bazlı araç sayımı
- [`modeller/`](modeller/) — Haar yüz modeli (YOLO .pt dosyaları repoya eklenmiyor)
- [`resim/`](resim/) — örnek görseller
- `video/` — örnek videolar (repoya eklenmiyor)
- `ciktilar/` — kayıtlar ve JSON raporları (repoya eklenmiyor)
- [`requirements.txt`](requirements.txt)

---

## [ilk-kurulum.py](ilk-kurulum.py) — Kurulum testi
Kütüphane sürümlerini yazdırır, siyah bir tuvale daire ve yazı çizip gösterir. Kurulum doğru mu diye kontrol etmek için.

## [ders01.py](ders01.py) — Görsel okuma
- `cv2.imread` ile resim okur. Dosya yoksa `None` döner; o durumda kod kendi yedek görselini çizer.
- `shape` ile boyut bilgisini yazdırır (yükseklik, genişlik, kanal).
- `cv2.rectangle`, `cv2.circle` ile çizim.

## [ders02.py](ders02.py) — Resim, kamera ve video
- Kod fonksiyonlara bölündü: `resim_alma()`, `kamera_alma()`, `video_alma()`.
- Kamera ve video aynı döngüyle okunur (`VideoCapture` → `read` → `imshow`).
- Çıkmak için `q`.

## [ders03.py](ders03.py) — ROI, döndürme, dijital zoom
Tek bir resim üzerinde 4 işlem yapıp 2×2 panelde gösterir:
1. **ROI seçimi:** resmin bir parçasını dilimleme ile alma (`gorsel[y1:y2, x1:x2]`)
2. **Sadece ROI'yi bulanıklaştırma:** yüz/plaka kapatma mantığı
3. **Döndürme:** `getRotationMatrix2D` + `warpAffine`
4. **Dijital zoom:** ortadan kırpıp eski boyuta büyütme

Kapatmak için herhangi bir tuş.

## [ders04.py](ders04.py) — Görüntü aritmetiği ve canlı filigran
- **Aritmetik tuzağı:** NumPy ile `250 + 20 = 14` (taşma), `cv2.add` ile `255` (doyma). Görüntüde toplama/çıkarma için `cv2.add` / `cv2.subtract` kullanılmalı.
- Kamera görüntüsünün üzerine `cv2.addWeighted` ile yarı saydam filigran basar.

| Tuş | İşlev |
|---|---|
| `+` / `-` | filigran saydamlığı |
| `w` / `s` | parlaklık artır / azalt |
| `k` | kareyi `ciktilar/` klasörüne kaydet |
| `q` | çık |

## [ders05.py](ders05.py) — Kenar bulma ve video kaydı
- Her karede: gri → Gaussian bulanıklaştırma → **Canny** kenar bulma → kenarları yeşile boyayıp görüntünün üstüne bindirme.
- İşlenmiş görüntüyü `VideoWriter` ile 10 saniye boyunca `ciktilar/islenmis_video.mp4` dosyasına kaydeder.
- Terminalde ilerleme çubuğu gösterir. Erken bitirmek için `q`.

## [ders06.py](ders06.py) — Histogram analizi
- 4 farklı pozlamada (karanlık, düşük kontrast, normal, parlak) sentetik görüntü üretir.
- `cv2.calcHist` ile histogramı hesaplayıp çizer; ortalama ve standart sapmaya bakarak teşhis koyar: ortalama < 70 karanlık, > 185 parlak, std < 40 düşük kontrast.
- Üst sırada görüntüler, alt sırada histogramları. Kapatmak için herhangi bir tuş.
- `ders07.py` ve `ders08.py` buradaki fonksiyonları kullanıyor.

## [ders07.py](ders07.py) — Kontrast iyileştirme
- **Germe** (`cv2.normalize`), **histogram eşitleme** (`cv2.equalizeHist`) ve **CLAHE** (karolara bölünmüş, lokal eşitleme) karşılaştırması.
- **Deney A:** düzgün ışık, düşük kontrast → germe bile yeterli.
- **Deney B:** dengesiz ışık + güneş yansıması → germe işe yaramaz (max zaten 255), eşitleme bir tarafı yakar, CLAHE iki tarafı da okunur yapar. Ders: tek bir global sayıya (global std) güvenme, yerel kontrasta bak.
- **Renkli görüntü:** B, G, R kanallarını ayrı ayrı eşitlemek renkleri bozar; doğrusu LAB'a çevirip sadece L (parlaklık) kanalına CLAHE uygulamak.
- Her pencereyi kapatmak için herhangi bir tuş.

## [ders08.py](ders08.py) — Canlı histogram
Kamera görüntüsünü griye çevirip seçilen yöntemi uygular; solda görüntü ve teşhis, sağda canlı histogram.

| Tuş | İşlev |
|---|---|
| `o` | orijinal |
| `g` | germe |
| `e` | histogram eşitleme |
| `c` | CLAHE |
| `q` | çık |

## [ders09.py](ders09.py) — Gürültü ve filtreler
- Temiz görüntüye bilerek gürültü ekleyip **ortalama**, **Gauss** ve **medyan** filtreyi **PSNR** (dB, büyük = temize daha yakın) ile yarıştırır.
- **Gaussian gürültü** (sensör kumlanması): Gauss ve medyan başa baş.
- **Tuz-biber gürültüsü** (bozuk piksel): medyan açık ara kazanır; ortalama filtre noktaları yok etmez, gri lekelere yayar.
- Her pencereyi kapatmak için herhangi bir tuş.

## [ders10.py](ders10.py) — Canlı gürültü temizleme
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

## [ders11.py](ders11.py) — Kenar bulma: bulanıklaştırma, Sobel, Canny eşikleri
- **Neden önce bulanıklaştırıyoruz:** `cv2.Canny` kendi içinde gürültü silmez. Test görüntüsünde Gauss sonrası kenar pikseli 11.693'ten 2.002'ye iniyor; aradaki fark kenar sanılan gürültü.
- **Sobel:** X yönü dikey, Y yönü yatay kenarları yakalar; büyüklük `sqrt(x² + y²)`. Türev negatif çıkabildiği için `CV_64F` kullanılıyor.
- **Canny eşikleri:** düşük eşik çok kenar (gürültü dahil), yüksek eşik az kenar (zayıf kenarlar kaybolur). Kural: alt ≈ üst / 2.
- Her pencereyi kapatmak için herhangi bir tuş.

## [ders12.py](ders12.py) — Eşikleme: sabit, Otsu, adaptif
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


## [ders13.py](ders13.py) — Morfolojik işlemler
- Bilerek bozuk bir maske üretir (dışarıda lekeler, içinde delikler, ortada çatlak) ve her işlemden sonra parça / delik sayısını yazar. İdeal sonuç: 1 parça, 0 delik.
- **Aşınma** beyazı küçültür, **genişleme** büyütür. **Açma** (aşınma + genişleme) dıştaki lekeleri siler, **kapama** (genişleme + aşınma) içteki delikleri doldurur.
- Reçete: önce açma, sonra kapama. Test maskesinde 61 parça / 5 delik → 1 parça / 0 delik.

## [ders14.py](ders14.py) — HSV renk maskesi
- Kaydırıcılarla H, S, V aralığını ayarlayıp bir rengi canlı olarak ayırır.
- **Kırmızı tuzağı:** kırmızı H ekseninde 0 ile 179'un iki ucunda. H alt > H üst ise iki aralık birleştiriliyor.
- `p` ile ekranın ortasındaki cismin rengini öğrenir; H ortalaması dairesel alınır (178 ile 2'nin ortalaması 0 olmalı, 90 değil).

| Tuş | İşlev |
|---|---|
| `p` | ortadaki rengi öğren |
| `m` | morfoloji aç / kapa |
| `q` | çık |

## [ders15.py](ders15.py) — Kontur, bounding box, centroid
- Eşikleme + morfoloji sonrası `cv2.findContours` ile nesneleri bulur, her birine kutu ve merkez çizer.
- **Merkez (centroid):** momentlerden, `cx = m10 / m00`, `cy = m01 / m00`.
- **Alan filtresi:** eşik, en büyük gürültüden büyük, en küçük nesneden küçük seçilmeli.
- Kapatmak için herhangi bir tuş.

## [ders16.py](ders16.py) — Nesne takibi ve çizgi sayacı
- **Merkez tabanlı izleyici:** her karedeki merkezleri bir önceki karedekilere en yakın olacak şekilde eşleştirip ID'yi sabit tutar. Nesne birkaç kare kaybolursa ID hemen silinmez (`sabir`).
- Sarı çizgiyi geçen nesneleri aşağı / yukarı diye sayar. Sahne sentetik; bir araç bilerek kısa süre kayboluyor.
- Çıkmak için `q`.

## [ders17.py](ders17.py) — Arayüz iskeleti (customtkinter)
- Video / kamera açma, oynat / duraklat, fare ile şerit (ROI) çizme, parlaklık / kontrast, ekran görüntüsü ve video kaydı.
- Görüntü işleme kısmı `kare_isle()` içinde; kendi algoritmanı buraya bağlıyorsun.
- Mac'te sağ tık `Button-2` olarak geliyor, ayrıca bağlandı.

## [ders18.py](ders18.py) — KVKK maskeleme
- **Yüz:** Haar cascade (`modeller/` ya da OpenCV'nin kendi klasörü). **Plaka adayı:** Canny + yatay kapama + en / boy oranı 2–6 olan dikdörtgenler.
- Yöntemler: bulanıklaştırma, mozaik, düz kapatma. Küçük bloklu mozaik geri çözülebilir; en güvenlisi düz kapatma.
- Haar yandan yüzleri, plaka sezgisi eğik / uzak plakaları kaçırabilir. Paylaşmadan önce sonuç gözle kontrol edilmeli.
- Menü: `1` canlı kamera, `2` resim seç, `3` yöntem karşılaştırması.

| Tuş | İşlev |
|---|---|
| `y` | yöntem değiştir |
| `i` | kutuları göster / gizle |
| `s` | `ciktilar/` klasörüne kaydet |
| `q` | çık |

## [ders19.py](ders19.py) — Su üstü hedef tespiti
- **Renk:** su rengini alt bölgeden öğrenir (HSV, ortalama ± 2.2 std); su olmayan her şey hedef adayı. Güneş parlaması ve ufuk üstü maskeden silinir.
- **Hareket:** arka plan çıkarma (MOG2).
- **Kesişim:** hem renkle bulunan hem hareket eden parçalar; tek başına ikisinden de daha az yanlış alarm.
- Kaynak yoksa sentetik deniz sahnesi.

| Tuş | İşlev |
|---|---|
| `1` / `2` / `3` | renk / hareket / kesişim maskesi |
| `o` | su rengini yeniden öğren |
| `u` / `j` | ufuk çizgisini yukarı / aşağı |
| `q` | çık |

## [ders20.py](ders20.py) — Otonom karar destek
- En büyük hedefi birincil hedef seçer; hedef ekran ortasından sapınca `SOLA DON` / `SAGA DON` / `ILERI` komutu verir.
- **Mesafe:** iğne deliği kamera modeli, `mesafe = odak_px × gerçek_boy / piksel_genişlik`. **Hız:** piksel kayması × metre/piksel / süre.
- Yasak bölgeye giren hedef için alarm, ekranda HUD, telemetri `ciktilar/telemetri.json`.
- Hedef boyu ve FPS varsayım; sadece eğitim / demo amaçlı. Çıkmak için `q`.

## [ders21.py](ders21.py) — YOLOv8 ile nesne tespiti
- İlk çalıştırmada `yolov8s.pt` otomatik indirilir.
- Menü: `1` kamera, `2` resim (güven eşiği deneyi + `n` / `s` model hız karşılaştırması), `3` video.
- Mac'te CUDA yok; Apple Silicon'da `device="mps"` ile hızlanabilir.

| Tuş | İşlev |
|---|---|
| `+` / `-` | güven eşiği |
| `t` | sadece trafik sınıfları / tüm sınıflar |
| `q` | çık |

## [ders22.py](ders22.py) — YOLOv8 + ByteTrack ile şerit analizi
- `model.track(persist=True)` her araca kalıcı ID verir; merkez hangi şerit poligonundaysa o şeride sayılır.
- Şerit başına anlık araç sayısı, toplam benzersiz araç ve yoğunluk; rapor `ciktilar/trafik_analizi.json`.
- Kare atlama FPS'i artırır ama takip kararlılığını düşürür. Oklüzyonda ID değişirse aynı araç iki kez sayılabilir.
- Kaynak: `video/trafik.mp4`, yoksa kamera.

| Tuş | İşlev |
|---|---|
| `a` / `z` | kare atlama artır / azalt |
| `+` / `-` | güven eşiği |
| `q` | çık |

---

## Notlar
- Kamera açılmazsa kodlar `video/ornek.mp4` dosyasını dener.
- `resim/ornek.jpg` yoksa `ders07`, `ders09` ve `ders11` sentetik test görüntüsüyle çalışır.
- `ders07.py` ve `ders08.py`, `ders06.py`'yi import eder; üçü aynı klasörde olmalı.
- `ders16`, `ders19` ve `ders20` kaynak bulamazsa sentetik sahneyle çalışır.
- YOLO `.pt` dosyaları ve `ciktilar/` repoya eklenmiyor (`.gitignore`). Gerçek yüz / plaka içeren çıktılar paylaşılmamalı.
- Ultralytics (YOLOv8) AGPL-3.0 lisanslıdır.
- `cv2.putText` Türkçe karakter basamadığı için ekrandaki yazılar Türkçe karaktersiz.
- Mac'te kamera izni: Sistem Ayarları → Gizlilik ve Güvenlik → Kamera → Terminal / VS Code.
