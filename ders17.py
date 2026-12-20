# ders17.py - customtkinter ile goruntu isleme arayuz iskeleti (hocada _17_Ders.py)
# Video/kamera acma, oynat/duraklat, fare ile serit (ROI) cizme, parlaklik/kontrast,
# ekran goruntusu ve video kaydi. Islem kismi kare_isle() icinde, burayi degistirerek
# kendi algoritmani arayuze baglayabilirsin.
# Kurulum: uv pip install customtkinter pillow
# Mac: Homebrew Python'da tkinter yoksa -> brew install python-tk@3.14
# Mac'te sag tik Button-2 -> ayrica bagladim (hocada sadece Button-3 vardi).
# NOT: "Guven skoru" aslinda yapay zeka guveni degil, basit parlaklik esigi.

import os
import sys
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np

try:
    import customtkinter as ctk
    from PIL import Image, ImageTk
except ImportError:
    print("""
    [!] Eksik kütüphane.
        Kurmak için:  uv pip install customtkinter pillow
    """)
    sys.exit(1)


def kare_isle(kare, ayar):
    rapor = []
    cizim = kare.copy()

    gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
    gri = cv2.GaussianBlur(gri, (5, 5), 0)

    esik = int(ayar["guven"] * 255)
    _, maske = cv2.threshold(gri, esik, 255, cv2.THRESH_BINARY)

    cekirdek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, cekirdek)

    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)

    yesil_sayi = kirmizi_sayi = toplam = 0
    for kontur in konturlar:
        if cv2.contourArea(kontur) < 900:
            continue
        x, y, w, h = cv2.boundingRect(kontur)
        cx, cy = x + w // 2, y + h // 2
        toplam += 1

        renk = (0, 255, 255)
        if ayar["roi_yesil"] and _nokta_icinde((cx, cy), ayar["roi_yesil"]):
            yesil_sayi += 1
            renk = (0, 255, 0)
        elif ayar["roi_kirmizi"] and _nokta_icinde((cx, cy), ayar["roi_kirmizi"]):
            kirmizi_sayi += 1
            renk = (0, 0, 255)

        cv2.rectangle(cizim, (x, y), (x + w, y + h), renk, 2)
        cv2.circle(cizim, (cx, cy), 4, renk, -1)

    if ayar["kare_no"] % 20 == 0:
        rapor.append(f"Kare {ayar['kare_no']}: {toplam} nesne "
                     f"(yesil bolge: {yesil_sayi}, kirmizi bolge: {kirmizi_sayi})")

    return cizim, rapor


def _nokta_icinde(nokta, poligon):
    if not poligon or len(poligon) < 3:
        return False
    poli = np.array(poligon, dtype=np.int32)
    return cv2.pointPolygonTest(poli, (float(nokta[0]), float(nokta[1])), False) >= 0


ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class AtolyeArayuz(ctk.CTk):
    BASLIK = "İYC Atölye · Görüntü İşleme Arayüz İskeleti"
    EKRAN_GEN, EKRAN_YUK = 860, 560

    def __init__(self):
        super().__init__()
        self.title(self.BASLIK)
        self.geometry("1320x720")
        self.minsize(1100, 640)

        self.kap = None
        self.oynuyor = False
        self.kare_no = 0
        self.toplam_kare = 0
        self.son_kare = None
        self.son_islenmis = None
        self.gosterim_olcek = 1.0
        self.gosterim_ofset = (0, 0)
        self._dongu_id = None
        self._son_hata = None

        self.cizim_kipi = None
        self.roi_yesil = None
        self.roi_kirmizi = None
        self.gecici_noktalar = []

        self.yazici = None
        self.fps_zaman = time.time()
        self.fps_sayac = 0
        self.fps = 0.0

        self._arayuzu_kur()
        self.protocol("WM_DELETE_WINDOW", self.kapat)

    def _arayuzu_kur(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        sol = ctk.CTkScrollableFrame(self, width=300, corner_radius=0)
        sol.grid(row=0, column=0, sticky="nsew")

        ctk.CTkLabel(sol, text="GÖRÜNTÜ İŞLEME\nKONTROL PANELİ",
                     font=ctk.CTkFont(size=17, weight="bold"),
                     justify="center").pack(pady=(14, 4))
        ctk.CTkLabel(sol, text="İlim Yayma Cemiyeti · Atölye",
                     font=ctk.CTkFont(size=11),
                     text_color="#7dd3fc").pack(pady=(0, 12))

        ctk.CTkButton(sol, text="📁  Video Yükle ve Başlat",
                      height=38, command=self.video_yukle).pack(fill="x", padx=14, pady=4)
        ctk.CTkButton(sol, text="📷  Kamerayı Başlat", height=34,
                      fg_color="#0e7490", hover_color="#155e75",
                      command=self.kamera_baslat).pack(fill="x", padx=14, pady=4)
        self.btn_oynat = ctk.CTkButton(sol, text="▶  Devam Et", height=34,
                                       fg_color="#15803d", hover_color="#166534",
                                       command=self.oynat_duraklat)
        self.btn_oynat.pack(fill="x", padx=14, pady=4)

        self._ayirac(sol, "YAPAY ZEKA AYARI")

        self.lbl_guven = ctk.CTkLabel(sol, text="Güven Skoru (Eşik):  %50")
        self.lbl_guven.pack(pady=(2, 0))
        self.sld_guven = ctk.CTkSlider(sol, from_=0, to=100, number_of_steps=100,
                                       command=self._guven_degisti)
        self.sld_guven.set(50)
        self.sld_guven.pack(fill="x", padx=18, pady=(2, 8))

        self._ayirac(sol, "FARE İLE ŞERİT ÇİZİMİ (ROI)")
        ctk.CTkLabel(sol, text="Bölge köşelerini tıklayın,\nsağ tıkla tamamlayın.",
                     font=ctk.CTkFont(size=11), text_color="#9db8dd",
                     justify="center").pack(pady=(0, 6))

        self.btn_yesil = ctk.CTkButton(sol, text="Sol Şeridi Çiz (Yeşil)", height=32,
                                       fg_color="#16a34a", hover_color="#15803d",
                                       command=lambda: self.cizim_baslat("yesil"))
        self.btn_yesil.pack(fill="x", padx=14, pady=3)

        self.btn_kirmizi = ctk.CTkButton(sol, text="Sağ Şeridi Çiz (Kırmızı)", height=32,
                                         fg_color="#dc2626", hover_color="#b91c1c",
                                         command=lambda: self.cizim_baslat("kirmizi"))
        self.btn_kirmizi.pack(fill="x", padx=14, pady=3)

        ctk.CTkButton(sol, text="Şeritleri Temizle", height=30,
                      fg_color="#475569", hover_color="#334155",
                      command=self.roi_temizle).pack(fill="x", padx=14, pady=3)

        self._ayirac(sol, "GÖRÜNTÜ AYARLARI")

        self.lbl_parlaklik = ctk.CTkLabel(sol, text="Parlaklık:  0")
        self.lbl_parlaklik.pack()
        self.sld_parlaklik = ctk.CTkSlider(sol, from_=-100, to=100,
                                           command=self._parlaklik_degisti)
        self.sld_parlaklik.set(0)
        self.sld_parlaklik.pack(fill="x", padx=18, pady=(2, 6))

        self.lbl_kontrast = ctk.CTkLabel(sol, text="Kontrast:  1.00")
        self.lbl_kontrast.pack()
        self.sld_kontrast = ctk.CTkSlider(sol, from_=50, to=250,
                                          command=self._kontrast_degisti)
        self.sld_kontrast.set(100)
        self.sld_kontrast.pack(fill="x", padx=18, pady=(2, 6))

        self.lbl_hiz = ctk.CTkLabel(sol, text="Kare Geçiş Süresi:  30 ms")
        self.lbl_hiz.pack()
        self.sld_hiz = ctk.CTkSlider(sol, from_=1, to=120,
                                     command=self._hiz_degisti)
        self.sld_hiz.set(30)
        self.sld_hiz.pack(fill="x", padx=18, pady=(2, 8))

        self._ayirac(sol, "CANLI ANALİZ RAPORU")
        self.txt_rapor = ctk.CTkTextbox(sol, height=150,
                                        font=ctk.CTkFont(family="Consolas", size=11))
        self.txt_rapor.pack(fill="x", padx=14, pady=(2, 8))

        self._ayirac(sol, "İŞLEM DURUMU")
        self.prg = ctk.CTkProgressBar(sol)
        self.prg.set(0)
        self.prg.pack(fill="x", padx=14, pady=(2, 4))
        self.lbl_durum = ctk.CTkLabel(sol, text="Sistem hazır.",
                                      font=ctk.CTkFont(size=11),
                                      text_color="#9db8dd")
        self.lbl_durum.pack(pady=(0, 8))

        ctk.CTkButton(sol, text="💾  Ekran Görüntüsü Al", height=30,
                      fg_color="#7c3aed", hover_color="#6d28d9",
                      command=self.ekran_goruntusu).pack(fill="x", padx=14, pady=3)
        self.btn_kayit = ctk.CTkButton(sol, text="⏺  Video Kaydını Başlat", height=30,
                                       fg_color="#be123c", hover_color="#9f1239",
                                       command=self.kayit_degistir)
        self.btn_kayit.pack(fill="x", padx=14, pady=3)
        ctk.CTkButton(sol, text="✕  Uygulamayı Kapat", height=34,
                      fg_color="#7f1d1d", hover_color="#991b1b",
                      command=self.kapat).pack(fill="x", padx=14, pady=(10, 16))

        sag = ctk.CTkFrame(self, corner_radius=0, fg_color="#0b1120")
        sag.grid(row=0, column=1, sticky="nsew")
        sag.grid_rowconfigure(0, weight=1)
        sag.grid_columnconfigure(0, weight=1)

        self.tuval = tk.Canvas(sag, bg="#0b1120", highlightthickness=0)
        self.tuval.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.tuval.bind("<Button-1>", self.sol_tik)
        self.tuval.bind("<Button-3>", self.sag_tik)
        self.tuval.bind("<Button-2>", self.sag_tik)  # mac: sag tik Button-2
        self.tuval.bind("<Motion>", self.fare_hareket)

        self.alt_bar = ctk.CTkLabel(sag, text="Bir video veya kamera seçerek başlayın.",
                                    font=ctk.CTkFont(size=12), anchor="w")
        self.alt_bar.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 8))

        self.rapor_yaz("Sistem başlatıldı.")
        self.rapor_yaz("Video veya kamera bekleniyor...")

    def _ayirac(self, ana, baslik):
        ctk.CTkFrame(ana, height=2, fg_color="#1e3a5f").pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(ana, text=baslik, font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#67e8f9").pack(pady=(0, 4))

    def _guven_degisti(self, v):
        self.lbl_guven.configure(text=f"Güven Skoru (Eşik):  %{int(v)}")

    def _parlaklik_degisti(self, v):
        self.lbl_parlaklik.configure(text=f"Parlaklık:  {int(v):+d}")

    def _kontrast_degisti(self, v):
        self.lbl_kontrast.configure(text=f"Kontrast:  {v / 100:.2f}")

    def _hiz_degisti(self, v):
        self.lbl_hiz.configure(text=f"Kare Geçiş Süresi:  {int(v)} ms")

    def video_yukle(self):
        yol = filedialog.askopenfilename(
            title="Video seçin",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Tümü", "*.*")])
        if not yol:
            return
        self._kaynak_ac(yol, os.path.basename(yol))

    def kamera_baslat(self):
        self._kaynak_ac(0, "Canlı Kamera")

    def _kaynak_ac(self, hedef, ad):
        self._dongu_durdur()
        if self.kap is not None:
            self.kap.release()
        if self.yazici is not None:
            self.kayit_degistir()

        self.kap = cv2.VideoCapture(hedef)
        if not self.kap.isOpened():
            messagebox.showerror("Hata", f"Kaynak açılamadı:\n{hedef}")
            self.kap = None
            return

        self.kare_no = 0
        self._son_hata = None
        self.toplam_kare = int(self.kap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.oynuyor = True
        self.btn_oynat.configure(text="⏸  Duraklat")
        self.lbl_durum.configure(text=f"Oynatılıyor: {ad}")
        self.rapor_yaz(f">> Kaynak açıldı: {ad}")
        self._dongu_planla(0)

    def oynat_duraklat(self):
        if self.kap is None:
            messagebox.showinfo("Bilgi", "Önce bir video veya kamera seçin.")
            return
        self.oynuyor = not self.oynuyor
        self.btn_oynat.configure(text="⏸  Duraklat" if self.oynuyor else "▶  Devam Et")
        self.rapor_yaz(">> Sistem devam ediyor..." if self.oynuyor
                       else ">> Sistem duraklatıldı.")
        if self.oynuyor:
            self._dongu_planla(0)
        else:
            self._dongu_durdur()

    def _dongu_planla(self, ms):
        self._dongu_durdur()
        self._dongu_id = self.after(ms, self.dongu)

    def _dongu_durdur(self):
        if self._dongu_id is not None:
            self.after_cancel(self._dongu_id)
            self._dongu_id = None

    def dongu(self):
        self._dongu_id = None
        if not self.oynuyor or self.kap is None:
            return

        ok, kare = self.kap.read()
        if not ok:
            if self.toplam_kare > 0:
                self.kap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._dongu_planla(10)
            else:
                self.oynuyor = False
                self.btn_oynat.configure(text="▶  Devam Et")
                self.rapor_yaz(">> Görüntü akışı sona erdi.")
            return

        self.kare_no += 1

        alfa = self.sld_kontrast.get() / 100.0
        beta = self.sld_parlaklik.get()
        if alfa != 1.0 or beta != 0:
            kare = cv2.convertScaleAbs(kare, alpha=alfa, beta=beta)

        ayar = {
            "guven": self.sld_guven.get() / 100.0,
            "roi_yesil": self.roi_yesil,
            "roi_kirmizi": self.roi_kirmizi,
            "kare_no": self.kare_no,
        }
        try:
            cizim, rapor = kare_isle(kare, ayar)
            self._son_hata = None
        except Exception as e:
            cizim, rapor = kare, []
            mesaj = f"[HATA] {e}"
            if mesaj != self._son_hata:
                self._son_hata = mesaj
                rapor = [mesaj]
                traceback.print_exc()

        self.son_islenmis = cizim

        cizim = self._roi_ciz(cizim)

        self.fps_sayac += 1
        if time.time() - self.fps_zaman >= 1.0:
            self.fps = self.fps_sayac / (time.time() - self.fps_zaman)
            self.fps_sayac, self.fps_zaman = 0, time.time()

        cv2.putText(cizim, f"FPS: {self.fps:.1f}", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if self.yazici is not None:
            self.yazici.write(cizim)
            cv2.circle(cizim, (cizim.shape[1] - 28, 28), 9, (0, 0, 255), -1)

        self.son_kare = cizim
        self._goster(cizim)

        for satir in rapor:
            self.rapor_yaz(satir)

        if self.toplam_kare > 0:
            konum = int(self.kap.get(cv2.CAP_PROP_POS_FRAMES))
            self.prg.set(min(1.0, konum / self.toplam_kare))
            kare_metni = f"Kare: {konum} / {self.toplam_kare}"
        else:
            kare_metni = f"Kare: {self.kare_no}"
        self.alt_bar.configure(
            text=kare_metni
                 + f"   |   Çözünürlük: {cizim.shape[1]}x{cizim.shape[0]}"
                 + f"   |   FPS: {self.fps:.1f}")

        self._dongu_planla(int(self.sld_hiz.get()))

    def _goster(self, kare):
        tw = max(self.tuval.winfo_width(), 100)
        th = max(self.tuval.winfo_height(), 100)
        h, w = kare.shape[:2]

        olcek = min(tw / w, th / h)
        yeni_w, yeni_h = int(w * olcek), int(h * olcek)
        self.gosterim_olcek = olcek
        self.gosterim_ofset = ((tw - yeni_w) // 2, (th - yeni_h) // 2)

        kucuk = cv2.resize(kare, (yeni_w, yeni_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB)
        self._foto = ImageTk.PhotoImage(Image.fromarray(rgb))

        self.tuval.delete("all")
        self.tuval.create_image(self.gosterim_ofset[0], self.gosterim_ofset[1],
                                anchor="nw", image=self._foto)

    def _yenile(self):
        if self.son_islenmis is not None:
            self._goster(self._roi_ciz(self.son_islenmis))

    def _tuval_to_kare(self, tx, ty):
        ox, oy = self.gosterim_ofset
        if self.gosterim_olcek <= 0:
            return (0, 0)
        x = int((tx - ox) / self.gosterim_olcek)
        y = int((ty - oy) / self.gosterim_olcek)
        if self.son_kare is not None:
            h, w = self.son_kare.shape[:2]
            x = min(max(x, 0), w - 1)
            y = min(max(y, 0), h - 1)
        return (x, y)

    def cizim_baslat(self, hangi):
        if self.son_kare is None:
            messagebox.showinfo("Bilgi", "Önce bir görüntü kaynağı açın.")
            return
        self.cizim_kipi = hangi
        self.gecici_noktalar = []
        renk = "yeşil" if hangi == "yesil" else "kırmızı"
        self.lbl_durum.configure(text=f"{renk.capitalize()} bölge çiziliyor...")
        self.rapor_yaz(f">> {renk.capitalize()} bölge çizimi başladı. "
                       f"Köşeleri tıklayın, sağ tıkla bitirin.")

    def sol_tik(self, olay):
        if self.cizim_kipi is None:
            return
        self.gecici_noktalar.append(self._tuval_to_kare(olay.x, olay.y))
        self._yenile()

    def sag_tik(self, olay):
        if self.cizim_kipi is None:
            return
        if len(self.gecici_noktalar) < 3:
            self.rapor_yaz(">> En az 3 köşe gerekli.")
            return
        if self.cizim_kipi == "yesil":
            self.roi_yesil = list(self.gecici_noktalar)
        else:
            self.roi_kirmizi = list(self.gecici_noktalar)
        self.rapor_yaz(f">> Bölge tanımlandı ({len(self.gecici_noktalar)} köşe).")
        self.cizim_kipi = None
        self.gecici_noktalar = []
        self.lbl_durum.configure(text="Bölge kaydedildi.")
        self._yenile()

    def fare_hareket(self, olay):
        if self.cizim_kipi and self.son_kare is not None:
            x, y = self._tuval_to_kare(olay.x, olay.y)
            self.alt_bar.configure(text=f"Çizim kipi: {self.cizim_kipi}   |   "
                                        f"İmleç: ({x}, {y})   |   "
                                        f"Köşe sayısı: {len(self.gecici_noktalar)}")

    def _roi_ciz(self, kare):
        g = kare.copy()
        for noktalar, renk, ad in [(self.roi_yesil, (0, 255, 0), "SOL SERIT"),
                                   (self.roi_kirmizi, (0, 0, 255), "SAG SERIT")]:
            if noktalar and len(noktalar) >= 3:
                poli = np.array(noktalar, dtype=np.int32)
                cv2.polylines(g, [poli], True, renk, 2)
                ortu = g.copy()
                cv2.fillPoly(ortu, [poli], renk)
                cv2.addWeighted(ortu, 0.12, g, 0.88, 0, g)
                ex, ey = int(poli[0][0]), int(poli[0][1])
                cv2.putText(g, ad, (ex + 4, max(ey, 18) + 18), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, renk, 2)

        if self.cizim_kipi and self.gecici_noktalar:
            renk = (0, 255, 0) if self.cizim_kipi == "yesil" else (0, 0, 255)
            for i, nokta in enumerate(self.gecici_noktalar):
                cv2.circle(g, nokta, 5, renk, -1)
                if i > 0:
                    cv2.line(g, self.gecici_noktalar[i - 1], nokta, renk, 2)
        return g

    def roi_temizle(self):
        self.roi_yesil = self.roi_kirmizi = None
        self.gecici_noktalar = []
        self.cizim_kipi = None
        self.rapor_yaz(">> Şeritler temizlendi.")
        self._yenile()

    def ekran_goruntusu(self):
        if self.son_kare is None:
            return
        os.makedirs("ciktilar", exist_ok=True)
        ad = f"ciktilar/ekran_{int(time.time())}.png"
        cv2.imwrite(ad, self.son_kare)
        self.rapor_yaz(f">> Kaydedildi: {ad}")

    def kayit_degistir(self):
        if self.yazici is None:
            if self.son_kare is None:
                return
            os.makedirs("ciktilar", exist_ok=True)
            ad = f"ciktilar/kayit_{int(time.time())}.mp4"
            h, w = self.son_kare.shape[:2]
            self.yazici = cv2.VideoWriter(
                ad, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
            self.btn_kayit.configure(text="⏹  Kaydı Durdur")
            self.rapor_yaz(f">> Kayıt başladı: {ad}")
        else:
            self.yazici.release()
            self.yazici = None
            self.btn_kayit.configure(text="⏺  Video Kaydını Başlat")
            self.rapor_yaz(">> Kayıt durduruldu.")

    def rapor_yaz(self, metin):
        self.txt_rapor.insert("end", metin + "\n")
        self.txt_rapor.see("end")
        if float(self.txt_rapor.index("end")) > 220:
            self.txt_rapor.delete("1.0", "60.0")

    def kapat(self):
        self.oynuyor = False
        self._dongu_durdur()
        if self.kap is not None:
            self.kap.release()
        if self.yazici is not None:
            self.yazici.release()
        self.destroy()


if __name__ == "__main__":
    AtolyeArayuz().mainloop()
