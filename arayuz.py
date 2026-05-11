"""
İskemik İnme – Bulanık Mantık Risk Haritası
============================================
Girdi 1: Piksel Parlaklığı       (0-255)
Girdi 2: Komşu Ortalaması 5x5    (0-255)
Girdi 3: Sol-Sağ Asimetri Skoru  (0-100)

İki mod:
  • Gerçek DICOM dosyası yükle
  • Sentetik test görüntüsü oluştur (lezyon yeri ve boyutu ayarlanabilir)

Çalıştır:  python arayuz.py
Gereksinim: pip install pydicom numpy opencv-python scikit-fuzzy matplotlib scipy
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import numpy as np

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

BG      = "#0d1117"
PANEL   = "#161b22"
BORDER  = "#30363d"
ACCENT  = "#58a6ff"
GREEN   = "#3fb950"
ORANGE  = "#d29922"
RED     = "#f85149"
TEXT    = "#e6edf3"
SUBTEXT = "#8b949e"
BTN_BG  = "#21262d"


# ═════════════════════════════════════════════════════════
# SENTETİK BEYİN GÖRÜNTÜSÜ ÜRETİCİ
# ═════════════════════════════════════════════════════════

def generate_synthetic_brain(size=512, lesion_side='left',
                              lesion_x=0.65, lesion_y=0.6,
                              lesion_radius=45, lesion_intensity=55):
    """
    Gerçekçi sentetik beyin CT görüntüsü üretir.

    Katmanlar:
      1. Elips beyin taban dokusu (~128 parlaklık)
      2. Beyin kıvrımları (doğal dalgalanma, her iki taraf simetrik)
      3. Ventrikül boşlukları (ortada koyu elips, ~15 parlaklık)
      4. Falx cerebri (orta çizgide ince koyu şerit)
      5. İskemik lezyon (bir tarafta koyu alan, karşı tarafta yok)
      6. Gaussian gürültü

    Parametreler:
      lesion_side     : 'left' veya 'right'
      lesion_x/y      : Lezyon merkezi (0-1 arası, beyin koordinatı)
      lesion_radius   : Lezyon yarıçapı (piksel)
      lesion_intensity: Lezyon parlaklığı (düşük = daha koyu = daha belirgin)
    """
    img = np.zeros((size, size), dtype=np.float32)
    cx, cy = size // 2, size // 2

    # ── 1. Beyin taban dokusu ──────────────────────────
    Y, X = np.ogrid[:size, :size]
    brain_ellipse = ((X - cx) / (size * 0.38))**2 + ((Y - cy) / (size * 0.44))**2
    brain_mask = brain_ellipse < 1.0
    img[brain_mask] = 128

    # ── 2. Beyin kıvrımları (her iki taraf simetrik) ──
    # Sinüs dalgalarıyla doğal kıvrım efekti
    for freq, amp in [(8, 12), (12, 7), (18, 4)]:
        wave_x = amp * np.sin(freq * np.pi * (X - cx) / size)
        wave_y = amp * np.sin(freq * np.pi * (Y - cy) / size)
        gyri = wave_x + wave_y
        img[brain_mask] += gyri[brain_mask] * 0.4

    # Kıvrım çizgileri (sulci) — her iki tarafta eşit
    for i in range(6):
        angle = i * np.pi / 3
        sx = cx + (size * 0.25) * np.cos(angle)
        sy = cy + (size * 0.25) * np.sin(angle)
        sulcus = ((X - sx)**2 + (Y - sy)**2) < (18**2)
        img[sulcus & brain_mask] -= 25

    # ── 3. Ventrikül boşlukları (orta, koyu) ─────────
    vent_left  = ((X - (cx - 35)) / 22)**2 + ((Y - cy) / 35)**2 < 1
    vent_right = ((X - (cx + 35)) / 22)**2 + ((Y - cy) / 35)**2 < 1
    img[vent_left  & brain_mask] = 15
    img[vent_right & brain_mask] = 15

    # ── 4. Falx cerebri (orta ince çizgi) ─────────────
    falx = (np.abs(X - cx) < 3) & brain_mask
    img[falx] = 20

    # ── 5. İskemik lezyon (asimetrik!) ───────────────
    # Lezyon koordinatını beyin koordinatına çevir
    lx = int(cx + (lesion_x - 0.5) * size * 0.7)
    ly = int(cy + (lesion_y - 0.5) * size * 0.85)

    # Sağ/Sol tarafa göre yansıt
    if lesion_side == 'right':
        lx = cx + abs(lx - cx)
    else:
        lx = cx - abs(lx - cx)

    # Lezyon maskesi (yumuşak kenar)
    dist_lesion = np.sqrt((X - lx)**2 + (Y - ly)**2)
    lesion_mask = dist_lesion < lesion_radius

    # Lezyon içi: koyu (iskemik ödem)
    # Kenar → merkeze doğru giderek koyulaşır (penumbra efekti)
    lesion_intensity_map = lesion_intensity + (dist_lesion / lesion_radius) * 30
    img[lesion_mask & brain_mask] = lesion_intensity_map[lesion_mask & brain_mask]

    # ── 6. Gaussian gürültü ───────────────────────────
    noise = np.random.normal(0, 6, (size, size)).astype(np.float32)
    img += noise

    # Normalize
    img = np.clip(img, 0, 255).astype(np.uint8)
    img[~brain_mask] = 0

    return img, brain_mask.astype(np.uint8) * 255


# ═════════════════════════════════════════════════════════
# PIPELINE FONKSİYONLARI
# ═════════════════════════════════════════════════════════

def load_dicom(path):
    import pydicom, cv2
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    slope     = float(getattr(ds, "RescaleSlope",     1))
    intercept = float(getattr(ds, "RescaleIntercept", 0))
    img = img * slope + intercept
    wl, ww = 40.0, 80.0
    lo, hi = wl - ww / 2, wl + ww / 2
    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo) * 255.0
    img = img.astype(np.uint8)
    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_LINEAR)
    return img

def denoise(img):
    import cv2
    return cv2.GaussianBlur(img, (3, 3), sigmaX=0.8)

def skull_strip(img):
    import cv2
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    brain_mask = (labels == largest).astype(np.uint8) * 255
    flood = brain_mask.copy()
    h, w = flood.shape
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    filled = cv2.bitwise_not(flood)
    brain_mask = cv2.bitwise_or(brain_mask, filled)
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8, 8))
    brain_mask = cv2.erode(brain_mask, erode_k, iterations=2)
    masked = cv2.bitwise_and(img, img, mask=brain_mask)
    return brain_mask, masked

def compute_neighbor_avg(img, ksize=5):
    from scipy.ndimage import uniform_filter
    return uniform_filter(img.astype(np.float32), size=ksize)

def compute_asymmetry(img, brain_mask):
    """
    Sol-Sağ Asimetri Skoru (0-100).
    Beynin anatomik merkezine göre mirror alır.
    Ventrikül ve kenar pikselleri hariç tutulur.
    """
    import cv2
    h, w = img.shape
    M = cv2.moments(brain_mask)
    mid = int(M["m10"] / M["m00"]) if M["m00"] > 0 else w // 2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (12, 12))
    eroded_mask = cv2.erode(brain_mask, kernel, iterations=1)

    img_f = img.astype(np.float32)
    left  = img_f[:, :mid]
    right = img_f[:, mid:]
    min_w = min(left.shape[1], right.shape[1])
    left  = left[:,  -min_w:]
    right = right[:, :min_w]
    right_flip = np.fliplr(right)

    diff = np.abs(left - right_flip)
    score_left  = np.clip(diff / 60.0 * 100.0, 0, 100)
    score_right = np.fliplr(score_left)

    asym = np.zeros((h, w), dtype=np.float32)
    asym[:, :min_w]   = score_left
    asym[:, w-min_w:] = score_right

    asym[img < 22] = 0
    asym[eroded_mask == 0] = 0
    return asym

def build_fuzzy_system():
    import skfuzzy as fuzz
    from skfuzzy import control as ctrl

    parlaklik = ctrl.Antecedent(np.arange(0, 256, 1), 'parlaklik')
    komsu     = ctrl.Antecedent(np.arange(0, 256, 1), 'komsu')
    asimetri  = ctrl.Antecedent(np.arange(0, 101, 1), 'asimetri')
    risk      = ctrl.Consequent(np.arange(0, 101, 1), 'risk')

    parlaklik['koyu']   = fuzz.trapmf(parlaklik.universe, [0,   0,  60,  90])
    parlaklik['normal'] = fuzz.trimf( parlaklik.universe, [70, 128, 185])
    parlaklik['parlak'] = fuzz.trapmf(parlaklik.universe, [165, 200, 255, 255])

    komsu['dusuk']  = fuzz.trapmf(komsu.universe, [0,   0,  60,  90])
    komsu['orta']   = fuzz.trimf( komsu.universe, [70, 128, 185])
    komsu['yuksek'] = fuzz.trapmf(komsu.universe, [165, 200, 255, 255])

    asimetri['dusuk']  = fuzz.trapmf(asimetri.universe, [0,  0, 15, 30])
    asimetri['orta']   = fuzz.trimf( asimetri.universe, [20, 45, 65])
    asimetri['yuksek'] = fuzz.trapmf(asimetri.universe, [55, 70, 100, 100])

    risk['dusuk']  = fuzz.trapmf(risk.universe, [0,  0, 15, 28])
    risk['orta']   = fuzz.trimf( risk.universe, [22, 42, 60])
    risk['yuksek'] = fuzz.trapmf(risk.universe, [52, 62, 70, 70])

    rules = [
        # Koyu piksel
        ctrl.Rule(parlaklik['koyu'] & komsu['dusuk']  & asimetri['dusuk'],  risk['dusuk']),   # 1
        ctrl.Rule(parlaklik['koyu'] & komsu['dusuk']  & asimetri['orta'],   risk['orta']),    # 2
        ctrl.Rule(parlaklik['koyu'] & komsu['dusuk']  & asimetri['yuksek'], risk['yuksek']),  # 3 ← Lezyon
        ctrl.Rule(parlaklik['koyu'] & komsu['orta']   & asimetri['dusuk'],  risk['dusuk']),   # 4
        ctrl.Rule(parlaklik['koyu'] & komsu['orta']   & asimetri['orta'],   risk['orta']),    # 5
        ctrl.Rule(parlaklik['koyu'] & komsu['orta']   & asimetri['yuksek'], risk['orta']),    # 6
        ctrl.Rule(parlaklik['koyu'] & komsu['yuksek'] & asimetri['dusuk'],  risk['dusuk']),   # 7
        ctrl.Rule(parlaklik['koyu'] & komsu['yuksek'] & asimetri['orta'],   risk['dusuk']),   # 8
        ctrl.Rule(parlaklik['koyu'] & komsu['yuksek'] & asimetri['yuksek'], risk['dusuk']),   # 9
        # Normal piksel
        ctrl.Rule(parlaklik['normal'] & komsu['dusuk']  & asimetri['dusuk'],  risk['dusuk']), # 10
        ctrl.Rule(parlaklik['normal'] & komsu['dusuk']  & asimetri['orta'],   risk['orta']),  # 11
        ctrl.Rule(parlaklik['normal'] & komsu['dusuk']  & asimetri['yuksek'], risk['orta']),  # 12
        ctrl.Rule(parlaklik['normal'] & komsu['orta']   & asimetri['dusuk'],  risk['dusuk']), # 13
        ctrl.Rule(parlaklik['normal'] & komsu['orta']   & asimetri['orta'],   risk['dusuk']), # 14
        ctrl.Rule(parlaklik['normal'] & komsu['orta']   & asimetri['yuksek'], risk['orta']),  # 15
        ctrl.Rule(parlaklik['normal'] & komsu['yuksek'] & asimetri['dusuk'],  risk['dusuk']), # 16
        ctrl.Rule(parlaklik['normal'] & komsu['yuksek'] & asimetri['orta'],   risk['dusuk']), # 17
        ctrl.Rule(parlaklik['normal'] & komsu['yuksek'] & asimetri['yuksek'], risk['dusuk']), # 18
        # Parlak piksel
        ctrl.Rule(parlaklik['parlak'] & komsu['dusuk']  & asimetri['dusuk'],  risk['dusuk']), # 19
        ctrl.Rule(parlaklik['parlak'] & komsu['dusuk']  & asimetri['orta'],   risk['dusuk']), # 20
        ctrl.Rule(parlaklik['parlak'] & komsu['dusuk']  & asimetri['yuksek'], risk['dusuk']), # 21
        ctrl.Rule(parlaklik['parlak'] & komsu['orta']   & asimetri['dusuk'],  risk['dusuk']), # 22
        ctrl.Rule(parlaklik['parlak'] & komsu['orta']   & asimetri['orta'],   risk['dusuk']), # 23
        ctrl.Rule(parlaklik['parlak'] & komsu['orta']   & asimetri['yuksek'], risk['dusuk']), # 24
        ctrl.Rule(parlaklik['parlak'] & komsu['yuksek'] & asimetri['dusuk'],  risk['dusuk']), # 25
        ctrl.Rule(parlaklik['parlak'] & komsu['yuksek'] & asimetri['orta'],   risk['dusuk']), # 26
        ctrl.Rule(parlaklik['parlak'] & komsu['yuksek'] & asimetri['yuksek'], risk['dusuk']), # 27
    ]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))

def run_fuzzy_map(img_masked, komsu_map, asim_map, brain_mask, block=4, cb=None):
    import cv2
    h, w = img_masked.shape
    bh, bw = h // block, w // block
    p_s = cv2.resize(img_masked.astype(np.float32), (bw, bh), interpolation=cv2.INTER_AREA)
    k_s = cv2.resize(komsu_map,                     (bw, bh), interpolation=cv2.INTER_AREA)
    a_s = cv2.resize(asim_map,                      (bw, bh), interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(brain_mask,                    (bw, bh), interpolation=cv2.INTER_NEAREST)
    score_small = np.zeros((bh, bw), dtype=np.float32)
    sim = build_fuzzy_system()
    ys, xs = np.where(m_s > 0)
    total = len(ys)
    for i, (y, x) in enumerate(zip(ys, xs)):
        if cb and i % 2000 == 0:
            cb(int(100 * i / total))
        sim.input['parlaklik'] = float(np.clip(p_s[y, x], 0, 255))
        sim.input['komsu']     = float(np.clip(k_s[y, x], 0, 255))
        sim.input['asimetri']  = float(np.clip(a_s[y, x], 0, 100))
        try:
            sim.compute()
            score_small[y, x] = sim.output['risk']
        except Exception:
            score_small[y, x] = 0.0
    if cb: cb(100)
    score_full = cv2.resize(score_small, (w, h), interpolation=cv2.INTER_LINEAR)
    score_full[brain_mask == 0] = 0
    return score_full

def make_overlay(img_masked, score, brain_mask, alpha=0.6):
    cmap = plt.get_cmap('hot')
    colored = (cmap(score / 70.0)[:, :, :3] * 255).astype(np.uint8)
    base = np.stack([img_masked] * 3, axis=-1)
    overlay = base.copy()
    risky = (brain_mask > 0) & (score > 8)
    overlay[risky] = (
        (1 - alpha) * base[risky].astype(np.float32) +
        alpha * colored[risky].astype(np.float32)
    ).astype(np.uint8)
    return overlay


# ═════════════════════════════════════════════════════════
# ARAYÜZ
# ═════════════════════════════════════════════════════════

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("İskemik İnme – Bulanık Mantık Risk Haritası")
        self.geometry("1200x800")
        self.minsize(1000, 680)
        self.configure(bg=BG)
        self.resizable(True, True)

        self.dcm_path   = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="DCM dosyası seçin veya Sentetik Test yapın.")
        self.progress   = tk.DoubleVar(value=0)

        # Sentetik parametreler
        self.syn_side    = tk.StringVar(value="left")
        self.syn_radius  = tk.IntVar(value=45)
        self.syn_intense = tk.IntVar(value=55)

        self.result_img    = None
        self.result_masked = None
        self.result_score  = None
        self.result_mask   = None
        self.is_synthetic  = False

        self._build_ui()

    def _build_ui(self):
        # Başlık
        header = tk.Frame(self, bg=BG, pady=14)
        header.pack(fill="x", padx=24)
        tk.Label(header, text="🧠", font=("Segoe UI Emoji", 24),
                 bg=BG, fg=ACCENT).pack(side="left", padx=(0, 10))
        tf = tk.Frame(header, bg=BG)
        tf.pack(side="left")
        tk.Label(tf, text="İskemik İnme Risk Haritası",
                 font=("Segoe UI", 17, "bold"), bg=BG, fg=TEXT).pack(anchor="w")
        tk.Label(tf, text="Bulanık Mantık  •  Mamdani  •  27 Kural  •  Piksel Parlaklığı | Komşu Ortalaması | Asimetri",
                 font=("Segoe UI", 8), bg=BG, fg=SUBTEXT).pack(anchor="w")

        # Dosya çubuğu
        fb = tk.Frame(self, bg=PANEL, padx=16, pady=10,
                      highlightbackground=BORDER, highlightthickness=1)
        fb.pack(fill="x", padx=24, pady=(0, 6))
        tk.Label(fb, text="DICOM:", font=("Segoe UI", 9),
                 bg=PANEL, fg=SUBTEXT).pack(side="left", padx=(0, 6))
        tk.Label(fb, textvariable=self.dcm_path,
                 font=("Consolas", 8), bg=PANEL, fg=ACCENT,
                 anchor="w", width=50).pack(side="left", fill="x", expand=True)
        self._btn(fb, "📂 Dosya Seç", self._pick_file).pack(side="right", padx=(6, 0))
        self.run_btn = self._btn(fb, "▶ Analizi Başlat", self._start_real, accent=True)
        self.run_btn.pack(side="right")

        # Sentetik test çubuğu
        sb = tk.Frame(self, bg=PANEL, padx=16, pady=10,
                      highlightbackground="#3fb950", highlightthickness=1)
        sb.pack(fill="x", padx=24, pady=(0, 6))

        tk.Label(sb, text="🧪 Sentetik Test:", font=("Segoe UI", 9, "bold"),
                 bg=PANEL, fg=GREEN).pack(side="left", padx=(0, 12))

        tk.Label(sb, text="Lezyon Tarafı:", font=("Segoe UI", 8),
                 bg=PANEL, fg=SUBTEXT).pack(side="left")
        for val, lbl in [("left", "Sol"), ("right", "Sağ")]:
            tk.Radiobutton(sb, text=lbl, variable=self.syn_side, value=val,
                           font=("Segoe UI", 8), bg=PANEL, fg=TEXT,
                           selectcolor=BG, activebackground=PANEL).pack(side="left", padx=3)

        tk.Label(sb, text="  Yarıçap:", font=("Segoe UI", 8),
                 bg=PANEL, fg=SUBTEXT).pack(side="left")
        tk.Scale(sb, variable=self.syn_radius, from_=20, to=80,
                 orient="horizontal", length=90, bg=PANEL, fg=TEXT,
                 highlightthickness=0, troughcolor=BG, font=("Segoe UI", 7)).pack(side="left")

        tk.Label(sb, text="  Yoğunluk:", font=("Segoe UI", 8),
                 bg=PANEL, fg=SUBTEXT).pack(side="left")
        tk.Scale(sb, variable=self.syn_intense, from_=20, to=90,
                 orient="horizontal", length=90, bg=PANEL, fg=TEXT,
                 highlightthickness=0, troughcolor=BG, font=("Segoe UI", 7)).pack(side="left")
        tk.Label(sb, text="(düşük=koyu)", font=("Segoe UI", 7),
                 bg=PANEL, fg=SUBTEXT).pack(side="left", padx=(2, 10))

        self._btn(sb, "🧪 Sentetik Oluştur & Analiz Et",
                  self._start_synthetic, accent=False).pack(side="right")

        # İlerleme
        pf = tk.Frame(self, bg=BG)
        pf.pack(fill="x", padx=24, pady=(0, 4))
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("C.Horizontal.TProgressbar",
                         troughcolor=PANEL, background=ACCENT,
                         bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT)
        ttk.Progressbar(pf, variable=self.progress, maximum=100,
                        style="C.Horizontal.TProgressbar").pack(side="left", fill="x", expand=True)
        tk.Label(pf, textvariable=self.status_var,
                 font=("Segoe UI", 9), bg=BG, fg=SUBTEXT,
                 anchor="w", width=45).pack(side="left", padx=(10, 0))

        # İçerik
        content = tk.Frame(self, bg=BG)
        content.pack(fill="both", expand=True, padx=24, pady=(4, 16))

        self.canvas_frame = tk.Frame(content, bg=PANEL,
                                      highlightbackground=BORDER, highlightthickness=1)
        self.canvas_frame.pack(side="left", fill="both", expand=True)
        tk.Label(self.canvas_frame,
                 text="DCM yükleyin veya Sentetik Test yapın",
                 font=("Segoe UI", 11), bg=PANEL, fg=BORDER).place(relx=.5, rely=.5, anchor="center")

        right = tk.Frame(content, bg=BG, width=210)
        right.pack(side="right", fill="y", padx=(12, 0))
        right.pack_propagate(False)
        self._build_info_panel(right)

    def _build_info_panel(self, parent):
        tk.Label(parent, text="RİSK SKORU", font=("Segoe UI", 10, "bold"),
                 bg=BG, fg=SUBTEXT, anchor="w").pack(fill="x", pady=(0, 6))

        card = tk.Frame(parent, bg=PANEL, padx=12, pady=10,
                        highlightbackground=ACCENT, highlightthickness=1)
        card.pack(fill="x", pady=4)
        tk.Label(card, text="Hot Colormap", font=("Segoe UI", 9, "bold"),
                 bg=PANEL, fg=ACCENT).pack(anchor="w", pady=(0, 5))
        for sym, color, label in [
            ("■", "#ffffff", "Çok Yüksek Risk"),
            ("■", "#ff4400", "Yüksek Risk"),
            ("■", "#ff9900", "Orta Risk"),
            ("■", "#550000", "Düşük Risk"),
            ("■", "#000000", "Risk Yok"),
        ]:
            row = tk.Frame(card, bg=PANEL)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=sym, font=("Segoe UI", 11), bg=PANEL, fg=color).pack(side="left")
            tk.Label(row, text=label, font=("Segoe UI", 8), bg=PANEL, fg=TEXT).pack(side="left", padx=3)

        tk.Frame(parent, bg=BG, height=10).pack()
        tk.Label(parent, text="DOKU DAĞILIMI", font=("Segoe UI", 10, "bold"),
                 bg=BG, fg=SUBTEXT, anchor="w").pack(fill="x", pady=(0, 4))

        self.stat_cards = {}
        for key, label, color in [
            ("dusuk",  "Düşük (0-33)",   GREEN),
            ("orta",   "Orta (34-66)",   ORANGE),
            ("yuksek", "Yüksek (67-100)", RED),
        ]:
            c = tk.Frame(parent, bg=PANEL, padx=10, pady=7,
                         highlightbackground=color, highlightthickness=1)
            c.pack(fill="x", pady=3)
            tk.Label(c, text=label, font=("Segoe UI", 8), bg=PANEL, fg=color).pack(anchor="w")
            v = tk.StringVar(value="—")
            tk.Label(c, textvariable=v, font=("Segoe UI", 15, "bold"),
                     bg=PANEL, fg=TEXT).pack(anchor="w")
            self.stat_cards[key] = v

        tk.Frame(parent, bg=BG, height=8).pack()
        self.save_btn = self._btn(parent, "💾 PNG Kaydet", self._save_result, width=22)
        self.save_btn.pack(fill="x")
        self.save_btn.config(state="disabled")
        tk.Frame(parent, bg=BG, height=5).pack()
        self._btn(parent, "📊 Üyelik Fonksiyonları",
                  self._show_membership, width=22).pack(fill="x")

    def _btn(self, parent, text, cmd, accent=False, width=None):
        kw = {"font": ("Segoe UI", 9, "bold"),
              "bg": ACCENT if accent else BTN_BG,
              "fg": "#0d1117" if accent else TEXT,
              "activebackground": "#30363d", "activeforeground": TEXT,
              "relief": "flat", "padx": 10, "pady": 5,
              "cursor": "hand2", "command": cmd, "bd": 0}
        if width: kw["width"] = width
        return tk.Button(parent, text=text, **kw)

    def _pick_file(self):
        path = filedialog.askopenfilename(
            title="DICOM Dosyası Seç",
            filetypes=[("DICOM", "*.dcm"), ("Tüm Dosyalar", "*.*")])
        if path:
            self.dcm_path.set(path)
            self.status_var.set("Dosya seçildi.")
            self.progress.set(0)

    def _start_real(self):
        path = self.dcm_path.get()
        if not path:
            messagebox.showwarning("Dosya Yok", "Lütfen önce bir DCM dosyası seçin.")
            return
        if not os.path.exists(path):
            messagebox.showerror("Hata", "Dosya bulunamadı.")
            return
        self.is_synthetic = False
        self.run_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.progress.set(0)
        threading.Thread(target=self._pipeline_real, args=(path,), daemon=True).start()

    def _start_synthetic(self):
        self.is_synthetic = True
        self.save_btn.config(state="disabled")
        self.progress.set(0)
        threading.Thread(target=self._pipeline_synthetic, daemon=True).start()

    def _pipeline_real(self, path):
        try:
            def upd(msg, val):
                self.status_var.set(msg); self.progress.set(val)

            upd("DICOM okunuyor...", 5)
            img = load_dicom(path)
            upd("Gürültü temizleniyor...", 15)
            img_clean = denoise(img)
            upd("Skull stripping...", 25)
            brain_mask, img_masked = skull_strip(img_clean)
            upd("Komşu ortalaması...", 35)
            komsu_map = compute_neighbor_avg(img_masked)
            upd("Asimetri hesaplanıyor...", 45)
            asim_map = compute_asymmetry(img_masked, brain_mask)

            def cb(p):
                self.progress.set(50 + p * 0.45)
                self.status_var.set(f"Bulanık çıkarım: %{p}")

            score_map = run_fuzzy_map(img_masked, komsu_map, asim_map, brain_mask, cb=cb)
            self.result_img    = img
            self.result_masked = img_masked
            self.result_score  = score_map
            self.result_mask   = brain_mask
            self.after(0, self._show_result)
        except Exception:
            import traceback
            err = traceback.format_exc()
            self.after(0, lambda: messagebox.showerror("Hata", err))
            self.after(0, lambda: self.run_btn.config(state="normal"))

    def _pipeline_synthetic(self):
        try:
            def upd(msg, val):
                self.status_var.set(msg); self.progress.set(val)

            upd("Sentetik beyin oluşturuluyor...", 10)
            img, brain_mask = generate_synthetic_brain(
                size=512,
                lesion_side=self.syn_side.get(),
                lesion_radius=self.syn_radius.get(),
                lesion_intensity=self.syn_intense.get()
            )

            upd("Gürültü temizleniyor...", 20)
            img_clean = denoise(img)
            img_masked = img_clean  # sentetik zaten maskelenmiş

            upd("Komşu ortalaması...", 35)
            komsu_map = compute_neighbor_avg(img_masked)

            upd("Asimetri hesaplanıyor...", 45)
            asim_map = compute_asymmetry(img_masked, brain_mask)

            def cb(p):
                self.progress.set(50 + p * 0.45)
                self.status_var.set(f"Bulanık çıkarım: %{p}")

            score_map = run_fuzzy_map(img_masked, komsu_map, asim_map, brain_mask, cb=cb)
            self.result_img    = img
            self.result_masked = img_masked
            self.result_score  = score_map
            self.result_mask   = brain_mask
            self.after(0, self._show_result)
        except Exception:
            import traceback
            err = traceback.format_exc()
            self.after(0, lambda: messagebox.showerror("Hata", err))

    def _show_result(self):
        mask  = self.result_mask
        score = self.result_score
        total = max(np.sum(mask > 0), 1)
        lo  = np.sum((mask > 0) & (score <= 33))
        mid = np.sum((mask > 0) & (score > 33) & (score <= 66))
        hi  = np.sum((mask > 0) & (score > 66))

        self.stat_cards["dusuk"].set( f"%{100*lo/total:.1f}")
        self.stat_cards["orta"].set(  f"%{100*mid/total:.1f}")
        self.stat_cards["yuksek"].set(f"%{100*hi/total:.1f}")

        for w in self.canvas_frame.winfo_children():
            w.destroy()

        overlay = make_overlay(self.result_masked, score, mask)

        fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
        fig.patch.set_facecolor("#161b22")
        title_prefix = "🧪 " if self.is_synthetic else ""

        data = [
            (self.result_img,    "gray", None,    f"{title_prefix}Beyin Görüntüsü"),
            (self.result_masked, "gray", None,    "Skull Strip"),
            (score,              "hot",  (0, 70), "Risk Haritası"),
            (overlay,            None,   None,    "CT + Risk Overlay"),
        ]
        for ax, (img, cmap, vr, title) in zip(axes, data):
            ax.set_facecolor("#161b22")
            kw = {"cmap": cmap}
            if vr: kw["vmin"], kw["vmax"] = vr
            im = ax.imshow(img, **kw)
            ax.set_title(title, color="#e6edf3", fontsize=9, pad=5)
            ax.axis("off")
            if "Risk" in title and cmap:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(
                    labelcolor='white', labelsize=7)

        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        label = "🧪 Sentetik analiz tamamlandı!" if self.is_synthetic else "✅ Analiz tamamlandı!"
        self.status_var.set(label)
        self.progress.set(100)
        self.run_btn.config(state="normal")
        self.save_btn.config(state="normal")

    def _save_result(self):
        if self.result_score is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png")],
            initialfile="risk_harita.png")
        if not path:
            return
        overlay = make_overlay(self.result_masked, self.result_score, self.result_mask)
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.patch.set_facecolor("#0d1117")
        data = [
            (self.result_img,    "gray", None,    "Beyin Görüntüsü"),
            (self.result_masked, "gray", None,    "Skull Strip"),
            (self.result_score,  "hot",  (0, 70), "Risk Haritası"),
            (overlay,            None,   None,    "CT + Risk Overlay"),
        ]
        for ax, (img, cmap, vr, title) in zip(axes, data):
            ax.set_facecolor("#0d1117")
            kw = {"cmap": cmap}
            if vr: kw["vmin"], kw["vmax"] = vr
            im = ax.imshow(img, **kw)
            ax.set_title(title, color="white", fontsize=13, pad=8)
            ax.axis("off")
            if "Risk" in title and cmap:
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelcolor='white')
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        messagebox.showinfo("Kaydedildi", f"Kaydedildi:\n{path}")

    def _show_membership(self):
        import skfuzzy as fuzz
        win = tk.Toplevel(self)
        win.title("Üyelik Fonksiyonları")
        win.configure(bg=BG)
        win.geometry("950x440")
        u_p = np.arange(0, 256, 1)
        u_a = np.arange(0, 101, 1)
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        fig.patch.set_facecolor("#161b22")
        configs = [
            ("Piksel Parlaklığı (0-255)", u_p, [
                ("Koyu",   "#f85149", fuzz.trapmf(u_p, [0,   0,  60,  90])),
                ("Normal", "#58a6ff", fuzz.trimf( u_p, [70, 128, 185])),
                ("Parlak", "#3fb950", fuzz.trapmf(u_p, [165, 200, 255, 255])),
            ]),
            ("Komşu Ortalaması (0-255)", u_p, [
                ("Düşük",  "#f85149", fuzz.trapmf(u_p, [0,   0,  60,  90])),
                ("Orta",   "#58a6ff", fuzz.trimf( u_p, [70, 128, 185])),
                ("Yüksek", "#3fb950", fuzz.trapmf(u_p, [165, 200, 255, 255])),
            ]),
            ("Asimetri Skoru (0-100)", u_a, [
                ("Düşük",  "#3fb950", fuzz.trapmf(u_a, [0,  0, 15, 30])),
                ("Orta",   "#d29922", fuzz.trimf( u_a, [20, 45, 65])),
                ("Yüksek", "#f85149", fuzz.trapmf(u_a, [55, 70, 100, 100])),
            ]),
        ]
        for ax, (title, univ, curves) in zip(axes, configs):
            ax.set_facecolor("#1c2128")
            ax.tick_params(colors=SUBTEXT)
            for spine in ax.spines.values():
                spine.set_edgecolor(BORDER)
            for label, color, mf in curves:
                ax.plot(univ, mf, color=color, lw=2.5, label=label)
                ax.fill_between(univ, mf, alpha=0.15, color=color)
            ax.set_title(title, color=TEXT, fontsize=9, pad=6)
            ax.legend(fontsize=8, labelcolor=TEXT, framealpha=0, loc="upper right")
            ax.set_ylim(-0.05, 1.15)
        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)


if __name__ == "__main__":
    app = App()
    app.mainloop()