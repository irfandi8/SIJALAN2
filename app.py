
import base64
from pathlib import Path

import cv2
import yaml
from flask import Flask, render_template, request
from ultralytics import YOLO

app = Flask(__name__)

# ==========================================
# KONFIGURASI FOLDER
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
FOLDER_IMG = BASE_DIR / "dataset" / "images" / "test"
FOLDER_LBL = BASE_DIR / "dataset" / "labels" / "test"
YAML_PATH = BASE_DIR / "data.yaml"

# ==========================================
# MEMUAT MODEL HASIL TRAINING SIJALAN
# ==========================================

WEIGHT_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "runs_sijalan"
    / "exp_pcd_yolo-2"
    / "weights"
    / "best.pt"
)

if not WEIGHT_PATH.exists():
    raise FileNotFoundError(
        f"Model hasil training tidak ditemukan: {WEIGHT_PATH}"
    )

model = YOLO(str(WEIGHT_PATH))

print("=" * 50)
print("SISTEM SIJALAN")
print("Model aktif:", WEIGHT_PATH)
print("Kelas model:", model.names)
print("=" * 50)

# ==========================================
# TINGKAT KERUSAKAN JALAN
# ==========================================

TINGKAT_KERUSAKAN = {
    0: (
        "Ringan – Sedang (Pemantauan Dini)",
        "Retakan memanjang perlu segera ditutup agar air tidak meresap ke lapisan bawah jalan."
    ),
    1: (
        "Ringan – Sedang (Pemantauan Dini)",
        "Retakan melintang pada jalur berpotensi melebar akibat beban lalu lintas."
    ),
    2: (
        "Sedang – Tinggi (Struktural)",
        "Pola retak buaya menandakan kelelahan atau pelemahan pada struktur lapisan perkerasan."
    ),
    3: (
        "Tinggi (Prioritas Utama)",
        "Lubang jalan berisiko langsung membahayakan pengendara dan memperparah kerusakan sekitar."
    ),
    4: (
        "Evaluasi Lanjutan",
        "Kerusakan atau anomali permukaan lain yang perlu diverifikasi lebih lanjut di lapangan."
    ),
}


# ==========================================
# MEMUAT NAMA KELAS DARI DATA.YAML
# ==========================================

def muat_nama_kelas(path_yaml: Path) -> dict[int, str]:
    if not path_yaml.exists():
        return {}

    data = yaml.safe_load(
        path_yaml.read_text(encoding="utf-8")
    ) or {}

    names = data.get("names", {})

    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}

    if isinstance(names, list):
        return {
            idx: str(v)
            for idx, v in enumerate(names)
        }

    return {}


# ==========================================
# PEMROSESAN CITRA DIGITAL
# BILATERAL FILTER + CLAHE
# ==========================================

def proses_pcd(img_bgr):
    denoised = cv2.bilateralFilter(
        img_bgr,
        d=7,
        sigmaColor=50,
        sigmaSpace=50
    )

    lab = cv2.cvtColor(
        denoised,
        cv2.COLOR_BGR2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )

    l_clahe = clahe.apply(l_channel)

    merged = cv2.merge(
        (l_clahe, a_channel, b_channel)
    )

    return cv2.cvtColor(
        merged,
        cv2.COLOR_LAB2BGR
    )


# ==========================================
# MEMBERIKAN JUDUL PADA GAMBAR
# ==========================================

def beri_judul_panel(panel_bgr, teks_judul: str):
    out = panel_bgr.copy()

    cv2.rectangle(
        out,
        (8, 8),
        (460, 42),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        out,
        teks_judul,
        (16, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return out


# ==========================================
# MEMBACA LABEL DATASET
# ==========================================

def ambil_label_ids(stem: str) -> list[int]:
    lbl_path = FOLDER_LBL / f"{stem}.txt"

    if not lbl_path.exists():
        return []

    ids = set()

    for baris in lbl_path.read_text(
        encoding="utf-8"
    ).splitlines():

        bagian = baris.strip().split()

        if bagian:
            try:
                ids.add(int(float(bagian[0])))
            except ValueError:
                pass

    return sorted(ids)


# ==========================================
# DAFTAR GAMBAR DATA PENGUJIAN
# ==========================================

def daftar_gambar_uji(filter_kelas: str = "all") -> list[str]:
    if not FOLDER_IMG.exists():
        return []

    files = []

    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        files.extend(FOLDER_IMG.glob(ext))
        files.extend(FOLDER_IMG.glob(ext.upper()))

    unik = sorted(
        {p.resolve(): p for p in files}.values()
    )

    if filter_kelas == "all" or not filter_kelas.isdigit():
        return [p.stem for p in unik]

    target_id = int(filter_kelas)

    return [
        p.stem
        for p in unik
        if target_id in ambil_label_ids(p.stem)
    ]


# ==========================================
# ANALISIS DAN DETEKSI GAMBAR
# ==========================================

def analisis_gambar(stem: str, nama_kelas: dict[int, str]):

    img_path = None

    for ext in (
        ".jpg", ".jpeg", ".png", ".webp",
        ".JPG", ".JPEG", ".PNG", ".WEBP"
    ):
        kandidat = FOLDER_IMG / f"{stem}{ext}"

        if kandidat.exists():
            img_path = kandidat
            break

    if img_path is None:
        return None, "Gambar tidak ditemukan.", [], []

    asli = cv2.imread(str(img_path))

    if asli is None:
        return None, "Gagal membaca gambar.", [], []

    # =====================================
    # 1. PROSES CITRA DIGITAL
    # =====================================

    hasil_pcd = proses_pcd(asli)

    # =====================================
    # 2. DETEKSI PADA CITRA ASLI
    # =====================================

    pred_asli = model.predict(
        source=asli,
        conf=0.05,
        verbose=False
    )[0]

    # =====================================
    # 3. DETEKSI PADA CITRA HASIL PCD
    # =====================================

    pred = model.predict(
        source=hasil_pcd,
        conf=0.05,
        verbose=False
    )[0]

    # =====================================
    # 4. MENAMPILKAN HASIL PENGUJIAN
    # =====================================

    print("\n========== HASIL PENGUJIAN SIJALAN ==========")
    print("Nama gambar:", stem)
    print("Deteksi citra asli:", len(pred_asli.boxes))
    print("Deteksi citra PCD:", len(pred.boxes))

    if len(pred.boxes) > 0:
        for box in pred.boxes:

            cls_id = int(box.cls[0].item())
            conf_val = float(box.conf[0].item()) * 100

            nama = nama_kelas.get(
                cls_id,
                f"kelas_{cls_id}"
            )

            print(
                f"Kelas: {nama} | Confidence: {conf_val:.2f}%"
            )
    else:
        print("Belum ditemukan objek pada citra PCD.")

    print("=============================================\n")

    # =====================================
    # 5. GAMBAR HASIL DETEKSI
    # =====================================

    citra_deteksi = pred.plot()

    deteksi_list = []

    if pred.boxes is not None and len(pred.boxes) > 0:

        for box in pred.boxes:

            cls_id = int(box.cls[0].item())
            conf_val = float(box.conf[0].item()) * 100

            label_nama = nama_kelas.get(
                cls_id,
                f"kelas_{cls_id}"
            )

            deteksi_list.append({
                "id": cls_id,
                "nama": label_nama,
                "conf": f"{conf_val:.1f}%"
            })

    # =====================================
    # 6. MEMBACA GROUND TRUTH
    # =====================================

    ids_gt = ambil_label_ids(stem)

    teks_gt = (
        ", ".join(
            f"{i}: {nama_kelas.get(i, 'unknown')}"
            for i in ids_gt
        )
        if ids_gt
        else "Tidak ada label GT"
    )

    # =====================================
    # 7. ANALISIS TINGKAT KERUSAKAN
    # =====================================

    tingkat_info = []

    for cid in ids_gt:

        nama_c = nama_kelas.get(
            cid,
            f"kelas_{cid}"
        )

        tingkat, catatan = TINGKAT_KERUSAKAN.get(
            cid,
            (
                "Perlu Evaluasi",
                "Tingkat kerusakan perlu ditinjau lebih lanjut."
            )
        )

        tingkat_info.append({
            "label": f"{cid}: {nama_c}",
            "tingkat": tingkat,
            "catatan": catatan
        })

    # =====================================
    # 8. MEMBUAT TIGA PANEL GAMBAR
    # =====================================

    p1 = beri_judul_panel(
        cv2.resize(asli, (640, 360)),
        "1. CITRA ASLI"
    )

    p2 = beri_judul_panel(
        cv2.resize(hasil_pcd, (640, 360)),
        "2. PCD (BILATERAL + CLAHE)"
    )

    p3 = beri_judul_panel(
        cv2.resize(citra_deteksi, (640, 360)),
        f"3. DETEKSI YOLOv8 ({len(deteksi_list)} OBJEK)"
    )

    gabungan = cv2.hconcat([p1, p2, p3])

    # =====================================
    # 9. MENGUBAH GAMBAR MENJADI BASE64
    # =====================================

    ok, buf = cv2.imencode(".jpg", gabungan)

    if not ok:
        return None, teks_gt, deteksi_list, tingkat_info

    b64 = base64.b64encode(
        buf.tobytes()
    ).decode("utf-8")

    return (
        f"data:image/jpeg;base64,{b64}",
        teks_gt,
        deteksi_list,
        tingkat_info
    )


# ==========================================
# HALAMAN UTAMA FLASK
# ==========================================

@app.route("/")
def index():

    nama_kelas = muat_nama_kelas(YAML_PATH)

    kelas_filter = request.args.get(
        "kelas",
        "all"
    )

    semua_file = daftar_gambar_uji(kelas_filter)

    default_file = (
        "China_Drone_000092"
        if kelas_filter == "all"
        and "China_Drone_000092" in semua_file
        else (semua_file[0] if semua_file else "")
    )

    terpilih = request.args.get(
        "file",
        default_file
    )

    if terpilih not in semua_file and semua_file:
        terpilih = semua_file[0]

    if terpilih:
        (
            img_data,
            info_gt,
            deteksi_list,
            tingkat_info
        ) = analisis_gambar(
            terpilih,
            nama_kelas
        )
    else:
        img_data = None
        info_gt = "Tidak ada gambar."
        deteksi_list = []
        tingkat_info = []

    return render_template(
        "index.html",
        nama_kelas=nama_kelas,
        kelas=kelas_filter,
        daftar_file=semua_file,
        terpilih=terpilih,
        img_data=img_data,
        info_gt=info_gt,
        deteksi_list=deteksi_list,
        tingkat_info=tingkat_info,
        bobot_aktif=WEIGHT_PATH.name
    )


# ==========================================
# MENJALANKAN APLIKASI
# ==========================================

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
