from pathlib import Path
import cv2
from ultralytics import YOLO
import yaml


def proses_pcd(img_bgr):
  denoised = cv2.bilateralFilter(img_bgr, d=7, sigmaColor=50, sigmaSpace=50)
  lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
  l_channel, a_channel, b_channel = cv2.split(lab)

  clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
  l_clahe = clahe.apply(l_channel)

  merged = cv2.merge((l_clahe, a_channel, b_channel))
  return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def beri_judul_panel(panel_bgr, teks_judul):
  out = panel_bgr.copy()
  cv2.rectangle(out, (8, 8), (440, 42), (0, 0, 0), -1)
  cv2.putText(
      out,
      teks_judul,
      (16, 31),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.60,
      (255, 255, 255),
      2,
      cv2.LINE_AA,
  )
  return out


def muat_nama_kelas(path_yaml: Path):
  if not path_yaml.exists():
    return {}
  data = yaml.safe_load(path_yaml.read_text(encoding="utf-8")) or {}
  names = data.get("names", {})
  if isinstance(names, dict):
    return {int(k): str(v) for k, v in names.items()}
  if isinstance(names, list):
    return {idx: str(v) for idx, v in enumerate(names)}
  return {}


def ambil_label_file(lbl_path: Path):
  if not lbl_path.exists():
    return []
  ids = set()
  for baris in lbl_path.read_text(encoding="utf-8").splitlines():
    bagian = baris.strip().split()
    if bagian:
      try:
        ids.add(int(float(bagian[0])))
      except ValueError:
        pass
  return sorted(ids)


def cari_gambar_pilihan(folder_uji: Path, folder_label: Path, daftar_stem):
  hasil = []
  for stem in daftar_stem:
    img_path = None
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
      kandidat = folder_uji / f"{stem}{ext}"
      if kandidat.exists():
        img_path = kandidat
        break
    if img_path is not None:
      lbl_path = folder_label / f"{stem}.txt"
      hasil.append((img_path, ambil_label_file(lbl_path)))
  return hasil


def cari_gambar_sesuai_kelas(
    folder_uji: Path, folder_label: Path, target_kelas=None, batas: int = 5
):
  if not folder_uji.exists():
    return []

  file_gambar = []
  for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
    file_gambar.extend(folder_uji.glob(ext))
    file_gambar.extend(folder_uji.glob(ext.upper()))

  unik = sorted({p.resolve(): p for p in file_gambar}.values())
  hasil = []

  for img_path in unik:
    daftar_id = ambil_label_file(folder_label / f"{img_path.stem}.txt")
    if not daftar_id:
      continue
    if target_kelas is None or int(target_kelas) in daftar_id:
      hasil.append((img_path, daftar_id))
    if len(hasil) >= batas:
      break

  return hasil


def main():
  folder_uji = Path("dataset/images/test")
  folder_label = Path("dataset/labels/test")
  folder_hasil = Path("hasil_deteksi")
  folder_hasil.mkdir(parents=True, exist_ok=True)

  nama_kelas = muat_nama_kelas(Path("data.yaml"))

  # Isi nama file yang sudah kamu cek dan cocok visualnya.
  # Jika dikosongkan [], skrip otomatis memakai TARGET_KELAS dan BATAS_GAMBAR.
  DAFTAR_FILE_PILIHAN = [
      "China_Drone_000092",
      "China_Drone_000053",
      "China_Drone_000099",
      "China_Drone_000286",
  ]
  TARGET_KELAS = None
  BATAS_GAMBAR = 5

  if DAFTAR_FILE_PILIHAN:
    kandidat = cari_gambar_pilihan(folder_uji, folder_label, DAFTAR_FILE_PILIHAN)
  else:
    kandidat = cari_gambar_sesuai_kelas(
        folder_uji, folder_label, target_kelas=TARGET_KELAS, batas=BATAS_GAMBAR
    )

  if not kandidat:
    print("Tidak ada gambar yang cocok ditemukan.")
    return

  model = YOLO("yolov8n.pt")

  for img_path, daftar_id in kandidat:
    asli = cv2.imread(str(img_path))
    if asli is None:
      continue

    hasil_pcd = proses_pcd(asli)
    hasil_prediksi = model.predict(source=hasil_pcd, conf=0.25, verbose=False)
    citra_deteksi = hasil_prediksi[0].plot()
    jumlah_box = len(hasil_prediksi[0].boxes)

    teks_gt = (
        ", ".join(f"{i}:{nama_kelas.get(i, 'unknown')}" for i in daftar_id)
        if daftar_id
        else "tanpa label"
    )
    panel_asli = beri_judul_panel(
        cv2.resize(asli, (640, 360)), f"1. ASLI [{teks_gt}]"
    )
    panel_pcd = beri_judul_panel(
        cv2.resize(hasil_pcd, (640, 360)), "2. PCD (DENOISE + CLAHE)"
    )
    panel_deteksi = beri_judul_panel(
        cv2.resize(citra_deteksi, (640, 360)), f"3. DETEKSI (BOX:{jumlah_box})"
    )

    gabungan = cv2.hconcat([panel_asli, panel_pcd, panel_deteksi])
    file_keluaran = folder_hasil / f"sijalan_{img_path.stem}.jpg"
    cv2.imwrite(str(file_keluaran), gabungan)
    print(f"Tersimpan: {file_keluaran} | Label GT: {teks_gt}")

  print("Selesai! Hasil 3 panel tersimpan di folder hasil_deteksi.")


if __name__ == "__main__":
  main()