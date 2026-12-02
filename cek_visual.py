from pathlib import Path
import cv2
import yaml

# Ubah daftar nama file di bawah ini sesuai yang ingin kamu lihat tampilan aslinya + kotak labelnya
DAFTAR_FILE = [
    "China_Drone_000092",
    "China_Drone_000053",
    "China_Drone_000099",
    "China_Drone_000286",
]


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


def main():
  folder_img = Path("dataset/images/test")
  folder_lbl = Path("dataset/labels/test")
  folder_out = Path("hasil_deteksi/cek_visual")
  folder_out.mkdir(parents=True, exist_ok=True)

  nama_kelas = muat_nama_kelas(Path("data.yaml"))

  for stem in DAFTAR_FILE:
    img_path = None
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
      kandidat = folder_img / f"{stem}{ext}"
      if kandidat.exists():
        img_path = kandidat
        break

    if img_path is None:
      print(f"Gambar tidak ditemukan: {stem}")
      continue

    lbl_path = folder_lbl / f"{stem}.txt"
    img = cv2.imread(str(img_path))
    if img is None:
      continue

    h, w, _ = img.shape
    vis = img.copy()
    kelas_ditemukan = []

    if lbl_path.exists():
      for baris in lbl_path.read_text(encoding="utf-8").splitlines():
        if not baris.strip():
          continue
        bagian = baris.split()
        if len(bagian) < 5:
          continue
        cls_id = int(float(bagian[0]))
        xc, yc, bw, bh = map(float, bagian[1:5])

        x1 = max(0, int((xc - bw / 2) * w))
        y1 = max(0, int((yc - bh / 2) * h))
        x2 = min(w - 1, int((xc + bw / 2) * w))
        y2 = min(h - 1, int((yc + bh / 2) * h))

        label_nama = nama_kelas.get(cls_id, f"kelas_{cls_id}")
        teks = f"{cls_id}: {label_nama}"
        kelas_ditemukan.append(teks)

        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            vis,
            teks,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    out_path = folder_out / f"gt_{img_path.name}"
    cv2.imwrite(str(out_path), vis)
    print(f"{stem} -> {out_path} | Label di .txt: {kelas_ditemukan}")


if __name__ == "__main__":
  main()