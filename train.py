from pathlib import Path
from ultralytics import YOLO


def main():
    data_cfg = Path("data.yaml")
    if not data_cfg.exists():
        print("File data.yaml belum ditemukan di folder proyek.")
        return

    # Mulai dari bobot ringan yolov8n.pt agar proses training lebih cepat
    model = YOLO("yolov8n.pt")

    # Pakai epoch kecil (misalnya 5-10) dan ukuran 640 agar tidak terlalu lama di laptop
    hasil = model.train(
        data=str(data_cfg),
        epochs=5,
        imgsz=640,
        batch=8,
        project="runs_sijalan",
        name="exp_pcd_yolo",
    )

    print("Training selesai! Bobot terbaik tersimpan di:", hasil.save_dir)


if __name__ == "__main__":
    main()