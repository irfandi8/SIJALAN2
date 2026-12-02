from pathlib import Path

label_dir = Path("dataset/labels/train")
classes = set()
batas_file = 500
dihitung = 0

print("Mulai mengecek sampel label di train...")

if not label_dir.exists():
    print("Folder dataset/labels/train belum ditemukan.")
else:
    for txt_file in label_dir.glob("*.txt"):
        dihitung += 1
        for line in txt_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if parts:
                classes.add(int(float(parts[0])))
        if dihitung >= batas_file:
            break

print("Jumlah file sampel dicek:", dihitung)
print("Angka class ditemukan:", sorted(classes))
print("Total class unik:", len(classes))