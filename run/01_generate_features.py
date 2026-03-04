import sys
from pathlib import Path

# ✅ add project root to python path (fix ModuleNotFoundError: src)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from src.config import RAW_DIR, ELA_DIR, SRM_DIR, CLASS_NAMES, IMG_SIZE
from src.ela import ela_3ch_q70_80_90
from src.srm_map import srm30_to_1ch_map

def ensure_dirs():
    for root in [ELA_DIR, SRM_DIR]:
        for c in CLASS_NAMES:
            (root / c).mkdir(parents=True, exist_ok=True)

def is_image(p: Path) -> bool:
    return p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"]

def main():
    ensure_dirs()

    total_done = 0
    total_skipped = 0

    for cname in CLASS_NAMES:
        src_dir = RAW_DIR / cname
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {src_dir}")

        files = [p for p in src_dir.glob("*") if is_image(p)]
        print(f"[{cname}] found {len(files)} images")

        for p in files:
            out_ela = (ELA_DIR / cname / (p.stem + ".png"))
            out_srm = (SRM_DIR / cname / (p.stem + ".png"))

            if out_ela.exists() and out_srm.exists():
                total_skipped += 1
                continue

            # ✅ Resize first so SRM is fast and consistent with training input
            img = Image.open(p).convert("RGB")
            img = img.resize((IMG_SIZE, IMG_SIZE), resample=Image.BILINEAR)

            # ELA 3ch (70/80/90)
            ela = ela_3ch_q70_80_90(img)
            Image.fromarray(ela).save(out_ela)

            # SRM 1ch (fast TF conv)
            srm = srm30_to_1ch_map(img)  # (224,224) uint8
            Image.fromarray(srm).save(out_srm)  # ✅ no mode argument

            total_done += 1
            if total_done % 500 == 0:
                print(f"Generated {total_done} feature pairs... (skipped {total_skipped})")

    print(f"\n✅ Done.")
    print(f"Generated/updated: {total_done}")
    print(f"Skipped existing : {total_skipped}")

if __name__ == "__main__":
    main()