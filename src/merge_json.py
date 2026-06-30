"""
merge_json.py
-------------
Gộp 2 file JSON (fake_news.json + real_news.json) thành 1 file dataset.csv
Chạy MỘT LẦN trước khi bắt đầu pipeline:

    python src/merge_json.py

Sau đó chạy bình thường:
    python src/step01_eda.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import json
import pandas as pd
from pathlib import Path

from src.config import RAW_DIR, COL_LABEL

# ── Đường dẫn 2 file JSON của bạn ────────────────────────────────────────────
# ĐỔI TÊN FILE cho đúng với file thực tế của bạn
FAKE_JSON = RAW_DIR / "fake_news.json"
REAL_JSON = RAW_DIR / "real_news.json"
OUT_CSV   = RAW_DIR / "dataset.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Load JSON — tự động nhận diện cấu trúc list hoặc dict
# ─────────────────────────────────────────────────────────────────────────────
def load_json(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Trường hợp 1: JSON là list of dicts  →  [{...}, {...}, ...]
    if isinstance(data, list):
        return pd.DataFrame(data)

    # Trường hợp 2: JSON là dict with key  →  {"data": [{...}, ...]}
    if isinstance(data, dict):
        # thử các key phổ biến
        for key in ["data", "articles", "news", "items", "records"]:
            if key in data:
                return pd.DataFrame(data[key])
        # nếu không có key quen → lấy value đầu tiên
        first_val = next(iter(data.values()))
        if isinstance(first_val, list):
            return pd.DataFrame(first_val)
        # dict phẳng (mỗi key là 1 record) → chuyển thành list
        return pd.DataFrame.from_dict(data, orient="index")

    raise ValueError(f"Không đọc được cấu trúc JSON: {type(data)}")


def merge():
    print("\n" + "=" * 55)
    print("   MERGE JSON → CSV")
    print("=" * 55)

    # ── Kiểm tra file tồn tại ────────────────────────────────────────────
    for p in [FAKE_JSON, REAL_JSON]:
        if not p.exists():
            print(f"\n❌ Không tìm thấy: {p}")
            print(f"   Đặt file JSON vào thư mục: {RAW_DIR}/")
            print(f"   Hoặc sửa đường dẫn FAKE_JSON / REAL_JSON trong file này\n")
            return

    # ── Load ─────────────────────────────────────────────────────────────
    print(f"\n[1/4] Đọc file JSON...")
    df_fake = load_json(FAKE_JSON)
    df_real = load_json(REAL_JSON)
    print(f"  fake_news.json : {len(df_fake):,} bài  |  cột: {list(df_fake.columns)}")
    print(f"  real_news.json : {len(df_real):,} bài  |  cột: {list(df_real.columns)}")

    # ── Gán nhãn ─────────────────────────────────────────────────────────
    print(f"\n[2/4] Gán nhãn...")

    # Nếu file JSON chưa có cột label → tự thêm
    if COL_LABEL not in df_fake.columns:
        df_fake[COL_LABEL] = "fake"
        print(f"  → fake_news: thêm cột '{COL_LABEL}' = 'fake'")
    else:
        print(f"  → fake_news: cột '{COL_LABEL}' đã tồn tại")

    if COL_LABEL not in df_real.columns:
        df_real[COL_LABEL] = "real"
        print(f"  → real_news: thêm cột '{COL_LABEL}' = 'real'")
    else:
        print(f"  → real_news: cột '{COL_LABEL}' đã tồn tại")

    # ── Gộp & xáo trộn ───────────────────────────────────────────────────
    print(f"\n[3/4] Gộp và xáo trộn...")
    df = pd.concat([df_fake, df_real], ignore_index=True)

    # Xáo trộn ngẫu nhiên (quan trọng! tránh model thấy toàn fake rồi toàn real)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  → Tổng: {len(df):,} bài")
    print(f"  → Fake : {(df[COL_LABEL].astype(str).str.lower() == 'fake').sum():,}")
    print(f"  → Real : {(df[COL_LABEL].astype(str).str.lower() == 'real').sum():,}")

    # ── Kiểm tra cột bắt buộc ────────────────────────────────────────────
    print(f"\n[4/4] Kiểm tra cột...")
    from src.config import COL_TITLE, COL_CONTENT, COL_IMAGE, COL_SOURCE, COL_DATE
    required = {COL_TITLE: "title", COL_CONTENT: "content",
                COL_IMAGE: "image_path", COL_LABEL: "label"}
    optional = {COL_SOURCE: "source", COL_DATE: "date"}

    all_ok = True
    for col, desc in required.items():
        if col in df.columns:
            print(f"  ✓ '{col}' ({desc})")
        else:
            print(f"  ⚠️  '{col}' ({desc}) KHÔNG TỒN TẠI trong JSON")
            print(f"      → Xem lại tên cột thực tế ở trên")
            print(f"      → Sửa COL_{desc.upper()} trong src/config.py")
            all_ok = False

    for col, desc in optional.items():
        status = "✓" if col in df.columns else "–  (không bắt buộc)"
        print(f"  {status} '{col}' ({desc})")

    # ── Lưu CSV ──────────────────────────────────────────────────────────
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print(f"\n{'='*55}")
    if all_ok:
        print(f"✅ Merge thành công!")
        print(f"   File lưu tại : {OUT_CSV}")
        print(f"   Tổng samples : {len(df):,}")
        print(f"\n   Bước tiếp theo:")
        print(f"   python src/step01_eda.py")
    else:
        print(f"⚠️  File đã lưu nhưng cần sửa config.py trước khi chạy EDA!")
        print(f"   Xem hướng dẫn sửa cột ở trên ↑")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    merge()
