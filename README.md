# Multimodal Vietnamese Fake News Detection
**PhoBERT (text) + CLIP (image) → Fusion Classifier**

---

## Cấu trúc project

```
fake_news_detection/
├── data/
│   ├── raw/
│   │   └── dataset.csv          ← ĐẶT FILE CSV GỐC VÀO ĐÂY
│   ├── images/                  ← ĐẶT THƯ MỤC ẢNH VÀO ĐÂY
│   └── processed/               ← train.csv / val.csv / test.csv (tự tạo)
├── src/
│   ├── config.py                ← Cấu hình tập trung (hyperparams, đường dẫn)
│   ├── step01_eda.py            ← Phân tích dữ liệu
│   ├── step02_preprocessing.py  ← Làm sạch + chia tập
│   ├── step03_dataset.py        ← PyTorch Dataset & DataLoader
│   ├── step04_model.py          ← Kiến trúc mô hình
│   ├── step05_train.py          ← Training loop
│   └── step06_evaluate.py       ← Đánh giá + visualize
├── models/
│   └── best_model.pt            ← Model tốt nhất (tự lưu)
├── outputs/
│   ├── figures/                 ← Biểu đồ EDA và evaluation
│   └── training_history.json
└── requirements.txt
```

---

## Cài đặt

```bash
# Tạo môi trường ảo
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate        # Mac/Linux

# Cài packages
pip install -r requirements.txt
```

---

## Thứ tự chạy

```bash
# 1. Chuẩn bị dữ liệu:
#    - Đặt dataset.csv vào data/raw/
#    - Đặt thư mục ảnh vào data/images/
#    - Kiểm tra tên cột trong src/config.py

# 2. EDA
python src/step01_eda.py

# 3. Preprocessing + Chia tập
python src/step02_preprocessing.py

# 4. Test Dataset
python src/step03_dataset.py

# 5. Test Model Architecture
python src/step04_model.py

# 6. Train
python src/step05_train.py

# 7. Evaluate
python src/step06_evaluate.py
```

---

## Cấu hình quan trọng trong `src/config.py`

| Biến             | Mặc định              | Ý nghĩa                         |
|------------------|-----------------------|---------------------------------|
| `RAW_CSV`        | `data/raw/dataset.csv`| Đường dẫn file CSV gốc          |
| `COL_LABEL`      | `"label"`             | Tên cột nhãn                    |
| `COL_IMAGE`      | `"image_path"`        | Tên cột đường dẫn ảnh           |
| `MAX_SEQ_LEN`    | `256`                 | Số token tối đa cho PhoBERT     |
| `BATCH_SIZE`     | `16`                  | Giảm xuống 8 nếu thiếu RAM      |
| `NUM_EPOCHS`     | `20`                  | Số epoch tối đa                 |
| `LEARNING_RATE`  | `2e-5`                | AdamW learning rate             |
| `EARLY_STOP_PAT` | `5`                   | Patience cho early stopping     |

---

## Kiến trúc mô hình

```
[Text]  → PhoBERT (vinai/phobert-base-v2) → [CLS] 768-d ─┐
                                                           ├→ Concat 1280-d
[Image] → CLIP ViT-B/32                  → 512-d ─────────┘
                                                           ↓
                                           Linear(1280→512) → LayerNorm → ReLU
                                                           ↓
                                           Dropout(0.3) → Linear(512→2)
                                                           ↓
                                                     Softmax → [Real, Fake]
```
