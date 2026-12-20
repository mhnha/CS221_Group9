# Tái lập & Mở rộng: Zero-Shot Text Classification with Self-Training

Bài báo: Gera et al., *Zero-Shot Text Classification with Self-Training*, EMNLP 2022 ([arXiv](https://arxiv.org/abs/2210.17541), [ACL Anthology](https://aclanthology.org/2022.emnlp-main.73)).
Mã nguồn gốc: [`IBM/zero-shot-classification-boost-with-self-training`](https://github.com/IBM/zero-shot-classification-boost-with-self-training).

## 1. Giới thiệu

**Đã thực hiện:**
- **Tái lập:** 3 mô hình (BART, DeBERTa, RoBERTa) × 8 bộ dữ liệu của bài báo, seed 0, 2 iteration self-training. Chạy thêm seed 1 cho BART trên ISEAR.
- **Mở rộng:** 3 mô hình × 5 bộ dữ liệu cảm xúc ngoài bài báo (`emotion`, `tweet_emotion`, `meld`, `meld_no_neutral`, `empathetic`), seed 0.

**Khác biệt so với bài báo:**
- Repo không cài token masking nên so với dòng "+ST không masking" ở **Table 2** (không phải Table 1, là bản có masking). Theo README của repo, tác giả thấy đóng góp của masking nhỏ nên bỏ ra.
- Batch size 16 cho cả ba mô hình (bài báo 32), `max_length` 256 cho cả fine-tune và inference (README: bài báo dùng 512 khi inference). 
- `torch 2.8.0` thay vì 1.10 (GPU Blackwell không chạy được bản cũ). Số seed: bài báo 5, ở đây chủ yếu 1.
- BART và DeBERTa dùng checkpoint `facebook/bart-large-mnli` và `Narsil/deberta-large-mnli-zero-cls`, nạp từ thư mục local `models/...`; RoBERTa dùng `roberta-large-mnli` từ Hugging Face Hub.

### Cấu trúc thư mục

```text
.
├── run_self_training_experiment.py   # Điểm vào huấn luyện + đánh giá (repo gốc)
├── download_data.py                  # Tải 6/8 bộ dữ liệu của bài báo (đã sửa)
├── prepare_extra.py                  # Tạo GoEmotions, Amazon
├── prepare_{emotion,tweet_emotion,meld,empathetic}.py   # Tạo 5 bộ cảm xúc mở rộng
├── compare_paper.py                  # So kết quả với Table 1 / Table 2
├── LICENSE                           # Apache 2.0, giữ nguyên từ repo gốc
├── datasets/                         # unlabeled.csv, test.csv, class_names.txt cho từng bộ
├── output/experiments/{repro,new_data}/   # all_copies.csv, aggregated.csv
└── logs/                             # Log từng lượt chạy
```

## 2. Phần cứng

| Thành phần | Thông số |
| :--- | :--- |
| GPU | NVIDIA RTX PRO 6000 Blackwell, 95.59 GiB (97887 MiB), giới hạn công suất 600 W|
| Driver | `595.91.07` (CUDA driver 13.2) |
| CPU | Intel(R) Core(TM) Ultra 9 285K (1 thread) |
| RAM | 62 GiB (máy chủ, theo free -h) |
| Python / PyTorch | 3.9 (tạo bằng `uv`) / `2.8.0+cu128` |

Bài báo dùng GPU NVIDIA A100.

## 3. Kết quả

Mỗi ô là accuracy (%) **trước → sau** self-training (trước = zero-shot, sau = sau 2 iteration). Với cột "Bài báo" (trung bình 5 seed, batch 32): số trước lấy từ Table 1, số sau lấy từ Table 2 (không masking).

### 3.1. Tái lập trên 8 bộ dữ liệu của bài báo

Kết quả của mình: seed 0, batch 16, `max_length` 256.

**BART (`bart-large-mnli`)**

| Dataset | Của mình | Bài báo |
|---|---|---|
| 20 Newsgroups | 44.8 → 62.4 | 45.0 → 66.7 |
| AG News | 65.9 → 74.1 | 66.2 → 74.3 |
| DBpedia | 73.5 → 94.1 | 74.7 → 92.8 |
| Yahoo Answers | 48.8 → 60.1 | 48.3 → 61.1 |
| GoEmotions | 19.7 → 28.7 | 19.7 → 28.9 |
| ISEAR | Trung bình 2 seed: 57.3 → 44.4 | 56.0 → 48.0 |
| Amazon | 91.6 → 93.0 | 93.3 → 94.6 |
| IMDB | 90.4 → 91.4 | 91.7 → 92.2 |
| **Trung bình (ISEAR lấy seed 0)** | 61.5 → 67.9 | 61.9 → 69.8 |

**DeBERTa (`deberta-large-mnli-zero-cls`)**

| Dataset | Của mình | Bài báo |
|---|---|---|
| 20 Newsgroups | 50.1 → 66.2 | 50.8 → 70.1 |
| AG News | 73.1 → 75.1 | 73.2 → 79.7 |
| DBpedia | 75.2 → 93.4 | 74.7 → 93.2 |
| Yahoo Answers | 43.5 → 60.9 | 43.5 → 62.3 |
| GoEmotions | 25.0 → 29.9 | 25.0 → 30.2 |
| ISEAR | 59.3 → 53.9 | 58.5 → 52.2 |
| Amazon | 90.3 → 92.8 | 92.2 → 94.1 |
| IMDB | 89.3 → 89.8 | 90.3 → 92.0 |
| **Trung bình** | 63.2 → 70.2 | 63.5 → 71.7 |

**RoBERTa (`roberta-large-mnli`)**

| Dataset | Của mình | Bài báo |
|---|---|---|
| 20 Newsgroups | 44.8 → 57.2 | 34.1 → 63.7 |
| AG News | 61.8 → 79.8 | 62.4 → 72.7 |
| DBpedia | 69.9 → 92.6 | 69.8 → 91.5 |
| Yahoo Answers | 36.5 → 55.6 | 35.9 → 58.7 |
| GoEmotions | 21.5 → 30.1 | 21.4 → 28.9 |
| ISEAR | 52.6 → 42.4 | 52.0 → 48.1 |
| Amazon | 91.4 → 91.5 | 93.1 → 93.3 |
| IMDB | 89.6 → 88.4 | 90.7 → 91.8 |
| **Trung bình** | 58.5 → 67.2 | 57.4 → 68.6 |

### 3.2. Mở rộng: các bộ dữ liệu cảm xúc ngoài bài báo

Cùng cấu hình (seed 0, batch 16, `max_length` 256). Không có số tham chiếu trong bài báo nên chỉ so trước và sau self-training của chính nó. Hai dòng cuối mỗi bảng là bộ của bài báo, đưa vào để đối chiếu.

**BART (`bart-large-mnli`)**

| Dataset | Số class | Test | Trước → Sau | Thay đổi |
|---|---|---|---|---|
| `emotion` | 6 | 2000 | 44.0 → 46.8 | +2.8 |
| `tweet_emotion` | 4 | 1421 | 73.1 → 73.5 | +0.4 |
| `meld` | 7 | 2610 | 23.7 → 30.0 | +6.3 |
| `meld_no_neutral` | 6 | 1354 | 38.7 → 51.1 | +12.4 |
| `empathetic` | 7 | 1400 | 66.3 → 65.4 | −0.9 |
| ISEAR (bài báo) | 7 | 1501 | 57.3 → 39.5 | −17.8 |
| GoEmotions (bài báo) | 28 | 5427 | 19.7 → 28.7 | +9.0 |

**DeBERTa (`deberta-large-mnli-zero-cls`)**

| Dataset | Số class | Test | Trước → Sau | Thay đổi |
|---|---|---|---|---|
| `emotion` | 6 | 2000 | 50.1 → 50.1 | 0.0 |
| `tweet_emotion` | 4 | 1421 | 66.8 → 68.2 | +1.4 |
| `meld` | 7 | 2610 | 29.8 → 31.2 | +1.4 |
| `meld_no_neutral` | 6 | 1354 | 44.4 → 38.1 | −6.3 |
| `empathetic` | 7 | 1400 | 69.1 → 62.5 | −6.6 |
| ISEAR (bài báo) | 7 | 1501 | 59.3 → 53.9 | −5.4 |
| GoEmotions (bài báo) | 28 | 5427 | 25.0 → 29.9 | +4.9 |

**RoBERTa (`roberta-large-mnli`)**

| Dataset | Số class | Test | Trước → Sau | Thay đổi |
|---|---|---|---|---|
| `emotion` | 6 | 2000 | 50.8 → 55.2 | +4.4 |
| `tweet_emotion` | 4 | 1421 | 71.1 → 68.5 | −2.6 |
| `meld` | 7 | 2610 | 32.6 → 27.6 | −5.0 |
| `meld_no_neutral` | 6 | 1354 | 46.7 → 48.5 | +1.8 |
| `empathetic` | 7 | 1400 | 61.7 → 55.9 | −5.8 |
| ISEAR (bài báo) | 7 | 1501 | 52.6 → 42.4 | −10.2 |
| GoEmotions (bài báo) | 28 | 5427 | 21.5 → 30.1 | +8.6 |

Nguồn dữ liệu: `emotion` = `dair-ai/emotion`; `tweet_emotion` = `cardiffnlp/tweet_eval` (emotion); `meld` = MELD (declare-lab), `meld_no_neutral` là MELD bỏ class `neutral`; `empathetic` = `bdotloh/empathetic-dialogues-contexts`, lấy 7 nhãn trùng ISEAR (angry → anger, disgusted → disgust, afraid → fear, guilty → guilt, joyful → joy, sad → sadness, ashamed → shame), test cân bằng 200 mẫu/class, tự tách train/test (`random_state=0`).

## 4. Logs & Kiểm chứng

- `output/experiments/repro/all_copies.csv`: 8 bộ của bài báo (kèm 2 lượt batch 32 / `max_length` 512 chỉ có iteration 0, không đưa vào bảng).
- `output/experiments/new_data/all_copies.csv`: 5 bộ cảm xúc mở rộng.
- `logs/`: log từng lượt chạy.

In lại accuracy và macro-F1 (%) trước (iteration 0) và sau (iteration 2) cho từng (dataset, model, seed):

```bash
python3 - <<'E'
import pandas as pd
for exp in ("repro", "new_data"):
    d = pd.read_csv(f"output/experiments/{exp}/all_copies.csv")
    d = d[(d.train_batch_size == 16) & (d.max_length == 256) & d.iteration.isin([0, 2])].copy()
    d["model"] = d["base_model"].str.split("/").str[-1]
    t = d.pivot_table(index=["dataset_name", "model", "seed"], columns="iteration",
                      values=["accuracy", "macro avg f1"]) * 100
    print(exp); print(t.round(1).to_string()); print()
E
```

## 5. Cài đặt môi trường

```bash
git clone https://github.com/IBM/zero-shot-classification-boost-with-self-training.git
cd zero-shot-classification-boost-with-self-training
pip install uv
uv venv --python 3.9 --seed .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113
# GPU Blackwell cần sm_120 nên nâng torch (khác bài báo, dùng 1.10)
uv pip install "torch==2.8.0" "numpy<2" --index-url https://download.pytorch.org/whl/cu128
# Sửa lỗi pyarrow quá mới so với datasets==2.2.2
uv pip install "pyarrow==12.0.1" "numpy<2"
python -c "import torch; x=torch.randn(100,100).cuda(); print((x@x).sum())"
```

## 6. Dữ liệu & Hướng dẫn chạy

### 6.1. Dữ liệu

**Bộ của bài báo:**

```bash
python download_data.py
```

Nếu `tarfile.ReadError` (gặp ở DBpedia và Yahoo Answers), tải lại bằng `gdown` rồi sửa script để không tải đè:

```bash
uv pip install gdown
gdown 'https://drive.google.com/uc?id=0Bz8a_Dbh9QhbQ2Vic1kxMmZZQ1k' -O datasets/raw/dbpedia/dbpedia.tar.gz
gdown 'https://drive.google.com/uc?id=0Bz8a_Dbh9Qhbd2JNdDBsQUdocVU' -O datasets/raw/yahoo_answers/yahoo_answers.tar.gz
# Chỉ chạy lệnh sed một lần
sed -i 's/urllib.request.urlretrieve(url, target_file)/if not os.path.exists(target_file): urllib.request.urlretrieve(url, target_file)/' download_data.py
python download_data.py
```

GoEmotions và Amazon không có trong `download_data.py`, tạo bằng `prepare_extra.py` (GoEmotions lấy nhãn đầu tiên với mẫu nhiều nhãn; Amazon dùng bản polarity, cột `content`).

**Bộ cảm xúc mở rộng.** Các script dùng `datasets` nên chạy bằng môi trường riêng, không chạy trong `.venv` (`datasets==2.2.2` trong `.venv` báo lỗi `Invalid pattern: '**' can only be an entire path component`):

```bash
uv run --no-project --python 3.11 --with datasets --with pandas python prepare_extra.py
uv run --no-project --python 3.11 --with datasets --with pandas python prepare_emotion.py
uv run --no-project --python 3.11 --with datasets --with pandas python prepare_tweet_emotion.py
uv run --no-project --python 3.11 --with datasets --with pandas python prepare_empathetic.py
```

MELD chỉ cần `pandas` (chạy được trong `.venv`):

```bash
mkdir -p datasets/raw/meld
curl -L https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/train_sent_emo.csv -o datasets/raw/meld/train.csv
curl -L https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv -o datasets/raw/meld/test.csv
python prepare_meld.py
```

Mỗi bộ tạo `datasets/<tên>/` gồm `class_names.txt`, `unlabeled.csv` (cột `text`), `test.csv` (cột `text`, `label`).

### 6.2. Chạy một lượt (một mô hình, một dataset, một seed)

```bash
mkdir -p logs
python run_self_training_experiment.py \
  --experiment_name <repro|new_data> \
  --dataset_name <DATASET> \
  --base_model <MODEL> \
  --seed <SEED> \
  --train_batch_size 16 \
  --max_length 256 \
  2>&1 | tee logs/<TEN_LOG>.log
```

| Tham số | Giá trị |
|---|---|
| `--experiment_name` | `repro` (8 bộ của bài báo), `new_data` (5 bộ mở rộng) |
| `<DATASET>` | `isear`, `go_emotions`, `ag_news`, `20_newsgroup`, `imdb`, `yahoo_answers`, `dbpedia`, `amazon`, `emotion`, `tweet_emotion`, `meld`, `meld_no_neutral`, `empathetic` |
| `<MODEL>` | `roberta-large-mnli`, `models/bart-large-mnli`, `models/deberta-large-mnli-zero-cls` |
| `<SEED>` | 0 (mọi tổ hợp), 1 (BART trên ISEAR) |

Luôn dùng `--train_batch_size 16 --max_length 256`; không trộn kết quả của các cấu hình khác nhau trong cùng một trung bình. So với bài báo bằng `python compare_paper.py`.

**Các lượt đã chạy:** `repro` 24 lượt (3 mô hình × 8 dataset, seed 0) + BART × ISEAR seed 1; `new_data` 15 lượt (3 mô hình × 5 dataset, seed 0). Hai lượt batch 32 / `max_length` 512 (RoBERTa trên 20 Newsgroups và ISEAR, chỉ có iteration 0) để đối chiếu `max_length`.

## 7. Giấy phép & Ghi nhận nguồn

### Project modifications

This repository is based on the original implementation by IBM:

- Original repository: https://github.com/IBM/zero-shot-classification-boost-with-self-training
- Original paper: Gera et al. (2022), EMNLP
- Original license: Apache License 2.0

This repository has been modified and extended for academic
reproduction and experimentation purposes.

The original implementation and its license notices are retained.
Additional modifications are documented in this repository.

Các thay đổi so với repo gốc được liệt kê ở Mục 1 (khác biệt so với bài báo) và Mục 6 (script dữ liệu, cách chạy). File `LICENSE` của repo gốc được giữ nguyên.

## 8. Trích dẫn

```bibtex
@inproceedings{gera-etal-2022-zero,
    title = "Zero-Shot Text Classification with Self-Training",
    author = "Gera, Ariel and Halfon, Alon and Shnarch, Eyal and Perlitz, Yotam and Ein-Dor, Liat and Slonim, Noam",
    booktitle = "Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing",
    year = "2022",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2022.emnlp-main.73",
}
```