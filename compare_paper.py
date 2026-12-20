"""So sánh kết quả với bài báo (Gera et al., EMNLP 2022).

Chạy từ thư mục gốc của repo: python compare_paper.py
Chỉ lấy các lượt có train_batch_size=16 và max_length=256.
"""
import sys

import pandas as pd

CSV = "output/experiments/repro/all_copies.csv"
BATCH, MAXLEN = 16, 256

# Số trong bài báo, thứ tự: (gốc, +ST không mask, +ST có mask). Gốc và có mask: Bảng 1; không mask: Bảng 2
PAPER = {
    "roberta-large-mnli": {
        "20_newsgroup": (34.1, 63.7, 65.8), "ag_news": (62.4, 72.7, 76.5),
        "dbpedia": (69.8, 91.5, 92.2), "yahoo_answers": (35.9, 58.7, 59.8),
        "go_emotions": (21.4, 28.9, 29.3), "isear": (52.0, 48.1, 56.7),
        "amazon": (93.1, 93.3, 94.3), "imdb": (90.7, 91.8, 92.5),
    },
    "facebook/bart-large-mnli": {
        "20_newsgroup": (45.0, 66.7, 63.7), "ag_news": (66.2, 74.3, 74.2),
        "dbpedia": (74.7, 92.8, 94.1), "yahoo_answers": (48.3, 61.1, 61.0),
        "go_emotions": (19.7, 28.9, 28.1), "isear": (56.0, 48.0, 65.3),
        "amazon": (93.3, 94.6, 94.7), "imdb": (91.7, 92.2, 92.2),
    },
    "Narsil/deberta-large-mnli-zero-cls": {
        "20_newsgroup": (50.8, 70.1, 67.8), "ag_news": (73.2, 79.7, 81.4),
        "dbpedia": (74.7, 93.2, 94.5), "yahoo_answers": (43.5, 62.3, 62.0),
        "go_emotions": (25.0, 30.2, 30.3), "isear": (58.5, 52.2, 59.5),
        "amazon": (92.2, 94.1, 95.0), "imdb": (90.3, 92.0, 92.3),
    },
}

df = pd.read_csv(CSV)
df = df[(df["train_batch_size"] == BATCH) & (df["max_length"] == MAXLEN)]
df = df.drop_duplicates(
    subset=["base_model", "dataset_name", "iteration", "seed"], keep="last"
)
if df.empty:
    sys.exit(f"Không có lượt nào với batch {BATCH}, max_length {MAXLEN} trong {CSV}")

rows = []
for (model, data), g in df.groupby(["base_model", "dataset_name"]):
    it0 = g[g["iteration"] == 0]["accuracy"] * 100
    it2 = g[g["iteration"] == 2]["accuracy"] * 100
    paper = PAPER.get(model, {}).get(data, (None, None, None))
    rows.append({
        "model": model.split("/")[-1],
        "dataset": data,
        "seed0": len(it0),
        "seed2": len(it2),
        "iter0": round(it0.mean(), 1) if len(it0) else None,
        "iter2": round(it2.mean(), 1) if len(it2) else None,
        "std2": round(it2.std(), 1) if len(it2) > 1 else None,
        "paper_goc": paper[0],
        "paper_ST_khong_mask": paper[1],
        "paper_ST_co_mask": paper[2],
    })

out = pd.DataFrame(rows)
out["tang(iter2-iter0)"] = (out["iter2"] - out["iter0"]).round(1)
out["lech_goc(iter0-paper)"] = (out["iter0"] - out["paper_goc"]).round(1)
out["lech_ST(iter2-paper_khong_mask)"] = (out["iter2"] - out["paper_ST_khong_mask"]).round(1)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(out.to_string(index=False))
out.to_csv("compare_paper.csv", index=False)
print("\nĐã lưu compare_paper.csv")
print("seed0 / seed2 = số seed có kết quả ở iteration 0 / 2 (bài báo dùng 5)")