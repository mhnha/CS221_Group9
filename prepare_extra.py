"""Tạo datasets/amazon và datasets/go_emotions theo định dạng của repo.
"""
import os

import pandas as pd
from datasets import load_dataset


def save(name, class_names, unlabeled, test):
    out = os.path.join("datasets", name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "class_names.txt"), "w") as f:
        f.write("\n".join(class_names))
    pd.DataFrame({"text": unlabeled}).to_csv(os.path.join(out, "unlabeled.csv"), index=False)
    test.to_csv(os.path.join(out, "test.csv"), index=False)
    print(f"{name}: {len(class_names)} lớp, unlabeled={len(unlabeled)}, test={len(test)}")


# GoEmotions: 28 lớp. Mẫu nhiều nhãn: lấy nhãn đầu tiên (giả định, bài báo không nói rõ)
go = load_dataset("google-research-datasets/go_emotions", "simplified")
names = go["train"].features["labels"].feature.names
multi = sum(len(x) > 1 for x in go["test"]["labels"])
print(f"go_emotions: {multi} mẫu test có nhiều nhãn")
save(
    "go_emotions",
    names,
    list(go["train"]["text"]),
    pd.DataFrame({
        "text": list(go["test"]["text"]),
        "label": [names[x[0]] for x in go["test"]["labels"]],
    }),
)

# Amazon polarity: 0 = bad, 1 = good. Chỉ dùng cột content (giả định)
am = load_dataset("fancyzhx/amazon_polarity")
labels = ["bad", "good"]
save(
    "amazon",
    labels,
    list(am["train"]["content"]),
    pd.DataFrame({
        "text": list(am["test"]["content"]),
        "label": [labels[i] for i in am["test"]["label"]],
    }),
)