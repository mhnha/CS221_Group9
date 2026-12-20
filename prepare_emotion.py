import os
from datasets import load_dataset

ds = load_dataset("dair-ai/emotion", "split")
names = ds["train"].features["label"].names
print(names)  # kiểm tra tên class, ví dụ sadness, joy, love, anger, fear, surprise

os.makedirs("datasets/emotion", exist_ok=True)
with open("datasets/emotion/class_names.txt", "w") as f:
    f.write("\n".join(names))

ds["train"].to_pandas()[["text"]].to_csv("datasets/emotion/unlabeled.csv", index=False)

test = ds["test"].to_pandas()
test["label"] = test["label"].map(lambda i: names[i])
test[["text", "label"]].to_csv("datasets/emotion/test.csv", index=False)
print(len(test), test["label"].value_counts())