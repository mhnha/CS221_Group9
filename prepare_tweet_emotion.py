import os
from datasets import load_dataset

ds = load_dataset("cardiffnlp/tweet_eval", "emotion")
names = ds["train"].features["label"].names
print(names)

os.makedirs("datasets/tweet_emotion", exist_ok=True)
with open("datasets/tweet_emotion/class_names.txt", "w") as f:
    f.write("\n".join(names))

ds["train"].to_pandas()[["text"]].to_csv("datasets/tweet_emotion/unlabeled.csv", index=False)

test = ds["test"].to_pandas()
test["label"] = test["label"].map(lambda i: names[i])
test[["text", "label"]].to_csv("datasets/tweet_emotion/test.csv", index=False)
print(len(test), test["label"].value_counts())