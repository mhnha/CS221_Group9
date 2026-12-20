import os
import pandas as pd

train = pd.read_csv("datasets/raw/meld/train.csv")
test = pd.read_csv("datasets/raw/meld/test.csv")
print(train.columns.tolist())
print(test["Emotion"].value_counts())

def write(name, drop_neutral):
    tr, te = train, test
    if drop_neutral:
        tr = tr[tr["Emotion"] != "neutral"]
        te = te[te["Emotion"] != "neutral"]
    out = f"datasets/{name}"
    os.makedirs(out, exist_ok=True)
    names = sorted(te["Emotion"].unique())
    with open(f"{out}/class_names.txt", "w") as f:
        f.write("\n".join(names))
    tr[["Utterance"]].rename(columns={"Utterance": "text"}).to_csv(f"{out}/unlabeled.csv", index=False)
    te[["Utterance", "Emotion"]].rename(columns={"Utterance": "text", "Emotion": "label"}).to_csv(f"{out}/test.csv", index=False)
    print(name, len(tr), len(te), names)

write("meld", False)
write("meld_no_neutral", True)