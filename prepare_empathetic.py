import os
import pandas as pd
from datasets import load_dataset, concatenate_datasets

ds = load_dataset("bdotloh/empathetic-dialogues-contexts")
df = concatenate_datasets(list(ds.values())).to_pandas()
print(df.columns.tolist(), len(df))
print(df["emotion"].value_counts())

mapping = {"angry": "anger", "disgusted": "disgust", "afraid": "fear", "guilty": "guilt",
           "joyful": "joy", "sad": "sadness", "ashamed": "shame"}
df = df[df["emotion"].isin(mapping)].drop_duplicates("situation").copy()
df["label"] = df["emotion"].map(mapping)
df["text"] = df["situation"]
print(df["label"].value_counts())

test = df.groupby("label", group_keys=False).sample(n=200, random_state=0)
train = df.drop(test.index)

out = "datasets/empathetic"
os.makedirs(out, exist_ok=True)
with open(f"{out}/class_names.txt", "w") as f:
    f.write("\n".join(sorted(mapping.values())))
train[["text"]].to_csv(f"{out}/unlabeled.csv", index=False)
test[["text", "label"]].to_csv(f"{out}/test.csv", index=False)
print(len(train), len(test))