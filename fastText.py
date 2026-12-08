#!/usr/bin/env python3
"""Train and evaluate the FastText OCR text-attribute classifier."""
from pathlib import Path
import fasttext

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "FastText" / "fasttext_train.txt"
VAL = ROOT / "FastText" / "fasttext_val.txt"
TEST = ROOT / "FastText" / "fasttext_test.txt"

model = fasttext.train_supervised(
    input=str(TRAIN),
    lr=0.1,
    dim=32,
    ws=5,
    epoch=40,
    minCount=1,
    wordNgrams=1,
    minn=1,
    maxn=6,
    loss="softmax",
    bucket=50000,
    thread=4,
    verbose=2,
)

for name, path in (("验证集", VAL), ("测试集", TEST)):
    if path.exists():
        result = model.test(str(path))
        print(f"{name}：样本数={result[0]}, 准确率={result[1]:.4f}, 召回率={result[2]:.4f}")

model.save_model(str(ROOT / "FastText" / "component_fasttext.bin"))
