import kagglehub
import os
import matplotlib.pyplot as plt
import pandas as pd
import random
path = kagglehub.dataset_download("msambare/fer2013",output_dir="data")

print("Path to dataset files:", path)

train = {k: len(os.listdir("data/train/" + k)) for k in os.listdir("data/train")}
test = {k: len(os.listdir("data/test/" + k)) for k in os.listdir("data/test")}
df = pd.DataFrame({"train": train, "test": test})
print(df)
print(df.sum())

df.plot.bar(title="class sizes")
plt.show()

plt.figure(figsize=(10, 3))
for i, c in enumerate(os.listdir("data/train")):
    fname = random.choice(os.listdir(f"data/train/{c}"))
    plt.subplot(1, 7, i + 1)
    plt.imshow(plt.imread(f"data/train/{c}/{fname}"), cmap="gray")
    plt.title(c)
    plt.axis("off")
plt.show()

#plt.savefig("images/class_counts.png", bbox_inches="tight")