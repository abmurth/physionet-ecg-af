"""Step 1: download the PhysioNet/CinC 2017 training set into data/ (99 MB)."""

from ecgaf.data import download, load_labels

download()
names, labels = load_labels()
print(f"{len(names)} recordings ready")
for c in sorted(set(labels)):
    print(f"  {c}: {labels.count(c)}")
