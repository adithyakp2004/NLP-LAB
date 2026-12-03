
from collections import Counter
import math

data = [
    ("fun couple love love", "comedy"),
    ("fast furious shoot", "action"),
    ("couple fly fast fun fun", "comedy"),
    ("furious shoot shoot fun", "action"),
    ("fly fast shoot love", "action")
]

new_doc = "fast couple shoot fly"

classes = Counter(label for text, label in data)
vocab = set(w for text, label in data for w in text.split())
wc = {c: Counter() for c in classes}
total = Counter()

for text, label in data:
    wc[label].update(text.split())
    total[label] += len(text.split())

scores = {}

for c in classes:
    score = math.log(classes[c] / len(data))
    for w in new_doc.split():
        score += math.log((wc[c][w] + 1) / (total[c] + len(vocab)))
    scores[c] = score

print("Vocabulary:", sorted(vocab))
print("Class counts:", classes)
print("\nPosterior scores:")
for c, s in scores.items():
    print(c, ":", round(s, 6))

print("\nPredicted class:", max(scores, key=scores.get).upper())
