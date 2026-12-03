
import nltk
from nltk.corpus import gutenberg
from nltk import word_tokenize, pos_tag, FreqDist

nltk.download('gutenberg')
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')

words = gutenberg.words('austen-emma.txt')

print("Number of words:", len(words))
print("First 20 words:", words[:20])

freq = FreqDist(words)
print("\nMost common words:", freq.most_common(10))

sentence = "The students are learning natural language processing."
tags = pos_tag(word_tokenize(sentence))

print("\nPOS Tags:")
for w, t in tags:
    print(w, "->", t)
