
import re, string, nltk
from bs4 import BeautifulSoup
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

corpus = [
    "I can't wait for the new season of my favorite show!",
    "The COVID pandemic has affected millions of people worldwide.",
    "US stocks fell on Friday after news of rising inflation.",
    "Welcome to the Python programming language website!"
]

def clean(text):
    text = BeautifulSoup(text.lower(), "html.parser").get_text()
    text = re.sub(r'http\S+|www\S+|\d+', '', text)
    return re.sub(r'\s+', ' ', text.translate(str.maketrans('', '', string.punctuation))).strip()

sw = set(stopwords.words('english'))
ps = PorterStemmer()

for i, doc in enumerate(corpus, 1):
    c = clean(doc)
    t = word_tokenize(c)
    f = [w for w in t if w not in sw]
    s = [ps.stem(w) for w in f]

    print("Document", i)
    print("Original:", doc)
    print("Cleaned:", c)
    print("Tokenized:", t)
    print("Stopword Removed:", f)
    print("Stemmed:", s)
    print("-" * 70)
