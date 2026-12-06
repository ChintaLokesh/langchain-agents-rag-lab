
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utilities.utils import get_document_info
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

docs, docs_path = get_document_info()


tfidfVectorizer=TfidfVectorizer()
tfidf_matrix=tfidfVectorizer.fit_transform(docs)


queries = ['remote work policy','health insurance','pet policy']

for query in queries:
    query_vector=tfidfVectorizer.transform([query])
    similarities=cosine_similarity(query_vector,tfidf_matrix).flatten()
    top_indices=similarities.argsort()[-3:][::-1]
    print("Results:")
    for i, idx in enumerate(top_indices, 1):
        # Show only document path and score
        doc_name = Path(docs_path[idx]).name  # Just the filename
        print(f"  {i}. Score: {similarities[idx]:.4f} - {doc_name}")
    print()

print("✅ TF-IDF search completed!")
