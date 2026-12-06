
from pathlib import Path


def read_docs():
    docs = []
    docs_path = []
    main_directory = Path(__file__).resolve().parent.parent
    docs_dir = main_directory / "docs"
    files = sorted(docs_dir.rglob("*.md"))

    for file_path in files:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    docs.append(content)
                    docs_path.append(str(file_path))
        except Exception as e:
            print(f" could not read the file:{file_path}: {e}")
    return docs, docs_path


def get_document_info():
    docs, docs_path = read_docs()
    print(f"loaded {len(docs)} documents")
    print("\n Documents:")
    for i, (doc, path) in enumerate(zip(docs, docs_path)):
        print(f"{i + 1}. [{path}] {doc[:80]}{'...' if len(doc) > 80 else ''}")

    return docs, docs_path


if __name__ == "__main__":
    get_document_info()