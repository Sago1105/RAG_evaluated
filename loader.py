from langchain_community.document_loaders import PyMuPDFLoader


def load_documents(file_path):
    loader = PyMuPDFLoader(
        file_path=file_path,
        mode="page"
    )

    return loader.load()