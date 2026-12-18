import dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import hashlib

dotenv.load_dotenv()

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)


# vectorstore = Chroma(
#     collection_name="medical_data",
#     embedding_function=model,
#     persist_directory="./chroma",
#     collection_metadata={"hnsw:space": "cosine"}
# )


def read_pdf_file(file_path):
    reader = PdfReader(file_path)
    docs = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()

        if not text:
            continue

        doc = Document(
            page_content=text,
            metadata={
                "source": file_path,
                "page": page_number
            }
        )

        docs.append(doc)

    return docs


def generate_id(docs):
    return [hashlib.md5(doc.page_content.encode()).hexdigest() for doc in docs]


def splitter_func(file):
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=20
    )

    chunks = splitter.split_documents(file)

    return chunks


def main():
    document = read_pdf_file("./symptoms.pdf")
    chunks = splitter_func(document)

    ids = generate_id(chunks)
    print(ids[0])

    # vectorstore.add_documents(chunks , ids=ids)
    # all_docs = vectorstore.get()
    # print(len(all_docs))


    # text = [chunk.page_content for chunk in chunks]
    # vector = model.embed_documents(text)
    # print(len(vector))
    # print(vector[0])
if __name__ == "__main__":
    main()
