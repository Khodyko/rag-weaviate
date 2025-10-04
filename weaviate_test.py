import weaviate
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_weaviate.vectorstores import WeaviateVectorStore

def load_documents_from_folder(folder):
    # load docs
    loader = DirectoryLoader(
        path=folder,
        glob="*.txt",
        loader_cls=TextLoader
    )
    documents = loader.load()
    # split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n"],
        chunk_size=1000,
        chunk_overlap=20
    )
    documents = text_splitter.split_documents(documents)
    # Добавляем метаданные с идентификатором из имени файла
    for doc in documents:
        filename = os.path.basename(doc.metadata['source'])  # source содержит путь к файлу
        print("fileName: "+filename)
        doc_id = filename[:5]
        doc.metadata['doc_id'] = doc_id
    return documents  # возвращаем список документов, чтобы далее их можно было добавить

def load_document(documents):
    # Проверка наличия 'doc_id' в каждом документе
    for doc in documents:
        if doc.metadata.get('doc_id') is None:
            raise Exception("doc_id is None")
    # добавляем документы в векторную базу данных
    vectordb.add_documents(documents)


try:

    load_dotenv()
    threshold = 0.75
    openai_key = os.getenv("OPENAI_API_KEY")
    weaviate_client = weaviate.connect_to_local()
    embedding = OpenAIEmbeddings(api_key=openai_key, model="text-embedding-3-small")
    vectordb = WeaviateVectorStore(
        embedding=embedding,
        client=weaviate_client,
        index_name="Document",
        text_key="content"
    )

    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    docs = load_documents_from_folder("/work/weaviate/data/new_articles")
    # load_document(docs)

    embeddings = OpenAIEmbeddings()
    

    query = "We heard from multiple CMOs about what?"
    results_with_scores = vectordb.similarity_search_with_score(query)

    filtered_results = [
        (doc, score) for doc, score in results_with_scores if score > threshold
    ]

    for i, (doc, score) in enumerate(filtered_results):
        print(f"\nDocument {i+1} (score: {score}):")
        print(doc.page_content[:100] + "...")
        print("metadata:", doc.metadata)
    pass
finally:
    print("close")
    weaviate_client.close()