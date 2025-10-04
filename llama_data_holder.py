import os
import requests
import weaviate
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_weaviate.vectorstores import WeaviateVectorStore
from langchain.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings

class WeaviateLlama:
    def __init__(self):
        load_dotenv()

        # URL API Llama (Ollama)
        self.api_url = "http://localhost:11434/api/generate"
        self.model_name = "llama3:8b"  # Название модели для API
        self.threshold = 0.75  # порог для фильтрации результатов

        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.embedder = OpenAIEmbeddings(api_key=self.openai_key, model="text-embedding-3-small")
        # Подключение к Weaviate
        self.weaviate_client = weaviate.connect_to_local()
        self.vector_store = WeaviateVectorStore(
            embedding=self.embedder,
            client=self.weaviate_client,
            index_name="Document",
            text_key="content"
        )

    def load_documents_from_folder(self, folder):
        """
        Загружает документы из папки и разбивает их на части.
        """
        loader = DirectoryLoader(
            path=folder,
            glob="*.txt",
            loader_cls=TextLoader
        )
        documents = loader.load()

        # Разделение документов на меньшие части
        text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n"],
            chunk_size=1000,
            chunk_overlap=20
        )
        documents = text_splitter.split_documents(documents)

        # Добавление doc_id на основе имени файла
        for doc in documents:
            filename = os.path.basename(doc.metadata['source'])
            doc_id = filename[:5]
            doc.metadata['doc_id'] = doc_id

        return documents

    def add_documents_to_weaviate(self, documents):
        """
        Добавляет документы в векторное хранилище Weaviate.
        """
        self.vector_store.add_documents(documents)

    def generate_variations(self, input_text):
        """
        Генерирует варианты пользовательского запроса через API Llama.
        """
        print("generate_variations "+input_text)
        prompt = (
            "You are an assistant for generating query variations to improve search. "
            "Create 2 variations including synonyms, rephrases, and logical extensions. "
            "Return them as a list, each on a new line.\n"
            "Don't use any comments."
            f"Original query: {input_text}"
        )
        print(prompt)

        response = self._call_llama_api(prompt)

        print("response!!!!!!!!!!!!!!!: " + response)
        variations = response.strip().split('\n')
        print("Variations:", variations)
        return variations

    def _call_llama_api(self, prompt):
        """
        Вызов API Llama для генерации текста.
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": 200,
            "temperature": 0.7,
            "top_p": 0.9,
            "stream": False
        }
        response = requests.post(self.api_url, json=payload)
        print("response1:"+response.text)
        if response.status_code == 200:
            try:
                data = response.json()
                return data.get('response', '')
            except ValueError as e:
                print("JSON decode error:", e)
                print("Response text:", response.response)
                raise
        else:
            raise Exception(f"API error: {response.status_code} - {response.response}")

    def answer_question_from_db(self, input_text, score_threshold=0.2):
        """
        Генерирует вариации запроса, ищет релевантные документы и формирует ответ.
        """
        input_variations = self.generate_variations(input_text)

        results_with_scores = []
        seen_doc_ids = set()

        # Поиск по каждой вариации
        for variation in input_variations:
            results = self.vector_store.similarity_search_with_score(variation)
            for doc, score in results:
                doc_id = doc.metadata.get('doc_id', 'Нет ID')
                if doc_id not in seen_doc_ids and score > score_threshold:
                    seen_doc_ids.add(doc_id)
                    results_with_scores.append((doc, score))

        # Формируем контекст для модели
        context = "\n\n".join(doc.page_content for doc, _ in results_with_scores)

        # Создаём промпт для модели
        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use only the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know.\n\n"
            f"Context: {context}"
        )
        # Передаем готовый промпт в API
        answer = self._call_llama_for_answer(system_prompt)
        
        print("answer" + answer)
        # Собираем информацию по документам
        doc_info = {doc.metadata['doc_id']: doc.page_content for doc, _ in results_with_scores}
        return answer, doc_info

    def _call_llama_for_answer(self, prompt_text):
        """
        Вызов API Llama для получения ответа.
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt_text,
            "max_tokens": 300,
            "temperature": 0.3,
            "stream": False
        }
        response = requests.post(self.api_url, json=payload)
        if response.status_code == 200:
            data = response.json()
            return data.get('response', '').strip()
        else:
            raise Exception(f"API error: {response.status_code} - {response.response}")