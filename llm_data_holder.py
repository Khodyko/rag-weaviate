import weaviate
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_weaviate.vectorstores import WeaviateVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.chat_models import init_chat_model

class WeaviateDataHolder:

    def __init__(self):
        load_dotenv()
        self.threshold = 0.75
        self.openai_key = os.getenv("OPENAI_API_KEY")
        self.weaviate_client = weaviate.connect_to_local()
        self.embedding = OpenAIEmbeddings(api_key=self.openai_key, model="text-embedding-3-small")
        self.model = init_chat_model("gpt-4o-mini", model_provider="openai")
        self.vectordb = WeaviateVectorStore(
            embedding=self.embedding,
            client=self.weaviate_client,
            index_name="Document",
            text_key="content"
        )
        doci=self.load_documents_from_folder(folder="/work/weaviate/data/new_articles")
        self.load_document(doci)

    def load_documents_from_folder(self, folder):
        loader = DirectoryLoader(
            path=folder,
            glob="*.txt",
            loader_cls=TextLoader
        )
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n"],
            chunk_size=1000,
            chunk_overlap=20
        )
        documents = text_splitter.split_documents(documents)
        for doc in documents:
            filename = os.path.basename(doc.metadata['source'])
            doc_id = filename[:5]
            doc.metadata['doc_id'] = doc_id
        return documents

    def load_document(self, documents):
        for doc in documents:
            if doc.metadata.get('doc_id') is None:
                raise Exception("doc_id is None")
        self.vectordb.add_documents(documents)

    def generate_llm_logical_input(self, input):
        system_prompt = (
            "You are tasked with generating multiple variations of a user query to improve search effectiveness in business, bank document search. "
            "Create 5 variations."
            "These variations should include synonyms, rephrases, and logical extensions of the original query. "
            "Every variation should be prepared as analog in-text of document use."
            "The goal is to handle potential ambiguities and broaden the search scope. "
            "Return the variations as a list without any comments divided by '\n'."
            "\n\n"
            "Original query: {input}"
        )

        # Create the prompt string
        prompt_str = system_prompt.format(input=input)

        # Invoke the LLM to generate variations
        response = self.model.invoke(prompt_str)  # Pass the prompt string directly
        print(response)
        variations = response.content.splitlines()

        # Print variations
        print("variations: " + ", ".join(variations))

        return variations

    def answer_question_from_db(self, input, score_threshold=0.2):
        input_variations = self.generate_llm_logical_input(input=input)
        # results_with_scores = self.vectordb.similarity_search_with_score(input_variations)


        # Initialize an empty list to collect results
        all_results_with_scores = []
        seen_doc_ids = set()  # Set to track unique document IDs
        # Perform similarity search for each variation and collect unique results
        for variation in input_variations:
            results_with_scores = self.vectordb.similarity_search_with_score(variation)
            
            for doc, score in results_with_scores:
                doc_id = doc.metadata.get('doc_id', 'Нет ID')
                if doc_id not in seen_doc_ids and score > score_threshold:
                    seen_doc_ids.add(doc_id)  # Mark this doc ID as seen
                    all_results_with_scores.append((doc, score))
                    
        context = "\n\n".join(doc.page_content for doc, _ in all_results_with_scores)

        system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use only the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the "
            "answer concise. Answer in Russian."
            "\n\n"
            "{context}"
        )
        
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", input),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(
            llm=self.model,
            prompt=prompt,
        )
        
        rag_chain = create_retrieval_chain(self.vectordb.as_retriever(), question_answer_chain)
        response = rag_chain.invoke({"input": input})
        answer = response["answer"]

        doc_info = {doc.metadata['doc_id']: doc.page_content for doc, _ in all_results_with_scores}
        return answer, doc_info
    
