from flask import Flask, request, jsonify, render_template
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llm_data_holder import WeaviateDataHolder
from llama_data_holder import WeaviateLlama


# Load environment variables
load_dotenv()
openai_key = os.getenv("OPENAI_API_KEY")

# Initialize Flask app
app = Flask(__name__)

llmDataHolder = WeaviateDataHolder()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/ask', methods=['POST'])
def ask():
    data = request.get_json()
    question = data.get('question')
    answer, doc_info = llmDataHolder.answer_question_from_db(question)

    doc_texts = {doc_id: content for doc_id, content in doc_info.items()}

    return jsonify({'answer': answer, 'doc_texts': doc_texts})

if __name__ == '__main__':
    app.run(debug=True)