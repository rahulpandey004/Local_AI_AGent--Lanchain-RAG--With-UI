from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

app = Flask(__name__, static_folder='ui', static_url_path='/')
CORS(app)

# initialize model and prompt (same template as your interactive script)
model = OllamaLLM(model="llama3.2")
template = """ You are an exeprt in answering questions about Brief Industrial Profile of District Kanpur Nagar Here are some relevant 
docs: {docs} 
Here is the question to answer: {question} """
prompt = ChatPromptTemplate.from_template(template)


@app.route('/')
def index():
    return send_from_directory('ui', 'index.html')


@app.route('/api/query', methods=['POST'])
def query():
    data = request.get_json(force=True)
    question = data.get('question', '')
    if not question:
        return jsonify({'error': 'question required'}), 400

    # get relevant docs from your vector store
    try:
        hits = retriever.get_relevant_documents(question)
    except Exception:
        # fallback to generic call if API is different
        try:
            hits = retriever.invoke(question)
        except Exception as e:
            return jsonify({'error': f'retriever error: {e}'}), 500

    docs = "\n\n---\n\n".join([getattr(d, 'page_content', str(d)) for d in hits])

    # call LLM chain
    try:
        chain = prompt | model
        result = chain.invoke({"docs": docs, "question": question})
        answer = str(result)
    except Exception as e:
        return jsonify({'error': f'llm error: {e}'}), 500

    return jsonify({'answer': answer})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=True)
