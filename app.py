from flask import Flask, render_template, request, jsonify
import os
import faiss
import numpy as np
import google.generativeai as genai
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
import shutil


# ==========================
# ✅ Load Environment Variables
# ==========================
load_dotenv()

# Configure Google AI API
api_key = os.getenv('GOOGLE_API_KEY')
if not api_key:
    raise ValueError("Please set your GOOGLE_API_KEY environment variable")
genai.configure(api_key=api_key)


# ==========================
# ✅ Initialize Flask App
# ==========================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for dynamic content
chunks = []
embeddings = None
index = None
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# ==========================
# ✅ PDF Processing Functions
# ==========================
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'pdf'

def process_uploaded_pdfs():
    """Process all PDFs in the upload folder and rebuild the index"""
    global chunks, embeddings, index
    
    upload_folder = app.config['UPLOAD_FOLDER']
    pdf_files = [os.path.join(upload_folder, f) for f in os.listdir(upload_folder) if f.endswith('.pdf')]
    
    # Also include existing dataset PDFs
    dataset_folder = "datasets"
    if os.path.exists(dataset_folder):
        dataset_pdfs = [os.path.join(dataset_folder, f) for f in os.listdir(dataset_folder) if f.endswith('.pdf')]
        pdf_files.extend(dataset_pdfs)
    
    if not pdf_files:
        return False
    
    all_text = ""
    for file in pdf_files:
        try:
            all_text += extract_text_from_pdf(file) + "\n\n"
        except Exception as e:
            print(f"Error processing {file}: {e}")
            continue
    
    if not all_text.strip():
        return False
    
    # Create new chunks and embeddings
    chunks = chunk_text(all_text)
    if not chunks:
        return False
    
    embeddings = embedder.encode(chunks, show_progress_bar=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    
    return True


# ==========================
# ✅ PDF Text Extraction
# ==========================
def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text
    return text


# ==========================
# ✅ Text Chunking
# ==========================
def chunk_text(text, chunk_size=500, overlap=100):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i + chunk_size]
        chunks.append(' '.join(chunk))
        i += chunk_size - overlap
    return chunks


# ==========================
# ✅ Initialize with existing PDFs
# ==========================
def initialize_with_existing_pdfs():
    """Initialize the system with existing PDFs from datasets folder"""
    global chunks, embeddings, index
    
    pdf_folder = "datasets"
    if not os.path.exists(pdf_folder):
        print("❌ No datasets folder found. System ready for PDF uploads.")
        return
    
    pdf_files = [os.path.join(pdf_folder, f) for f in os.listdir(pdf_folder) if f.endswith('.pdf')]
    
    if not pdf_files:
        print("❌ No PDF files found in the 'datasets' folder. System ready for PDF uploads.")
        return

    all_text = ""
    for file in pdf_files:
        print(f"Processing: {file}")
        all_text += extract_text_from_pdf(file) + "\n\n"

    print(f"✅ Total text extracted: {len(all_text)} characters")
    
    chunks = chunk_text(all_text)
    print(f"✅ Total chunks created: {len(chunks)}")
    
    embeddings = embedder.encode(chunks, show_progress_bar=True)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype('float32'))
    
    print(f"✅ FAISS index built with {index.ntotal} vectors")

# Initialize with existing PDFs
initialize_with_existing_pdfs()


# ==========================
# ✅ Gemini Model Setup
# ==========================
# Configure safety settings to avoid blocking
safety_settings = [
    {
        "category": "HARM_CATEGORY_HARASSMENT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE"
    },
    {
        "category": "HARM_CATEGORY_HATE_SPEECH",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE"
    },
    {
        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE"
    },
    {
        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
        "threshold": "BLOCK_MEDIUM_AND_ABOVE"
    }
]

model = genai.GenerativeModel(
    'gemini-1.5-flash',
    safety_settings=safety_settings
)


# ==========================
# ✅ Retrieval-Augmented Generation (RAG)
# ==========================
conversation_history = []


def retrieve(query, k=3):
    q_emb = embedder.encode([query])
    D, I = index.search(np.array(q_emb).astype('float32'), k)
    return [chunks[i] for i in I[0]]


def rag_answer(query):
    try:
        # Get relevant context
        context = '\n'.join(retrieve(query))
        print(f"Retrieved context length: {len(context)}")

        # Build conversation history
        history_str = ""
        for turn in conversation_history[-3:]:  # Only keep last 3 turns to avoid token limit
            history_str += f"User: {turn['query']}\nAssistant: {turn['response']}\n"

        # Create a more concise prompt
        prompt = f"""Answer this question based on the provided context. Be concise and helpful.

Context: {context[:2000]}

Question: {query}

Answer:"""

        print(f"Sending prompt to Gemini (length: {len(prompt)})")
        response = model.generate_content(prompt)
        
        if response and response.text:
            answer = response.text.strip()
            conversation_history.append({'query': query, 'response': answer})
            return answer
        else:
            return "I couldn't generate a response. Please try rephrasing your question."
            
    except Exception as e:
        print(f"Error in rag_answer: {str(e)}")
        # Fallback to simpler prompt
        try:
            # Much simpler fallback
            simple_context = '\n'.join(retrieve(query))[:1000]  # Limit context size
            simple_prompt = f"Answer this question: {query}\n\nUsing this information: {simple_context}"
            
            print(f"Trying fallback prompt (length: {len(simple_prompt)})")
            response = model.generate_content(simple_prompt)
            
            if response and response.text:
                answer = response.text.strip()
                return answer
            else:
                return "I'm having trouble generating a response. Please try a simpler question."
                
        except Exception as e2:
            print(f"Fallback also failed: {str(e2)}")
            return f"Error: {str(e2)[:200]}. Please check your internet connection and try again."


# ==========================
# ✅ Flask Routes
# ==========================

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_query = data.get('query')

    if not user_query:
        return jsonify({'error': 'Query cannot be empty'}), 400

    # Check if index exists
    if index is None or len(chunks) == 0:
        return jsonify({'error': 'No documents available. Please upload PDF files first.'}), 400

    try:
        answer = rag_answer(user_query)
        return jsonify({'answer': answer})
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Process the uploaded PDFs and rebuild index
        success = process_uploaded_pdfs()
        if success:
            return jsonify({'message': f'File {filename} uploaded and processed successfully!', 'chunks': len(chunks)})
        else:
            return jsonify({'error': 'Failed to process the uploaded file'}), 500
    else:
        return jsonify({'error': 'Invalid file type. Please upload a PDF file.'}), 400


@app.route('/clear', methods=['POST'])
def clear_uploads():
    """Clear all uploaded files and reset the system"""
    global chunks, embeddings, index
    
    # Clear uploaded files
    upload_folder = app.config['UPLOAD_FOLDER']
    if os.path.exists(upload_folder):
        shutil.rmtree(upload_folder)
        os.makedirs(upload_folder, exist_ok=True)
    
    # Reset to original datasets
    initialize_with_existing_pdfs()
    
    return jsonify({'message': 'All uploaded files cleared. System reset to original datasets.'})


@app.route('/status')
def status():
    """Get the current status of the system"""
    return jsonify({
        'chunks_loaded': len(chunks) if chunks else 0,
        'index_ready': index is not None and index.ntotal > 0 if index else False,
        'files_uploaded': len([f for f in os.listdir(app.config['UPLOAD_FOLDER']) if f.endswith('.pdf')]) if os.path.exists(app.config['UPLOAD_FOLDER']) else 0
    })


# ==========================
# ✅ Run App
# ==========================
if __name__ == '__main__':
    app.run(debug=True)
