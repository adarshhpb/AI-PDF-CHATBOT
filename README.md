# AI PDF Chatbot

A beautiful and modern web application that allows users to upload PDF documents and ask questions about their content using AI-powered retrieval-augmented generation (RAG).

## Features

- 🤖 **AI-Powered Chat**: Ask questions about your PDF documents using Google's Gemini AI
- 📄 **PDF Upload**: Drag and drop or browse to upload multiple PDF files
- 🔍 **Smart Search**: Uses FAISS for efficient similarity search and retrieval
- 💬 **Interactive Chat**: Beautiful chat interface with conversation history
- 🎨 **Modern UI**: Responsive design with gradient backgrounds and smooth animations
- 📊 **Real-time Status**: See how many chunks are loaded and files uploaded
- 🗑️ **Clear Function**: Reset and clear all uploaded files

## Technology Stack

- **Backend**: Flask (Python web framework)
- **AI Model**: Google Gemini 1.5 Flash
- **Vector Search**: FAISS (Facebook AI Similarity Search)
- **Text Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **PDF Processing**: PyPDF
- **Frontend**: HTML, CSS, JavaScript with modern styling
- **UI Framework**: Custom CSS with Font Awesome icons

## Prerequisites

- Python 3.8 or higher
- Google AI API key (Gemini)

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ai-pdf-chatbot.git
   cd ai-pdf-chatbot
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Set up environment variables**
   - Create a `.env` file in the root directory
   - Add your Google AI API key:
     ```
     GOOGLE_API_KEY=your_api_key_here
     ```

6. **Run the application**
   ```bash
   python app.py
   ```

7. **Open your browser**
   - Navigate to `http://localhost:5000`

## Usage

1. **Upload PDFs**: Use the upload section to add your PDF documents
2. **Ask Questions**: Type your questions in the chat interface
3. **Get AI Responses**: The system will search through your documents and provide relevant answers
4. **Manage Files**: Use the clear button to remove all uploaded files and start fresh

## Project Structure

```
ai-pdf-chatbot/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── .env                  # Environment variables (create this)
├── .gitignore           # Git ignore file
├── README.md            # Project documentation
├── templates/
│   └── index.html       # Main HTML template
├── static/
│   └── style.css        # CSS styles
├── datasets/            # Sample PDF files (optional)
├── uploads/             # Uploaded PDF files (auto-created)
└── venv/               # Virtual environment (auto-created)
```

## Configuration

### Environment Variables

Create a `.env` file with the following variables:

```env
GOOGLE_API_KEY=your_google_ai_api_key
FLASK_ENV=development
FLASK_DEBUG=True
```

### Model Configuration

The application uses:
- **Gemini Model**: `gemini-1.5-flash` (configurable in `app.py`)
- **Embedding Model**: `all-MiniLM-L6-v2`
- **Chunk Size**: 500 words with 100 word overlap
- **Search Results**: Top 3 most relevant chunks

## API Endpoints

- `GET /` - Main application page
- `POST /upload` - Upload PDF files
- `POST /chat` - Send chat messages
- `POST /clear` - Clear all uploaded files
- `GET /status` - Get system status

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Google AI for the Gemini API
- Facebook Research for FAISS
- Hugging Face for Sentence Transformers
- The open-source community for various libraries used

## Troubleshooting

### Common Issues

1. **API Key Error**: Make sure your Google AI API key is valid and properly set in the `.env` file
2. **Model Not Found**: Ensure you're using a supported Gemini model name
3. **Memory Issues**: Large PDF files may require more RAM for processing
4. **Upload Errors**: Check file permissions in the uploads directory

### Support

If you encounter any issues, please open an issue on GitHub with:
- Error message
- Steps to reproduce
- Your environment details (OS, Python version, etc.)
