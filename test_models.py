import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure API key
genai.configure(api_key="AIzaSyCcclAr4Dbi9c6UHougHDDqYc4TaQosWIs")

# List available models
print("Available Gemini models:")
for model in genai.list_models():
    if 'generateContent' in model.supported_generation_methods:
        print(f"- {model.name}")
        
# Test the model
try:
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content("Hello, how are you?")
    print(f"\nTest successful with gemini-1.5-flash: {response.text}")
except Exception as e:
    print(f"Error with gemini-1.5-flash: {e}")
    
try:
    model = genai.GenerativeModel('gemini-1.5-pro')
    response = model.generate_content("Hello, how are you?")
    print(f"\nTest successful with gemini-1.5-pro: {response.text}")
except Exception as e:
    print(f"Error with gemini-1.5-pro: {e}")
