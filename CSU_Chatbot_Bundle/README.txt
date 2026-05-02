CSU RAG Chatbot Integration Bundle
==================================

This bundle contains all the files necessary to integrate the CSU RAG Chatbot into a new website.

Structure:
----------
/backend
    The Python FastAPI server.
    - main.py: Entry point.
    - production_rag.py: Core logic.
    - .env.example: Template for environment variables (API Keys).
    - chunks4.json: The knowledge base.

/frontend
    The React components.
    - /Chatbot: Folder containing Chatbot.tsx and Chatbot.css.
    - .env.example: Contains VITE_BACKEND_URL.

Integration Steps:
------------------
1. Backend: 
   - Move /backend to your server.
   - Run 'pip install -r requirements.txt'.
   - Create a .env file based on .env.example.
   - Run 'python main.py'.

2. Frontend:
   - Copy /frontend/Chatbot to your React project's components folder.
   - Import Chatbot in your main App.tsx.
   - Ensure VITE_BACKEND_URL in your .env points to the running backend.

3. Testing:
   - Ensure the backend URL is accessible from the frontend.
   - Check CORS settings in main.py if you face connection issues.

Generated on: 2026-04-24
