<div align="center">
  <h1>Luman AI</h1>
  <h3>Precision Medical Diagnostics powered by Computer Vision & Full-Stack AI</h3>
  <a href="https://luman-ai-app.hf.space"><strong>🚀 View Live App on Hugging Face Spaces</strong></a>
</div>

<br />

<div align="center">
  <img src="https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLOv8-00FFFF?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Groq_API-F59E0B?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Supabase-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white" />
</div>

## 🌟 About The Project
Luman AI is a state-of-the-art web application engineered to democratize access to rapid, high-accuracy medical diagnostics. Built ground-up for the **IITRAM FLUX Hackathon**, this platform operationalizes massive PyTorch and YOLO architectures into a seamless, highly responsive cloud web application.

By combining three specialized deep learning models alongside a large language model (LLM) agent, Luman AI empowers medical professionals with instant, AI-driven second opinions.

## ✨ Key Features
* 🧠 **Mask R-CNN Brain Tumor Segmenter:** Analyzes brain MRIs to detect and segment tumors with pixel-perfect contour prediction.
* 🫁 **YOLOv8 Lung Tumor Detection:** Rapid, high-confidence bounding-box detection for lung radiograph anomalies.
* 🦴 **YOLOv8 Bone Fracture Detection:** Instant localization of structural bone fractures in X-ray imagery.
* 🤖 **Llama-Powered Medical Chatbot:** Integrated Groq conversational agent (`llama-3.3-70b`) that automatically dynamically parses the patient's latest scan results to provide contextual, data-driven medical insights.
* 🔐 **Secure Medical Dashboard:** Role-based access control, HIPAA-compliant structure, and patient data persistence via Supabase Postgres.
* ☁️ **Cloud Native Architecture:** Containerized backend using Docker handling inference on-the-fly and routing to cloud storage buckets.

## ⚙️ Architecture & Tech Stack
- **Backend Infrastructure:** FastAPI (Python) functioning as a highly concurrent API gateway.
- **Frontend Layer:** Vanilla HTML5, CSS3, JavaScript (Designed around a modern dark-mode glassmorphic aesthetic with 0 framework overhead).
- **Core AI Engine:** PyTorch, Torchvision, Ultralytics (YOLOv8), OpenCV.
- **LLM Integration:** Groq completions API for instantaneous, sub-second medical context reasoning. 
- **Database / Auth:** PostgreSQL, Supabase Storage Buckets, GoTrue Auth.
- **Cloud Hosting:** Packaged via Docker and deployed entirely autonomously to Hugging Face Spaces.

## 🛠️ Reproducing Locally
*Note: Due to GitHub's stringent file size limitations, the ultra-massive `.pt` PyTorch weight files have been intentionally omitted from this repository.*

To spin this architecture up on your local machine:
1. Clone the repository and navigate inside:
   ```bash
   git clone <YOUR-GITHUB-REPO-HERE>
   cd "Luman AI"
   ```
2. Install the rigid backend requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Populate the required environment secrets (or securely inject them):
   ```text
   SUPABASE_URL="your-supabase-url"
   SUPABASE_ANON_KEY="your-anon-key"
   ```
4. Boot the FastAPI ASGI server:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 7860
   ```

Wait for the models to initialize in memory, then navigate to `http://localhost:7860` to access the Luman AI portal.
