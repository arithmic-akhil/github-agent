FROM python:3.11-slim

WORKDIR /app

COPY src/ /app

RUN pip install --no-cache-dir \
    fastapi uvicorn \
    "langchain==0.3.27" \
    "langchain-openai==0.3.29" \
    "langchain-core==0.3.74" \
    "langchain-community==0.3.27" \
    "openai<1.100.0" \
    requests pymongo python-dotenv python-multipart \
    PyPDF2 openpyxl pandas python-docx pycryptodome \
    python-dateutil faiss-cpu

ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "5000", "--timeout-keep-alive", "600"]

