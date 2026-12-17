FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.codeqa/models
COPY requirements.txt ./
RUN pip install --no-cache-dir torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY codeqa ./codeqa
COPY scripts ./scripts
COPY eval ./eval
RUN useradd --create-home codeqa && mkdir -p /app/.codeqa && chown -R codeqa:codeqa /app
USER codeqa
EXPOSE 8000
CMD ["uvicorn", "codeqa.api:app", "--host", "0.0.0.0", "--port", "8000"]
