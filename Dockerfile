FROM python:3.12-slim

WORKDIR /app

RUN groupadd -r rag && useradd -r -g rag -d /app rag

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/

RUN chown -R rag:rag /app
USER rag

EXPOSE 8430

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8430"]
