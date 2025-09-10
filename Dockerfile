FROM python:3.11-slim


WORKDIR /app

COPY requirements.txt .
RUN pip install uv &&\
    uv pip install --system --no-cache-dir -r requirements.txt

RUN apt-get update && apt-get install -y build-essential && rm -rf /var/lib/apt/lists/*

COPY . .

CMD ["python3","tokenizer_test.py"]
