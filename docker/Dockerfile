FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir --only-binary=llama-cpp-python \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
    llama-cpp-python==0.3.38
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# an empty named volume inherits this ownership
RUN install -d -o 1000 -g 1000 /app/data
ENV PYTHONPATH=/app/src PYTHONDONTWRITEBYTECODE=1 HOME=/tmp STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
EXPOSE 8501
CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501"]
