FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY .streamlit .streamlit
COPY src src
COPY reports reports
COPY api.py dashboard.py ./
CMD ["uvicorn","api:app","--host","0.0.0.0"]

