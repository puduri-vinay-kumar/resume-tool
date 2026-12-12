# Resume Tool: docker build -t resume-tool .   (how to run it: see README.md)
FROM python:3.12-slim

# git: the "Git clone" repository scan method. libgl1 and libglib2.0-0: the scanned-PDF reader (OpenCV).
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home app && mkdir /data && chown app:app /data
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "rapidocr-onnxruntime>=1.4"

# .dockerignore keeps keys, resumes and results out of the image.
COPY --chown=app:app . .
RUN chown app:app /app
USER app

# the repository cache; mount a volume here to keep it between runs
ENV TECH_CACHE_PATH=/data/tech-cache.db
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
