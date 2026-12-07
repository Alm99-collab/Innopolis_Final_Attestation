# Образ приложения: docker compose up --build, затем http://localhost:8501
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PLANNER_WORKSPACE=/workspace

WORKDIR /app
COPY requirements.txt .
# PyTorch ставится в сборке для процессора: без библиотек CUDA образ меньше на несколько гигабайт
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && pip install -r requirements.txt

COPY . .
RUN useradd --create-home --uid 1000 planner \
 && mkdir -p /workspace && chown planner /workspace
USER planner
VOLUME /workspace
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"
# browser.serverAddress задан, чтобы Streamlit не запрашивал внешний IP-адрес у стороннего сервиса
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false", "--browser.serverAddress=localhost"]
