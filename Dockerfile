# ЛР14. Легкий образ API (python:3.11-slim, непривілейований користувач).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data
COPY graph_data ./graph_data

# не root: окремий користувач без оболонки та домашньої теки
RUN useradd --system --no-create-home --shell /usr/sbin/nologin appuser && chown -R appuser /srv
USER appuser

EXPOSE 8000
# healthcheck без curl: python з стандартної бібліотеки
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status==200 else 1)"

CMD ["python", "-m", "uvicorn", "app.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
