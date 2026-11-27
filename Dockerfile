FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# モデル（約26GB）をイメージに同梱し、起動時のダウンロードを無くす
ENV HF_HOME=/opt/hf-cache
COPY bake_models.py .
RUN python bake_models.py
ENV HF_HUB_OFFLINE=1

COPY handler.py .
CMD ["python", "-u", "handler.py"]
