FROM python:3.11-slim
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy tokenizers
WORKDIR /app
COPY . .
RUN mkdir -p out && mv tokenizer.json out/tokenizer.json \
 && python -c "import urllib.request as u; u.urlretrieve('https://github.com/aidenjeong15hunwoo-oss/mini-gpt/releases/download/v1/minigpt2.pt','out/minigpt2.pt')" \
 && ls -l out
ENV PYTHONUTF8=1 MINIGPT_HOST=0.0.0.0 MINIGPT_LOWMEM=1 OMP_NUM_THREADS=1
CMD ["sh", "-c", "python minigpt2.py serve --out out --port ${PORT:-10000} --no_browser"]
