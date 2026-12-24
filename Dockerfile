FROM python:3.12-slim

RUN useradd --create-home app
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/opt/models GLASSBOX_STATE=/state

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[claude]"

# The search models are part of the image, so the container starts without a download.
RUN python -c "from glassbox.embed import CrossEncoder, FastEmbedder; FastEmbedder().query('x'); CrossEncoder().scores('x', ['y'])"

COPY corpus ./corpus
COPY models ./models
RUN mkdir /state && chown app /state
USER app
VOLUME /state
EXPOSE 8000
HEALTHCHECK --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/status')"
CMD ["glassbox", "serve", "--host", "0.0.0.0"]
