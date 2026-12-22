FROM python:3.12-slim

WORKDIR /app

# Matplotlib needs a writable folder, also when the container runs with --user
ENV MPLCONFIGDIR=/tmp/matplotlib

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY config/ config/
COPY tests/ tests/
COPY pytest.ini .

CMD ["pytest"]
