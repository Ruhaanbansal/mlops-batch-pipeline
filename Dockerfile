FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install dependencies first (layer cache-friendly)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files (data.csv and config.yaml included)
COPY . .

# Run the pipeline; metrics.json and run.log are written inside the container.
# Exit code reflects success (0) or failure (non-zero).
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
