# BASE IMAGE
FROM python:3.11-slim

# Set Working directory inside container
WORKDIR /app

# COPY all necessary files 
COPY backend/ backend/
COPY frontend/ frontend/

# Copy requirements
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Run the FASTAPI APP
CMD ["uvicorn", "backend.inference:app", "--host", "0.0.0.0", "--port", "8000"]
 