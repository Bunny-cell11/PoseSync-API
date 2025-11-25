# Use a Python base image that includes essential development tools
# using buster-slim is good, but media pipe can be tricky, so using a slightly fuller image
FROM python:3.10-slim-buster

# Set environment variables
ENV PYTHONUNBUFFERED 1
ENV APP_HOME /app
WORKDIR $APP_HOME

# Install system dependencies needed for MediaPipe, OpenCV, and compilation
# The 'headless' version of OpenCV needs very few graphical dependencies,
# but general build tools are often required.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    libsm6 \
    libxext6 \
    libxrender1 && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements file and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY src /app/src
# Create video directory
RUN mkdir -p /app/uploaded_videos

# Expose the port the server will run on
EXPOSE 80

# Command to run the application using Uvicorn
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "80"]
