FROM python:3.13-slim

WORKDIR /app

COPY service/requirements.txt /app/service/requirements.txt
RUN pip install --no-cache-dir -r /app/service/requirements.txt

COPY . /app

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
EXPOSE 8000
USER nobody
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
