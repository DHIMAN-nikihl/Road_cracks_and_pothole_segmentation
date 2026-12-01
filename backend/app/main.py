from fastapi import FastAPI

app = FastAPI(title="Road Damage Segmentation API")


@app.get("/health")
def health_check():
    return {"status": "ok"}