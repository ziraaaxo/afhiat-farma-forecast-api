import modal

# 1. Bangun environment container + install dependensi + salin folder aplikasi & model
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir("app", remote_path="/root/app")
    .add_local_dir("models_prod", remote_path="/root/models_prod")
)

app = modal.App("afhiat-farma-forecast-api", image=image)

# 2. Bungkus aplikasi FastAPI yang sudah ada
@app.function(cpu=1.0, memory=1024)
@modal.asgi_app()
def fastapi_app():
    from app.main import app as web_app
    return web_app