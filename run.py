"""Peluncur lokal dan produksi untuk aplikasi web AquaGreen AI."""

import os

import uvicorn

if __name__ == "__main__":
    is_cloud = "PORT" in os.environ
    host = os.getenv("HOST", "0.0.0.0" if is_cloud else "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    reload_mode = os.getenv("RELOAD", "false" if is_cloud else "true").lower() == "true"

    print(f"Menjalankan AquaGreen AI di http://{host}:{port} (reload={reload_mode}) ...")
    uvicorn.run("backend.main:app", host=host, port=port, reload=reload_mode)
