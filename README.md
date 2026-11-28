# Data Product Titanic (Actividad 2)

| Archivo | Rol |
|---|---|
| train.py | Data Scientist: limpia datos, entrena y guarda el modelo |
| main.py | Engineer 1: API FastAPI (`/predict`, `/health`) |
| static/index.html | Engineer 2: formulario HTML |
| test_api.py | QA/Tester: pruebas de integración |

## Pasos en Replit
1. Crear un Repl de Python y subir todos los archivos (mantener la carpeta `static/`).
2. En la Shell: `pip install -r requirements.txt`
3. Ejecutar con el botón Run (o `uvicorn main:app --host 0.0.0.0 --port 8000`). El modelo se entrena solo la primera vez.
4. Abrir el Webview: se ve el formulario. Documentación automática de la API en `/docs`.
5. Pruebas: `pytest -v`
