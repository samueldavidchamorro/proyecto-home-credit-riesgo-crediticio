"""Relanza ajustar.py hasta completar 500 trials y luego la extensión a 620 (máximo 30 relanzamientos)."""
import os
import subprocess
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, PYTHONIOENCODING="utf-8")
for objetivo in (500, 620):
    for intento in range(30):
        rc = subprocess.call([sys.executable, "-W", "ignore", "ajustar.py", str(objetivo)], cwd=AQUI, env=env)
        est = open(os.path.join(AQUI, "ESTADO.txt"), encoding="utf-8").read()
        if f"búsqueda terminada: {objetivo}" in est:
            break
        print(f"[lanzar] ajustar.py terminó con código {rc}; relanzo (intento {intento + 2})", flush=True)
        time.sleep(15)
