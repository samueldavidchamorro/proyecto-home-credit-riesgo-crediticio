"""Relanza correr.py hasta que ESTADO.txt indique que terminó (máximo 20 relanzamientos).
Uso: python lanzar.py            (fase 1: parada en el primer ganador)
     python lanzar.py --todos    (fase 2: #1-#10 sin parada)
"""
import os
import subprocess
import sys
import time

AQUI = os.path.dirname(os.path.abspath(__file__))
TODOS = "--todos" in sys.argv
env = dict(os.environ, PYTHONIOENCODING="utf-8")
for intento in range(20):
    rc = subprocess.call([sys.executable, "-W", "ignore", "correr.py"] + (["--todos"] if TODOS else []), cwd=AQUI, env=env)
    ruta = os.path.join(AQUI, "ESTADO.txt")
    est = open(ruta, encoding="utf-8").read() if os.path.exists(ruta) else ""
    if ("fase 2 completa" in est) if TODOS else ("GANADOR" in est or "TERMINADO" in est):
        break
    print(f"[lanzar] correr.py terminó con código {rc} sin cerrar; relanzo (intento {intento + 2})", flush=True)
    time.sleep(10)
