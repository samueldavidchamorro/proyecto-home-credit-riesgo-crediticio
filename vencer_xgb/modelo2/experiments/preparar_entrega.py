"""Prepara la copia de vencer_xgb/modelo2 hacia el PC del equipo (solo para esta sesión sin shell en el PC).

Empaqueta los resultados crudos por pliegue de cada conjunto adicional en resultados/conjuntos/<conjunto>_crudos.zip
(los scripts de análisis los leen de las carpetas; para reanalizar en el PC, descomprimir en su lugar) y genera la lista
de archivos a copiar. No incluye cache_hc/X.npy (el PC ya tiene vencer_xgb/cache/X.npy, idéntica) ni __pycache__.
Uso: python experiments/preparar_entrega.py <dir_salida>
"""
import json
import os
import shutil
import sys
import zipfile

AQUI = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.dirname(AQUI)
RAIZ = os.path.abspath(os.path.join(M2, "..", ".."))
EXCLUIR = ("cache_hc", "__pycache__", ".pytest_cache")


def main(salida):
    cj = os.path.join(M2, "resultados", "conjuntos")
    for c in sorted(os.listdir(cj)) if os.path.isdir(cj) else []:
        d = os.path.join(cj, c)
        if os.path.isdir(d):
            with zipfile.ZipFile(os.path.join(cj, f"{c}_crudos.zip"), "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(os.listdir(d)):
                    z.write(os.path.join(d, f), arcname=f"{c}/{f}")
    lista = []
    for raiz, dirs, files in os.walk(M2):
        dirs[:] = [x for x in dirs if x not in EXCLUIR and not (os.path.basename(raiz) == "conjuntos")]
        for f in files:
            if f.endswith((".pyc",)):
                continue
            ruta = os.path.join(raiz, f)
            rel = os.path.relpath(ruta, RAIZ)
            if rel.endswith(("experiments/protocolo.md", "resultados/protocolo_sha256.txt")):
                continue                    # ya copiados al PC al fijar el protocolo; no se reescriben
            lista.append(rel)
    for rel in lista:
        dst = os.path.join(salida, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(RAIZ, rel), dst)
    json.dump(sorted(lista), open(os.path.join(salida, "lista.json"), "w"), indent=0)
    print(len(lista), "archivos")


if __name__ == "__main__":
    main(sys.argv[1])
