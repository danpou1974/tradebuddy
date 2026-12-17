# -*- coding: utf-8 -*-
"""
mutacion.py
===========
Analisis de mutacion de los modulos puros del backend.

Rompe el codigo a proposito, de a un cambio por vez, y vuelve a correr los
tests. Si ningun test se entera, ese codigo no estaba probado de verdad: la
cobertura dice que lineas se EJECUTAN, esto dice cuales se VERIFICAN.

Se aplica a los tres modulos que se escribieron para ser probables sin levantar
el servidor: identidad.py (quien puede tocar los datos de quien), regime_auth.py
(limite de pedidos y la IP real detras del proxy) y textos_alerta.py (el aviso
en los 11 idiomas). Son justo donde un error pasa desapercibido, porque no se ve
en pantalla.

api_server.py no se muta: necesita FastAPI levantado y no tiene tests propios.

LOS 7 QUE SOBREVIVEN HOY NO SON HUECOS
--------------------------------------
El puntaje es 86% (42 de 49). Los 7 restantes se revisaron uno por uno y son
"mutantes equivalentes": el cambio no altera nada observable, asi que ningun
test puede detectarlos. No hay que perseguirlos.

  textos_alerta.py:70,72,74  los bordes 1000, 1 y 0 del formateo. Comprobado
                             empiricamente: correr el borde da el MISMO texto en
                             los seis valores de prueba, porque el rstrip final
                             normaliza los ceros sobrantes. Que sobrevivan es
                             prueba de que el formateo es robusto, no de que
                             falte un test.
  identidad.py:88            `hubo_token and token_valido` -> `or`. No hay
                             entrada alcanzable que cambie: token_valido=True
                             implica hubo_token=True, y el if anterior ya atrapa
                             el caso del token invalido devolviendo 401.
  identidad.py:95,97         texto de un mensaje de error y de un registro.
  regime_auth.py:193         `if __name__ == "__main__"`, intestable por
                             definicion.

Si el puntaje BAJA de 86%, es que entro codigo sin test. Si sube, mejor.

Uso:
    python mutacion.py              (los tres modulos)
    python mutacion.py identidad    (uno solo)
    python mutacion.py --listar     (que mutaciones haria, sin correr)

SIEMPRE restaura los archivos, incluso con Ctrl+C.
"""

from __future__ import print_function

import io
import os
import re
import subprocess
import sys

# modulo -> sus tests
MODULOS = {
    "identidad": "test_identidad",
    "regime_auth": "test_regime_auth",
    "textos_alerta": "test_textos_alerta",
}

# Los cambios que produce un error de tipeo o de razonamiento de verdad.
MUTACIONES = [
    (" >= ", " > ", "mayor-o-igual -> mayor"),
    (" <= ", " < ", "menor-o-igual -> menor"),
    (" > ", " >= ", "mayor -> mayor-o-igual"),
    (" < ", " <= ", "menor -> menor-o-igual"),
    (" == ", " != ", "igual -> distinto"),
    (" != ", " == ", "distinto -> igual"),
    (" and ", " or ", "y -> o"),
    (" or ", " and ", "o -> y"),
    (" + ", " - ", "suma -> resta"),
    (" - ", " + ", "resta -> suma"),
    ("not ", "", "quita la negacion"),
    ("True", "False", "verdadero -> falso"),
    ("False", "True", "falso -> verdadero"),
    ("return None", "return ''", "None -> cadena vacia"),
]


def mutantes_de(nombre):
    """Lista de (linea_idx, original, mutada, que_cambio)."""
    ruta = nombre + ".py"
    lineas = io.open(ruta, encoding="utf-8").read().split("\n")
    salida = []
    dentro_de_docstring = False
    for i, linea in enumerate(lineas):
        # Los comentarios y los docstrings no cambian el comportamiento.
        comillas = linea.count('"""')
        if comillas >= 2:
            continue                      # docstring de una sola linea
        if comillas == 1:
            dentro_de_docstring = not dentro_de_docstring
            continue
        if dentro_de_docstring or linea.strip().startswith("#") or not linea.strip():
            continue
        # Donde empieza el comentario al final de la linea, si lo hay. Lo que
        # este despues no cambia el comportamiento, asi que mutarlo produce un
        # "sobreviviente" que es puro ruido en el informe.
        corte = linea.find("#")
        if corte == -1:
            corte = len(linea)
        for buscar, reemplazar, que in MUTACIONES:
            pos = linea.find(buscar)
            if pos == -1 or pos >= corte:
                continue
            salida.append((i, linea, linea.replace(buscar, reemplazar, 1), que))
    return salida


def tests_pasan(modulo):
    """True si los tests pasan, o sea el mutante SOBREVIVIO."""
    entorno = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run(
        [sys.executable, "-m", "unittest", MODULOS[modulo]],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=entorno, timeout=120,
    )
    return r.returncode == 0


def main():
    args = [a for a in sys.argv[1:]]
    solo_listar = "--listar" in args
    pedidos = [a for a in args if not a.startswith("--")] or list(MODULOS)

    for m in pedidos:
        if m not in MODULOS:
            print("modulo desconocido: %s (hay: %s)" % (m, ", ".join(MODULOS)))
            return 1

    todos = []
    for modulo in pedidos:
        for (i, orig, mut, que) in mutantes_de(modulo):
            todos.append((modulo, i, orig, mut, que))

    print("\nAnalisis de mutacion: %s" % ", ".join(pedidos))
    print("%d mutantes generados\n" % len(todos))

    if solo_listar:
        for (modulo, i, _o, _m, que) in todos[:40]:
            print("  %s.py:%d  %s" % (modulo, i + 1, que))
        if len(todos) > 40:
            print("  ... y %d mas" % (len(todos) - 40))
        return 0

    respaldos = {}
    for modulo in pedidos:
        respaldos[modulo] = io.open(modulo + ".py", encoding="utf-8").read()

    def restaurar():
        for mod, contenido in respaldos.items():
            io.open(mod + ".py", "w", encoding="utf-8", newline="\n").write(contenido)

    sobrevivientes = []
    muertos = 0
    try:
        for n, (modulo, i, orig, mut, que) in enumerate(todos):
            lineas = respaldos[modulo].split("\n")
            lineas[i] = mut
            io.open(modulo + ".py", "w", encoding="utf-8", newline="\n").write("\n".join(lineas))

            try:
                sobrevivio = tests_pasan(modulo)
            except subprocess.TimeoutExpired:
                sobrevivio = False   # un cuelgue cuenta como detectado

            io.open(modulo + ".py", "w", encoding="utf-8", newline="\n").write(respaldos[modulo])

            if sobrevivio:
                sobrevivientes.append((modulo, i, orig, mut, que))
                sys.stdout.write("S")
            else:
                muertos += 1
                sys.stdout.write(".")
            sys.stdout.flush()
            if (n + 1) % 50 == 0:
                sys.stdout.write("  %d/%d\n" % (n + 1, len(todos)))
    finally:
        restaurar()

    total = len(todos)
    puntaje = int(round(100.0 * muertos / total)) if total else 0
    print("\n\n" + "=" * 64)
    print("  %d muertos   %d SOBREVIVIERON   puntaje: %d%%" % (muertos, len(sobrevivientes), puntaje))
    print("=" * 64)
    print('\n  "Muerto" = algun test se dio cuenta. Es lo bueno.')
    print('  "Sobrevivio" = se rompio el codigo y NINGUN test se entero.\n')

    if sobrevivientes:
        print("MUTANTES QUE SOBREVIVIERON (codigo que ningun test verifica):\n")
        for (modulo, i, orig, mut, que) in sobrevivientes:
            print("  %s.py:%d  [%s]" % (modulo, i + 1, que))
            print("    - %s" % orig.strip()[:100])
            print("    + %s\n" % mut.strip()[:100])
    return 0


if __name__ == "__main__":
    sys.exit(main())
