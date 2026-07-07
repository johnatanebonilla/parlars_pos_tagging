# Diagnóstico: tratamiento de MWT/MWE en la conversión EAF → CoNLL-U

## Resumen

El pipeline original (`conversion_scripts/parlars_eaf_to_conllu.py`) documenta
que, en una locución (MWE) reconocida por Apertium, "la primera palabra
hereda la etiqueta global y el resto queda en `X`". Eso es cierto para el
caso simple, pero **no es lo que ocurre siempre**: cuando la locución va
seguida de una contracción dentro de la misma celda ELAN (ej. `a prop del`),
el script no solo pierde información (`X`) sino que **asigna la etiqueta
equivocada a la palabra equivocada**, de forma silenciosa.

Este documento explica la causa raíz con evidencia del propio corpus, y cómo
`parlars_eaf_to_conllu_full.py` (en esta carpeta) lo soluciona.

## 1. Por qué el `X` "simple" no es un bug

Para una celda ELAN como `hi ha`, la fuente (`linginfo`) trae **una sola**
etiqueta Apertium para toda la locución:

```
tokenitzada -> 'hi ha'
lemmatitzada -> 'haver-hi'
linginfo -> '<vblex><pri><p3><sg>'
```

Apertium no tageó "hi" y "ha" por separado: reconoció "hi ha" como una única
unidad léxica y solo emitió un bloque de etiqueta. El pipeline no tiene de
dónde sacar la categoría de "ha" — asignarle `X` es honesto, no un error.
Este es el patrón dominante: **399 de 409** celdas multi-palabra del corpus
(97 %) siguen este comportamiento benigno, documentado en
`conversion_results/conversion_logic.md` §4.2.

## 2. El bug real: desalineación cuando se mezcla MWE + contracción

El script camina palabra a palabra (`ssw`) dentro de la celda y por cada
componente que genera (incluidos los de una contracción como `del` → `de` +
`el`) **consume un bloque más de la lista `linginfo.split(' ')`**, asumiendo
que hay un bloque por componente. Esa asunción es correcta cuando la celda
es una sola palabra (ver `del` aislado, más abajo) pero **falla en cuanto
Apertium agrupa varias palabras de superficie bajo un único bloque**, que es
exactamente lo que define a una locución.

### Caso de control: `del` aislado (funciona bien)

```
tokenitzada -> 'del'
lemmatitzada -> 'de el'
linginfo -> '<pr> <det><def><m><sg>'
```

Aquí Apertium ya pre-descompuso la contracción en 2 bloques dentro de la
misma celda (uno para "de", otro para "el"), así que 1 ssw → 2 componentes →
2 bloques disponibles. Coincide, y el resultado es correcto:
`13 de ADP` / `14 el DET` (ver `conversion_results/Pedreguer_homes_ATL.conllu`
líneas 302-303).

### Caso real que falla: `a prop del`

Celda ELAN real del corpus (id `a915`, sent_id 75):

```
tokenitzada -> 'a prop del'
lemmatitzada -> 'a prop de el'      (4 lemas)
linginfo -> '<pr> <det><def><m><sg>' (SOLO 2 bloques)
```

Apertium reconoció "a prop de" como **una** locución preposicional (bloque
`<pr>`) y "el" como el artículo de la contracción (bloque `<det>...>`) — 2
bloques en total para lo que acabará siendo 4 palabras UD (`a`, `prop`,
`de`, `el`). El script, al no saberlo, consume así:

| ssw   | componente | bloque consumido      | resultado          |
|-------|-----------|------------------------|---------------------|
| `a`   | a          | bloque 0 `<pr>`         | **a = ADP** (correcto, por casualidad) |
| `prop`| prop       | bloque 1 `<det>...>`    | **prop = DET** ⚠️ incorrecto (ese bloque era de "el") |
| `del` | de         | (sin bloques) → `_`     | de = X |
| `del` | el         | (sin bloques) → `_`     | el = X |

Esto se reproduce tal cual en el Gold Standard actual
(`conversion_results/Pedreguer_homes_ATL.conllu`, sent_id 75):

```
10  a      a    ADP  <pr>
11  prop   prop DET  <det><def><m><sg>   Definite=Def|Gender=Masc|Number=Sing|PronType=Art   <- ERROR
12-13 del
12  de     de   X    _
13  el     el   X    _
```

`prop` (que significa "cerca") queda marcado como determinante con género y
número — un dato **incorrecto**, no simplemente ausente. Y la etiqueta que
realmente pertenecía a "el" se pierde.

## 3. Alcance medido en el corpus

- Tokens con `UPOS=X` en el Gold Standard actual: **600 / 13 261 (4,5 %)**.
- De las 409 celdas ELAN multi-palabra del corpus, se detectaron **9** en las
  que aparece una palabra de contracción (`al`, `del`, `pel`...) dentro de
  una celda multi-palabra. De ellas, solo **`a prop del`** produce el patrón
  de "etiqueta robada" descrito arriba (las otras 8, p.ej. `al costat`,
  `al mig`, `al dia`, son celdas de solo 2 ssws donde la contracción es la
  *última* palabra, así que el patrón degenera al caso benigno del §1).
- Impacto en la evaluación: cualquier modelo NLP que **acierte** la
  categoría real de una de estas ~600 palabras cuenta como "fallo" frente al
  Gold Standard, porque el gold dice `X` (o, en el caso de `prop`, dice
  directamente algo erróneo). Esto sesga las métricas de todos los modelos
  comparados en `evaluation_results/evaluation_report.md`.

## 4. La corrección aplicada en `parlars_eaf_to_conllu_full.py`

1. **Fix del bug de desalineación** (aplica siempre, con o sin diccionario):
   en una celda multi-palabra, **solo la primera palabra** consume el bloque
   `linginfo` disponible. Ninguna palabra puede "robarle" el bloque a otra.
   Si no hay diccionario que lo resuelva, el resto de palabras queda en `X`
   de forma transparente — nunca con un dato inventado o desplazado.
   Con este fix, `prop` pasa a `X` (correcto: dato ausente) en vez de `DET`
   (incorrecto: dato falso).

2. **Diccionario MWE** (`mwe_dictionary.py` + `mwe_report_checked.csv`):
   para las locuciones que SÍ están en la lista revisada manualmente, se usa
   la categoría y el lema reales de cada palabra — incluida la
   descomposición de contracciones internas — en vez de dejarlas en `X`.
   Ver `README.md` de esta carpeta para el detalle del formato y la
   alineación.

Resultado sobre el mismo corpus: los tokens `X` bajan de 600 a **304**
(-49 %), y la asignación de etiquetas incorrectas por desalineación
(`prop`→DET y casos equivalentes) desaparece.
