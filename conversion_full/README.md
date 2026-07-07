# conversion_full

Versión extendida del pipeline de conversión EAF → CoNLL-U que:

1. **Corrige** un bug de desalineación de etiquetas en locuciones (MWE) que
   contienen una contracción interna (ej. `a prop del`), que hacía que se
   asignaran etiquetas incorrectas a la palabra equivocada. Ver
   [`diagnosis_mwe_bug.md`](diagnosis_mwe_bug.md) para el diagnóstico
   completo con evidencia del corpus.
2. **Integra** `../mwe_report_checked.csv` (lista de locuciones catalanas
   con categoría y lema revisados manualmente para cada palabra) como
   diccionario de consulta, para rellenar la categoría (`UPOS`) y el lema de
   las palabras internas de las locuciones que antes quedaban en `X`.

No modifica nada de `conversion_scripts/` ni de `conversion_results/`
(los resultados originales siguen intactos); todo el código y los
resultados nuevos viven aquí.

## Archivos

- `mwe_dictionary.py` — parsea `mwe_report_checked.csv` a un diccionario
  `{locución en minúsculas: [(forma, UPOS, lema), ...]}`, y alinea esos
  segmentos con las palabras de superficie reales del corpus (incluida la
  descomposición de contracciones como `al` → `a` + `el`). Nunca adivina:
  si la alineación no es segura, la locución se descarta y se reporta.
- `parlars_eaf_to_conllu_full.py` — conversor EAF → CoNLL-U con el fix y el
  diccionario integrados.
- `diagnosis_mwe_bug.md` — diagnóstico técnico del bug original.
- `results/` — salida generada (no versionar si el repo usa git LFS /
  tamaño grande; se regenera con el comando de abajo).

## Uso

```bash
cd conversion_full
python3 parlars_eaf_to_conllu_full.py "../data/Pedreguer homes_ATL.EAF"
```

Por defecto:
- usa `../mwe_report_checked.csv` como diccionario (`--mwe-dict` para otra ruta),
- escribe en `./results/` (`--out` para otra ruta),
- acepta también una carpeta con varios `.eaf` (batch, igual que el script original).

Cada ejecución genera, además de los `.conllu` (versión base y `_clean`):

- `dict_applied_report.csv` — locuciones que SÍ se resolvieron con el
  diccionario, y cuántas veces aparecen.
- `unmatched_mwes_report.csv` — locuciones del corpus que NO están en el
  diccionario (candidatas a añadir en el futuro).
- `alignment_failures_report.csv` — locuciones que SÍ están en el
  diccionario pero cuya alineación con el texto no pudo resolverse con
  confianza (normalmente por una fila mal formada en el CSV origen).
- `dict_load_issues.csv` — filas de `mwe_report_checked.csv` descartadas al
  cargar el diccionario (formato inválido o clave duplicada; en ese caso se
  queda con la primera aparición).

## Cómo se distingue un token resuelto por diccionario

Los tokens cuya categoría/lema provienen del diccionario (y no directamente
de Apertium) llevan `Source=MWEDict` en la columna `MISC`, para poder
auditarlos o excluirlos si hace falta:

```conllu
2-3	al	_	_	_	_	_	_	_	_
2	a	a	ADP	<adv>	_	_	_	_	Source=MWEDict
3	el	el	DET	_	_	_	_	_	Source=MWEDict
4	costat	costat	NOUN	_	_	_	_	_	Source=MWEDict
```

(La columna `XPOS` conserva, solo en la primera palabra del grupo, la
etiqueta Apertium global original de la locución, a efectos de trazabilidad;
el resto queda en `_` porque no hay una etiqueta Apertium propia para esa
palabra.)

## Resultado sobre `Pedreguer homes_ATL.EAF`

| | Original | conversion_full |
|---|---|---|
| Tokens con `UPOS=X` | 600 / 13 261 (4,5 %) | 304 / 13 277 (2,3 %) |
| Locuciones con etiqueta mal asignada por desalineación | ≥1 conocida (`a prop del`) | 0 |
| Locuciones resueltas con datos reales gracias al diccionario | 0 | 86 tipos (580 apariciones) |
| Locuciones del corpus aún sin cobertura en el diccionario | — | 67 tipos (234 apariciones), ver `unmatched_mwes_report.csv` |

El diccionario (`mwe_report_checked.csv`, 403 entradas únicas utilizables)
cubre una parte pero no la totalidad de las locuciones que aparecen en este
corpus concreto; las 67 que quedan sin cobertura son buenas candidatas para
ampliar la lista revisada manualmente.
