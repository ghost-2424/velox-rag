# Arquitectura Híbrida BM25 + Coseno TF-IDF

## Por qué búsqueda híbrida

Muchos buscadores simples usan solo coincidencias exactas de palabras, lo que falla cuando las consultas son largas o tienen diferente densidad de términos. VeloxRAG combina dos algoritmos complementarios sobre un índice invertido rápido:

1. **BM25 (Okapi BM25)**: pondera la rareza de cada término (IDF) con saturación de frecuencia (`k1 = 1.5`) y normalización por longitud del fragmento (`b = 0.75`). Es excelente para nombres propios, comandos y términos técnicos.
2. **Similitud Coseno TF-IDF**: representa la consulta y cada fragmento como vectores ponderados y mide el ángulo entre ellos, capturando la afinidad temática global.

## Tokenización bilingüe y plegado de acentos

El tokenizador Unicode normaliza tildes y eñes (`búsqueda` coincide con `busqueda`, `rápido` con `rapido`) y filtra palabras vacías (*stopwords*) tanto en español como en inglés, manteniendo términos clave como `ia` y `ai`.

## Rendimiento en milisegundos

Gracias al índice invertido en memoria, VeloxRAG solo evalúa los fragmentos que comparten al menos un término con la consulta. En colecciones típicas de cientos de documentos, las búsquedas responden en menos de 2 milisegundos.
