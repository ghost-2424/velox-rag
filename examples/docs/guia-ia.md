# Guía práctica de RAG e Inteligencia Artificial Local

## ¿Qué es RAG?

RAG (*Retrieval-Augmented Generation*) es una técnica que conecta tus documentos reales con un modelo de lenguaje (LLM). En lugar de depender solo de la memoria del modelo, el motor busca primero los fragmentos más relevantes de tu base de conocimiento y los entrega como contexto verificado.

Esto reduce drásticamente las alucinaciones, permite actualizar la información sin reentrenar modelos y ofrece citas verificables de cada respuesta.

## ¿Qué es un chunk?

Un *chunk* (fragmento) es un bloque pequeño y coherente de un documento largo, normalmente entre 300 y 600 caracteres. Dividir los archivos en chunks por párrafos y encabezados Markdown mejora la precisión porque el motor recupera exactamente la sección que responde a tu pregunta, no un archivo entero de diez páginas.

Además, VeloxRAG aplica solapamiento (*overlap*) entre fragmentos consecutivos para que ninguna idea importante quede cortada a la mitad.

## Integración con cualquier LLM

Una vez recuperados los mejores fragmentos, VeloxRAG construye un prompt estructurado con citas exactas como `[guia-ia.md#c2]`. Puedes pegarlo directamente en modelos locales como Ollama, llama.cpp o LM Studio, o enviarlo a tu proveedor favorito en la nube.
