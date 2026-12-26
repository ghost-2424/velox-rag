# VeloxRAG

[![CI](https://github.com/ghost-2424/velox-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ghost-2424/velox-rag/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F766E.svg)](LICENSE)
[![Rust: 100% std](https://img.shields.io/badge/Rust-0%20dependencias-1D1D1F.svg)](Cargo.toml)
[![Web Interactiva](https://img.shields.io/badge/Demo%20en%20vivo-GitHub%20Pages-0071E3.svg)](https://ghost-2424.github.io/velox-rag/)

**Motor local de búsqueda semántica híbrida y RAG escrito en Rust puro, con cero dependencias externas.**

Indexa tus archivos Markdown y texto plano en tu propia máquina, recupera los fragmentos más relevantes en milisegundos con **BM25 + Similitud Coseno TF-IDF**, y genera prompts RAG citados listos para cualquier LLM (Ollama, llama.cpp o modelos en la nube).

- **Web interactiva con buscador en vivo**: https://ghost-2424.github.io/velox-rag/
- **Repositorio**: https://github.com/ghost-2424/velox-rag

---

## ¿Por qué VeloxRAG?

- **100% local y privado**: tus documentos nunca salen de tu computadora; no necesitas claves API ni conexión a internet.
- **Cero dependencias en Rust**: solo usa la biblioteca estándar (`std`), compila en segundos en un binario nativo ligero.
- **Búsqueda híbrida real**: combina **BM25** (precisión léxica con saturación de frecuencia) + **Similitud Coseno TF-IDF** (afinidad vectorial) + impulso de encabezados Markdown.
- **Fragmentación inteligente (*chunking*)**: respeta títulos, párrafos y oraciones con solapamiento configurable para no cortar el contexto.
- **Bilingüe (español / inglés)**: plegado Unicode de acentos (`búsqueda` = `busqueda`) y filtrado de *stopwords* en ambos idiomas.
- **Contexto RAG listo para copiar**: genera prompts fundamentados con citas exactas `[archivo.md#c1]`.

---

## Arquitectura

```text
Documentos (.md / .txt)
        │
        ▼
  src/chunker.rs     ──► Divide por encabezados, párrafos y oraciones con overlap
        │
        ▼
  src/tokenizer.rs   ──► Normaliza Unicode, pliega acentos y filtra stopwords ES/EN
        │
        ▼
  src/index.rs       ──► Índice invertido + puntuación híbrida (BM25 + Coseno TF-IDF)
        │
        ▼
  src/rag.rs         ──► Construye prompt RAG citado listo para cualquier LLM
```

---

## Inicio rápido

### 1. Clona el repositorio

```bash
git clone https://github.com/ghost-2424/velox-rag.git
cd velox-rag
```

### 2. Compila y ejecuta las pruebas

```bash
cargo test
cargo build --release
```

### 3. Prueba el motor al instante

```bash
# Demo rápida con la base de conocimiento incluida
./target/release/velox-rag demo

# Buscar en cualquier carpeta de archivos .md o .txt
./target/release/velox-rag search examples/docs "¿Cómo funciona la privacidad local?"

# Generar un prompt RAG listo para pegar en tu LLM
./target/release/velox-rag context examples/docs "búsqueda híbrida BM25" --top-k 3
```

---

## Uso como biblioteca en Rust

```rust
use velox_rag::{build_rag_prompt, HybridIndex, RagPromptOptions};

fn main() {
    let mut index = HybridIndex::new();
    index.index_directory("examples/docs").unwrap();

    let hits = index.search("¿Qué es un chunk?", 3);
    for hit in &hits {
        println!("[{}] {}% — {}", hit.chunk.id, hit.relevance_pct, hit.snippet);
    }

    let rag = build_rag_prompt("¿Qué es un chunk?", &hits, &RagPromptOptions::default());
    println!("\n{}", rag.prompt);
}
```

---

## Ventajas frente a pipelines pesados

| Característica | VeloxRAG | Pipelines RAG típicos |
| :--- | :--- | :--- |
| Dependencias externas | **0 crates** | Cientos de paquetes |
| Privacidad | **100% offline / local** | Claves API y servicios externos |
| Latencia en colecciones locales | **< 2 ms** | 150 ms – 1.5 s |
| Instalación | `cargo build --release` | Docker + DB vectorial + SDKs |

---

## Licencia

Publicado bajo la licencia [MIT](LICENSE) · Copyright (c) 2026 VeloxRAG Contributors.
