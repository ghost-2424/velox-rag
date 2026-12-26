//! # VeloxRAG
//!
//! Motor local de búsqueda semántica híbrida (**BM25 + TF-IDF coseno**) y
//! generación de contexto **RAG** escrito en Rust puro, con **cero dependencias externas**.
//!
//! ## Ejemplo rápido
//!
//! ```rust
//! use velox_rag::{HybridIndex, RagPromptOptions, build_rag_prompt};
//!
//! let mut index = HybridIndex::new();
//! index.add_document(
//!     "privacidad.md",
//!     "examples/docs/privacidad.md",
//!     "# Privacidad Local\n\nVeloxRAG procesa todos tus documentos en tu propia máquina sin claves API.",
//! );
//!
//! let hits = index.search("¿Cómo funciona la privacidad local?", 3);
//! assert!(!hits.is_empty());
//!
//! let rag = build_rag_prompt("¿Cómo funciona la privacidad local?", &hits, &RagPromptOptions::default());
//! assert!(rag.prompt.contains("privacidad.md#c1"));
//! ```

pub mod chunker;
pub mod index;
pub mod rag;
pub mod tokenizer;

pub use chunker::{Chunk, Chunker, ChunkerConfig};
pub use index::{build_highlighted_snippet, HybridIndex, IndexStats, ScoringConfig, SearchResult};
pub use rag::{build_rag_prompt, PromptLanguage, RagContext, RagPromptOptions};
pub use tokenizer::{fold_char, normalize_text, Tokenizer};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn tokenizer_folds_accents_and_filters_stopwords() {
        let tok = Tokenizer::new();
        let tokens = tok.tokenize("¿Cómo funciona la búsqueda semántica rápida en Rust?");
        assert!(tokens.contains(&"funciona".to_string()));
        assert!(tokens.contains(&"busqueda".to_string()));
        assert!(tokens.contains(&"semantica".to_string()));
        assert!(tokens.contains(&"rapida".to_string()));
        assert!(tokens.contains(&"rust".to_string()));
        assert!(!tokens.contains(&"la".to_string()));
        assert!(!tokens.contains(&"en".to_string()));
        assert!(!tokens.contains(&"como".to_string()));
    }

    #[test]
    fn tokenizer_handles_english_and_unique_order() {
        let tok = Tokenizer::new();
        let unique = tok.tokenize_unique("Local RAG search, local vector search!");
        assert_eq!(unique, vec!["local", "rag", "search", "vector"]);
    }

    #[test]
    fn chunker_preserves_markdown_headings_and_splits_large_text() {
        let config = ChunkerConfig {
            max_chars: 180,
            overlap_chars: 35,
            min_chars: 20,
        };
        let chunker = Chunker::new(config);
        let md = "# Guía de VeloxRAG\n\n                  ## Fragmentación\n\n                  Los documentos largos se dividen en fragmentos pequeños llamados chunks.                   Cada chunk mantiene su encabezado Markdown y comparte un solapamiento con el siguiente.                   Así el motor nunca corta una idea importante justo a la mitad del párrafo.\n\n                  ## Privacidad\n\n                  Todo corre localmente sin enviar nada a servidores externos.";

        let chunks = chunker.chunk_document("guia.md", "guia.md", md);
        assert!(chunks.len() >= 2);
        assert_eq!(chunks[0].doc_title, "Guía de VeloxRAG");
        assert_eq!(chunks[0].heading.as_deref(), Some("Fragmentación"));
        assert_eq!(chunks.last().unwrap().heading.as_deref(), Some("Privacidad"));
    }

    #[test]
    fn hybrid_index_ranks_most_relevant_document_first() {
        let mut index = HybridIndex::new();
        index.add_document(
            "privacidad.md",
            "privacidad.md",
            "# Privacidad Local\n\nVeloxRAG funciona 100% local sin nube, sin claves API y sin telemetría.",
        );
        index.add_document(
            "bm25.md",
            "bm25.md",
            "# Motor Híbrido BM25\n\nCombina BM25 léxico con similitud coseno TF-IDF para máxima precisión en consultas cortas.",
        );
        index.add_document(
            "sapphire.md",
            "sapphire.md",
            "# Lenguaje Sapphire\n\nSapphire es un lenguaje amigable para principiantes con diagnósticos claros en español.",
        );

        let hits = index.search("privacidad sin claves API", 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].chunk.doc_id, "privacidad.md");
        assert!(hits[0].score > 0.4);
        assert!(hits[0].snippet.contains("[privacidad]") || hits[0].snippet.contains("[claves]"));

        let bm25_hits = index.search("búsqueda híbrida BM25 coseno", 3);
        assert!(!bm25_hits.is_empty());
        assert_eq!(bm25_hits[0].chunk.doc_id, "bm25.md");
    }

    #[test]
    fn hybrid_index_returns_empty_for_unknown_query() {
        let mut index = HybridIndex::new();
        index.add_document("doc.md", "doc.md", "# Prueba\n\nTexto sobre motores en Rust.");
        let hits = index.search("astrofisica cuantica marciana", 5);
        assert!(hits.is_empty());
    }

    #[test]
    fn rag_prompt_builder_cites_sources_in_spanish_and_english() {
        let mut index = HybridIndex::new();
        index.add_document(
            "arquitectura.md",
            "arquitectura.md",
            "# Arquitectura VeloxRAG\n\nEl índice invertido reduce la latencia a milisegundos.",
        );
        let hits = index.search("latencia índice invertido", 2);
        assert_eq!(hits.len(), 1);

        let es = build_rag_prompt("¿Por qué es rápido?", &hits, &RagPromptOptions::default());
        assert_eq!(es.citations, vec!["arquitectura.md#c1"]);
        assert!(es.prompt.contains("arquitectura.md#c1"));
        assert!(es.prompt.contains("Contexto recuperado"));

        let en = build_rag_prompt(
            "Why is it fast?",
            &hits,
            &RagPromptOptions {
                language: PromptLanguage::English,
                ..Default::default()
            },
        );
        assert!(en.prompt.contains("Retrieved Context"));
        assert!(en.prompt.contains("arquitectura.md#c1"));
    }

    #[test]
    fn rag_prompt_handles_empty_results_gracefully() {
        let ctx = build_rag_prompt("¿Qué tiempo hace?", &[], &RagPromptOptions::default());
        assert!(ctx.citations.is_empty());
        assert!(ctx.prompt.contains("No se encontraron fragmentos relevantes"));
    }

    #[test]
    fn integration_indexes_examples_docs_directory() {
        let examples_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/docs");
        let mut index = HybridIndex::new();
        let loaded = index
            .index_directory(&examples_dir)
            .expect("debe cargar examples/docs");
        assert_eq!(loaded, 4);

        let stats = index.stats();
        assert_eq!(stats.document_count, 4);
        assert!(stats.chunk_count >= 8);
        assert!(stats.unique_terms >= 100);

        let hits = index.search("¿Cómo funciona la privacidad local?", 3);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].chunk.doc_id, "privacidad.md");
    }
}
