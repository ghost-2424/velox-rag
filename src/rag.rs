//! Generador de prompts de contexto RAG (*Retrieval-Augmented Generation*).
//!
//! Toma los fragmentos recuperados por `HybridIndex` y arma un prompt limpio,
//! verificable y con citas exactas (`[doc#cN]`), listo para enviarse a cualquier
//! modelo de lenguaje local (Ollama, llama.cpp) o en la nube.

use crate::index::SearchResult;

/// Idioma de las instrucciones del prompt RAG generado.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptLanguage {
    Spanish,
    English,
}

/// Configuración para generar el contexto RAG.
#[derive(Debug, Clone)]
pub struct RagPromptOptions {
    pub language: PromptLanguage,
    pub max_context_chars: usize,
    pub include_scores: bool,
}

impl Default for RagPromptOptions {
    fn default() -> Self {
        Self {
            language: PromptLanguage::Spanish,
            max_context_chars: 3200,
            include_scores: true,
        }
    }
}

/// Resultado estructurado del generador RAG.
#[derive(Debug, Clone)]
pub struct RagContext {
    pub query: String,
    pub citations: Vec<String>,
    pub prompt: String,
}

/// Construye un prompt RAG fundamentado exclusivamente en los fragmentos recuperados.
pub fn build_rag_prompt(
    query: &str,
    results: &[SearchResult],
    options: &RagPromptOptions,
) -> RagContext {
    let mut citations = Vec::new();
    let mut context_blocks = String::new();
    let mut used_chars = 0usize;

    for (idx, hit) in results.iter().enumerate() {
        let heading_part = hit
            .chunk
            .heading
            .as_deref()
            .map(|h| format!(" — {}", h))
            .unwrap_or_default();

        let score_part = if options.include_scores {
            format!(" | relevancia: {}%", hit.relevance_pct)
        } else {
            String::new()
        };

        let block = format!(
            "[Fuente {}: {} ({}{}{})]\n{}\n\n",
            idx + 1,
            hit.chunk.id,
            hit.chunk.doc_title,
            heading_part,
            score_part,
            hit.chunk.text.trim()
        );

        if used_chars + block.len() > options.max_context_chars && !citations.is_empty() {
            break;
        }

        used_chars += block.len();
        citations.push(hit.chunk.id.clone());
        context_blocks.push_str(&block);
    }

    let prompt = match options.language {
        PromptLanguage::Spanish => {
            if citations.is_empty() {
                format!(
                    "### Instrucciones del sistema\n                     Eres un asistente técnico preciso. No se encontraron fragmentos relevantes en la base local para esta consulta.                      Indica claramente al usuario que no hay evidencia suficiente en los documentos indexados.\n\n                     ### Pregunta del usuario\n{}",
                    query.trim()
                )
            } else {
                format!(
                    "### Instrucciones del sistema\n                     Responde de forma clara y directa usando ÚNICAMENTE la información del contexto recuperado.                      Cita siempre el identificador exacto de la fuente entre corchetes (por ejemplo: [{}]).                      Si algún dato no aparece en el contexto, dilo explícitamente sin inventar.\n\n                     ### Contexto recuperado ({} fragmentos)\n                     {}### Pregunta del usuario\n{}",
                    citations[0],
                    citations.len(),
                    context_blocks,
                    query.trim()
                )
            }
        }
        PromptLanguage::English => {
            if citations.is_empty() {
                format!(
                    "### System Instructions\n                     You are a grounded assistant. No relevant local document chunks were found for this query.                      State clearly that the indexed knowledge base does not contain enough evidence.\n\n                     ### User Question\n{}",
                    query.trim()
                )
            } else {
                format!(
                    "### System Instructions\n                     Answer clearly using ONLY the retrieved context below.                      Always cite the exact chunk ID in brackets (for example: [{}]).                      If the answer is not present in the context, state that explicitly.\n\n                     ### Retrieved Context ({} chunks)\n                     {}### User Question\n{}",
                    citations[0],
                    citations.len(),
                    context_blocks,
                    query.trim()
                )
            }
        }
    };

    RagContext {
        query: query.to_string(),
        citations,
        prompt,
    }
}
