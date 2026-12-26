//! Motor local de búsqueda híbrida: **BM25 + Similitud Coseno TF-IDF**.
//!
//! Mantiene un índice invertido en memoria con cálculo exacto de IDF,
//! longitudes de documento y vectores TF-IDF normalizados para combinar
//! relevancia léxica (BM25) con similitud vectorial (coseno).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::Path;

use crate::chunker::{Chunk, Chunker, ChunkerConfig};
use crate::tokenizer::{normalize_text, Tokenizer};

/// Parámetros de puntuación híbrida del motor VeloxRAG.
#[derive(Debug, Clone)]
pub struct ScoringConfig {
    /// Parámetro de saturación de frecuencia de término en BM25 (por defecto `1.5`).
    pub bm25_k1: f64,
    /// Parámetro de normalización por longitud en BM25 (por defecto `0.75`).
    pub bm25_b: f64,
    /// Peso relativo de BM25 frente a la similitud coseno TF-IDF (0.0 ..= 1.0).
    pub bm25_weight: f64,
    /// Multiplicador extra si el término aparece en el título o encabezado.
    pub heading_boost: f64,
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            bm25_k1: 1.5,
            bm25_b: 0.75,
            bm25_weight: 0.62,
            heading_boost: 1.20,
        }
    }
}

/// Resultado individual de una búsqueda ordenada por relevancia.
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// Fragmento recuperado con sus metadatos.
    pub chunk: Chunk,
    /// Puntuación híbrida combinada (0.0 ..= 1.0 aprox.).
    pub score: f64,
    /// Porcentaje legible de relevancia (0 ..= 100).
    pub relevance_pct: u8,
    /// Puntuación BM25 bruta.
    pub bm25_score: f64,
    /// Similitud coseno TF-IDF (0.0 ..= 1.0).
    pub cosine_score: f64,
    /// Términos de la consulta que coincidieron en este fragmento.
    pub matched_terms: Vec<String>,
    /// Extracto corto con coincidencias resaltadas entre corchetes.
    pub snippet: String,
}

/// Estadísticas del índice en memoria.
#[derive(Debug, Clone, Default)]
pub struct IndexStats {
    pub document_count: usize,
    pub chunk_count: usize,
    pub unique_terms: usize,
    pub avg_chunk_tokens: f64,
}

#[derive(Debug, Clone)]
struct IndexedChunk {
    chunk: Chunk,
    term_freqs: HashMap<String, usize>,
    heading_terms: HashSet<String>,
    token_count: usize,
}

/// Índice híbrido local (BM25 + TF-IDF coseno) con cero dependencias externas.
#[derive(Debug, Clone)]
pub struct HybridIndex {
    tokenizer: Tokenizer,
    chunker: Chunker,
    scoring: ScoringConfig,
    chunks: Vec<IndexedChunk>,
    /// Índice invertido: término -> lista de índices de fragmento que lo contienen.
    postings: HashMap<String, Vec<usize>>,
    /// Frecuencia documental (número de fragmentos en los que aparece cada término).
    doc_freq: HashMap<String, usize>,
    /// Documentos únicos indexados.
    doc_ids: HashSet<String>,
    total_tokens: usize,
}

impl Default for HybridIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl HybridIndex {
    /// Crea un índice vacío con configuración estándar.
    pub fn new() -> Self {
        Self {
            tokenizer: Tokenizer::new(),
            chunker: Chunker::default(),
            scoring: ScoringConfig::default(),
            chunks: Vec::new(),
            postings: HashMap::new(),
            doc_freq: HashMap::new(),
            doc_ids: HashSet::new(),
            total_tokens: 0,
        }
    }

    /// Crea un índice con configuración personalizada de fragmentación y puntuación.
    pub fn with_config(chunker_config: ChunkerConfig, scoring: ScoringConfig) -> Self {
        Self {
            tokenizer: Tokenizer::new(),
            chunker: Chunker::new(chunker_config),
            scoring,
            chunks: Vec::new(),
            postings: HashMap::new(),
            doc_freq: HashMap::new(),
            doc_ids: HashSet::new(),
            total_tokens: 0,
        }
    }

    /// Indexa un documento en memoria (texto plano o Markdown) y devuelve cuántos fragmentos generó.
    pub fn add_document(&mut self, doc_id: &str, source_path: &str, content: &str) -> usize {
        let generated = self.chunker.chunk_document(doc_id, source_path, content);
        let count = generated.len();
        self.doc_ids.insert(doc_id.to_string());

        for chunk in generated {
            self.insert_chunk(chunk);
        }

        count
    }

    /// Indexa recursivamente todos los archivos `.md` y `.txt` de un directorio local.
    pub fn index_directory<P: AsRef<Path>>(&mut self, dir: P) -> io::Result<usize> {
        let mut files = Vec::new();
        Self::collect_supported_files(dir.as_ref(), &mut files)?;
        files.sort();

        let mut loaded = 0usize;
        for path in files {
            let content = fs::read_to_string(&path)?;
            let doc_id = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("documento.md")
                .to_string();
            let source_path = path.to_string_lossy().to_string();
            self.add_document(&doc_id, &source_path, &content);
            loaded += 1;
        }

        Ok(loaded)
    }

    /// Devuelve estadísticas actuales del índice.
    pub fn stats(&self) -> IndexStats {
        let chunk_count = self.chunks.len();
        let avg_chunk_tokens = if chunk_count == 0 {
            0.0
        } else {
            self.total_tokens as f64 / chunk_count as f64
        };

        IndexStats {
            document_count: self.doc_ids.len(),
            chunk_count,
            unique_terms: self.postings.len(),
            avg_chunk_tokens,
        }
    }

    /// Busca los `top_k` fragmentos más relevantes usando fusión híbrida BM25 + Coseno TF-IDF.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<SearchResult> {
        if self.chunks.is_empty() || top_k == 0 {
            return Vec::new();
        }

        let query_tokens = self.tokenizer.tokenize(query);
        if query_tokens.is_empty() {
            return Vec::new();
        }

        let mut query_tf: HashMap<String, usize> = HashMap::new();
        for tok in &query_tokens {
            *query_tf.entry(tok.clone()).or_insert(0) += 1;
        }

        let mut candidates: HashSet<usize> = HashSet::new();
        for term in query_tf.keys() {
            if let Some(list) = self.postings.get(term) {
                for &idx in list {
                    candidates.insert(idx);
                }
            }
        }

        if candidates.is_empty() {
            return Vec::new();
        }

        let total_chunks = self.chunks.len() as f64;
        let avgdl = (self.total_tokens as f64 / total_chunks).max(1.0);

        let mut query_vec: HashMap<String, f64> = HashMap::new();
        let mut query_norm_sq = 0.0f64;
        for (term, &tf) in &query_tf {
            let idf = self.idf_tfidf(term);
            let weight = (1.0 + (tf as f64).ln()) * idf;
            query_norm_sq += weight * weight;
            query_vec.insert(term.clone(), weight);
        }
        let query_norm = query_norm_sq.sqrt().max(1e-9);

        struct RawHit {
            idx: usize,
            bm25: f64,
            cosine: f64,
            heading_match: bool,
            matched_terms: Vec<String>,
        }

        let mut raw_hits: Vec<RawHit> = Vec::with_capacity(candidates.len());
        let mut max_bm25 = 0.0f64;

        for idx in candidates {
            let entry = &self.chunks[idx];
            let dl = entry.token_count.max(1) as f64;

            let mut bm25 = 0.0f64;
            let mut dot_product = 0.0f64;
            let mut matched_terms = Vec::new();
            let mut heading_match = false;

            for (term, &q_weight) in &query_vec {
                if let Some(&tf_raw) = entry.term_freqs.get(term) {
                    let tf = tf_raw as f64;
                    let idf_bm25 = self.idf_bm25(term);
                    let denom = tf
                        + self.scoring.bm25_k1
                            * (1.0 - self.scoring.bm25_b + self.scoring.bm25_b * (dl / avgdl));
                    bm25 += idf_bm25 * (tf * (self.scoring.bm25_k1 + 1.0)) / denom;

                    let doc_tf_weight = (1.0 + tf.ln()) * self.idf_tfidf(term);
                    dot_product += q_weight * doc_tf_weight;

                    if entry.heading_terms.contains(term) {
                        heading_match = true;
                    }
                    matched_terms.push(term.clone());
                }
            }

            let mut doc_norm_sq = 0.0f64;
            for (term, &tf_raw) in &entry.term_freqs {
                let w = (1.0 + (tf_raw as f64).ln()) * self.idf_tfidf(term);
                doc_norm_sq += w * w;
            }
            let doc_norm = doc_norm_sq.sqrt().max(1e-9);
            let cosine = (dot_product / (query_norm * doc_norm)).clamp(0.0, 1.0);

            if bm25 > max_bm25 {
                max_bm25 = bm25;
            }

            matched_terms.sort();
            raw_hits.push(RawHit {
                idx,
                bm25,
                cosine,
                heading_match,
                matched_terms,
            });
        }

        let bm25_denom = if max_bm25 > 0.0 { max_bm25 } else { 1.0 };
        let w_bm25 = self.scoring.bm25_weight.clamp(0.0, 1.0);
        let w_cos = 1.0 - w_bm25;

        let mut results: Vec<SearchResult> = raw_hits
            .into_iter()
            .map(|hit| {
                let norm_bm25 = (hit.bm25 / bm25_denom).clamp(0.0, 1.0);
                let mut combined = w_bm25 * norm_bm25 + w_cos * hit.cosine;
                if hit.heading_match {
                    combined = (combined * self.scoring.heading_boost).min(1.0);
                }
                let relevance_pct = (combined * 100.0).round().clamp(1.0, 99.0) as u8;
                let chunk = self.chunks[hit.idx].chunk.clone();
                let snippet = build_highlighted_snippet(&chunk.text, &hit.matched_terms, 210);

                SearchResult {
                    chunk,
                    score: combined,
                    relevance_pct,
                    bm25_score: hit.bm25,
                    cosine_score: hit.cosine,
                    matched_terms: hit.matched_terms,
                    snippet,
                }
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.chunk.id.cmp(&b.chunk.id))
        });

        results.truncate(top_k);
        results
    }

    fn insert_chunk(&mut self, chunk: Chunk) {
        let mut combined_text = String::new();
        combined_text.push_str(&chunk.doc_title);
        combined_text.push(' ');
        if let Some(ref h) = chunk.heading {
            combined_text.push_str(h);
            combined_text.push(' ');
        }
        combined_text.push_str(&chunk.text);

        let tokens = self.tokenizer.tokenize(&combined_text);
        let token_count = tokens.len();

        let mut heading_terms = HashSet::new();
        for tok in self.tokenizer.tokenize(&chunk.doc_title) {
            heading_terms.insert(tok);
        }
        if let Some(ref h) = chunk.heading {
            for tok in self.tokenizer.tokenize(h) {
                heading_terms.insert(tok);
            }
        }

        let mut term_freqs: HashMap<String, usize> = HashMap::new();
        for tok in tokens {
            *term_freqs.entry(tok).or_insert(0) += 1;
        }

        let chunk_idx = self.chunks.len();
        for term in term_freqs.keys() {
            self.postings.entry(term.clone()).or_default().push(chunk_idx);
            *self.doc_freq.entry(term.clone()).or_insert(0) += 1;
        }

        self.total_tokens += token_count;
        self.chunks.push(IndexedChunk {
            chunk,
            term_freqs,
            heading_terms,
            token_count,
        });
    }

    fn idf_bm25(&self, term: &str) -> f64 {
        let n = self.chunks.len() as f64;
        let df = *self.doc_freq.get(term).unwrap_or(&0) as f64;
        ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.0)
    }

    fn idf_tfidf(&self, term: &str) -> f64 {
        let n = self.chunks.len() as f64;
        let df = *self.doc_freq.get(term).unwrap_or(&0) as f64;
        ((1.0 + n) / (1.0 + df)).ln() + 1.0
    }

    fn collect_supported_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) -> io::Result<()> {
        if !dir.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("No se encontró el directorio: {}", dir.display()),
            ));
        }

        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                Self::collect_supported_files(&path, out)?;
            } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let lower = ext.to_lowercase();
                if matches!(lower.as_str(), "md" | "markdown" | "txt") {
                    out.push(path);
                }
            }
        }
        Ok(())
    }
}

/// Construye un extracto legible resaltando entre `[...]` los términos encontrados.
pub fn build_highlighted_snippet(text: &str, matched_terms: &[String], max_chars: usize) -> String {
    let clean = text.replace('\n', " ");
    let words: Vec<&str> = clean.split_whitespace().collect();
    if words.is_empty() {
        return String::new();
    }

    let term_set: HashSet<&str> = matched_terms.iter().map(|s| s.as_str()).collect();

    let first_match = words
        .iter()
        .position(|w| {
            let norm: String = normalize_text(w)
                .chars()
                .filter(|c| c.is_alphanumeric())
                .collect();
            term_set.contains(norm.as_str())
        })
        .unwrap_or(0);

    let start = first_match.saturating_sub(8);
    let mut out = String::new();
    if start > 0 {
        out.push_str("...");
    }

    for &word in &words[start..] {
        let norm: String = normalize_text(word)
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect();
        let piece = if term_set.contains(norm.as_str()) {
            format!("[{}]", word)
        } else {
            word.to_string()
        };

        if out.len() + piece.len() + 1 > max_chars {
            out.push_str("...");
            break;
        }
        if !out.is_empty() && !out.ends_with("...") {
            out.push(' ');
        }
        out.push_str(&piece);
    }

    out
}
