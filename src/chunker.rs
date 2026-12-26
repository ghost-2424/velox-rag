//! Fragmentador inteligente (*chunker*) para documentos de texto y Markdown.
//!
//! Divide documentos largos en fragmentos coherentes por párrafos y oraciones,
//! preservando el encabezado Markdown activo y aplicando solapamiento (*overlap*)
//! para no perder contexto entre límites.

/// Configuración del fragmentador de documentos.
#[derive(Debug, Clone)]
pub struct ChunkerConfig {
    /// Tamaño objetivo máximo por fragmento en caracteres.
    pub max_chars: usize,
    /// Caracteres de solapamiento entre fragmentos consecutivos del mismo bloque.
    pub overlap_chars: usize,
    /// Longitud mínima para evitar fragmentos vacíos o triviales.
    pub min_chars: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            max_chars: 480,
            overlap_chars: 90,
            min_chars: 40,
        }
    }
}

/// Representa un fragmento indexable de un documento con sus metadatos.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    /// Identificador único del fragmento (ej. `guia-ia.md#c1`).
    pub id: String,
    /// Identificador del documento origen.
    pub doc_id: String,
    /// Título legible del documento.
    pub doc_title: String,
    /// Ruta o nombre de archivo de origen.
    pub source_path: String,
    /// Encabezado Markdown más cercano (si existe).
    pub heading: Option<String>,
    /// Índice secuencial del fragmento dentro del documento (empezando en 0).
    pub chunk_index: usize,
    /// Contenido textual del fragmento.
    pub text: String,
}

/// Fragmentador de texto y Markdown.
#[derive(Debug, Clone)]
pub struct Chunker {
    config: ChunkerConfig,
}

impl Default for Chunker {
    fn default() -> Self {
        Self::new(ChunkerConfig::default())
    }
}

impl Chunker {
    /// Crea un nuevo fragmentador con la configuración indicada.
    pub fn new(config: ChunkerConfig) -> Self {
        Self { config }
    }

    /// Extrae el título de un documento Markdown (primer `# Título`) o usa un respaldo.
    pub fn extract_title(content: &str, fallback: &str) -> String {
        for line in content.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("# ") {
                let title = rest.trim();
                if !title.is_empty() {
                    return title.to_string();
                }
            }
        }
        fallback.to_string()
    }

    /// Divide un documento completo en fragmentos listos para indexar.
    pub fn chunk_document(
        &self,
        doc_id: &str,
        source_path: &str,
        content: &str,
    ) -> Vec<Chunk> {
        let doc_title = Self::extract_title(content, doc_id);
        let sections = Self::split_markdown_sections(content);

        let mut chunks = Vec::new();
        let mut chunk_index = 0usize;

        for (heading, body) in sections {
            let paragraphs = Self::split_paragraphs(&body);
            let mut buffer = String::new();

            for para in paragraphs {
                if para.len() > self.config.max_chars {
                    if !buffer.trim().is_empty() {
                        chunks.push(self.build_chunk(
                            doc_id,
                            &doc_title,
                            source_path,
                            heading.clone(),
                            chunk_index,
                            buffer.trim(),
                        ));
                        chunk_index += 1;
                        buffer.clear();
                    }

                    let sentence_parts = self.split_long_paragraph(&para);
                    for part in sentence_parts {
                        chunks.push(self.build_chunk(
                            doc_id,
                            &doc_title,
                            source_path,
                            heading.clone(),
                            chunk_index,
                            part.trim(),
                        ));
                        chunk_index += 1;
                    }
                    continue;
                }

                let candidate_len = if buffer.is_empty() {
                    para.len()
                } else {
                    buffer.len() + 2 + para.len()
                };

                if candidate_len <= self.config.max_chars {
                    if !buffer.is_empty() {
                        buffer.push_str("\n\n");
                    }
                    buffer.push_str(&para);
                } else {
                    if !buffer.trim().is_empty() {
                        chunks.push(self.build_chunk(
                            doc_id,
                            &doc_title,
                            source_path,
                            heading.clone(),
                            chunk_index,
                            buffer.trim(),
                        ));
                        chunk_index += 1;
                    }
                    let tail = Self::overlap_tail(&buffer, self.config.overlap_chars);
                    buffer.clear();
                    if !tail.is_empty() && tail.len() + 1 + para.len() <= self.config.max_chars {
                        buffer.push_str(&tail);
                        buffer.push(' ');
                    }
                    buffer.push_str(&para);
                }
            }

            if !buffer.trim().is_empty() {
                if buffer.trim().len() < self.config.min_chars {
                    if let Some(prev) = chunks.last_mut() {
                        if prev.doc_id == doc_id && prev.heading == heading {
                            prev.text.push_str("\n\n");
                            prev.text.push_str(buffer.trim());
                            continue;
                        }
                    }
                }
                chunks.push(self.build_chunk(
                    doc_id,
                    &doc_title,
                    source_path,
                    heading.clone(),
                    chunk_index,
                    buffer.trim(),
                ));
                chunk_index += 1;
            }
        }

        if chunks.is_empty() && !content.trim().is_empty() {
            chunks.push(self.build_chunk(
                doc_id,
                &doc_title,
                source_path,
                None,
                0,
                content.trim(),
            ));
        }

        chunks
    }

    fn build_chunk(
        &self,
        doc_id: &str,
        doc_title: &str,
        source_path: &str,
        heading: Option<String>,
        chunk_index: usize,
        text: &str,
    ) -> Chunk {
        Chunk {
            id: format!("{}#c{}", doc_id, chunk_index + 1),
            doc_id: doc_id.to_string(),
            doc_title: doc_title.to_string(),
            source_path: source_path.to_string(),
            heading,
            chunk_index,
            text: text.to_string(),
        }
    }

    fn split_markdown_sections(content: &str) -> Vec<(Option<String>, String)> {
        let mut sections: Vec<(Option<String>, String)> = Vec::new();
        let mut current_heading: Option<String> = None;
        let mut current_body = String::new();

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('#') {
                let hashes = trimmed.chars().take_while(|c| *c == '#').count();
                let rest = trimmed[hashes..].trim();
                if (1..=4).contains(&hashes) && !rest.is_empty() {
                    if !current_body.trim().is_empty() {
                        sections.push((current_heading.clone(), current_body.trim().to_string()));
                        current_body.clear();
                    }
                    current_heading = Some(rest.to_string());
                    continue;
                }
            }
            current_body.push_str(line);
            current_body.push('\n');
        }

        if !current_body.trim().is_empty() {
            sections.push((current_heading, current_body.trim().to_string()));
        }

        sections
    }

    fn split_paragraphs(body: &str) -> Vec<String> {
        let mut paragraphs = Vec::new();
        let mut current = String::new();

        for line in body.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                if !current.trim().is_empty() {
                    paragraphs.push(current.trim().to_string());
                    current.clear();
                }
            } else {
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(trimmed);
            }
        }

        if !current.trim().is_empty() {
            paragraphs.push(current.trim().to_string());
        }

        paragraphs
    }

    fn split_long_paragraph(&self, paragraph: &str) -> Vec<String> {
        let sentences = Self::split_sentences(paragraph);
        let mut parts = Vec::new();
        let mut current = String::new();

        for sentence in sentences {
            if !current.is_empty() && current.len() + 1 + sentence.len() > self.config.max_chars {
                parts.push(current.trim().to_string());
                let tail = Self::overlap_tail(&current, self.config.overlap_chars);
                current.clear();
                if !tail.is_empty() && tail.len() + 1 + sentence.len() <= self.config.max_chars {
                    current.push_str(&tail);
                    current.push(' ');
                }
            }
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(&sentence);
        }

        if !current.trim().is_empty() {
            parts.push(current.trim().to_string());
        }

        parts
    }

    fn split_sentences(text: &str) -> Vec<String> {
        let mut sentences = Vec::new();
        let mut current = String::new();

        for ch in text.chars() {
            current.push(ch);
            if matches!(ch, '.' | '!' | '?') {
                let trimmed = current.trim();
                if !trimmed.is_empty() {
                    sentences.push(trimmed.to_string());
                }
                current.clear();
            }
        }

        let tail = current.trim();
        if !tail.is_empty() {
            sentences.push(tail.to_string());
        }

        sentences
    }

    fn overlap_tail(text: &str, max_overlap: usize) -> String {
        if max_overlap == 0 || text.is_empty() {
            return String::new();
        }
        let chars: Vec<char> = text.chars().collect();
        if chars.len() <= max_overlap {
            return text.trim().to_string();
        }
        let start = chars.len() - max_overlap;
        let slice: String = chars[start..].iter().collect();
        if let Some(pos) = slice.find(' ') {
            slice[pos + 1..].trim().to_string()
        } else {
            slice.trim().to_string()
        }
    }
}
