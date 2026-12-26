//! Tokenizador bilingüe (español / inglés) con soporte Unicode,
//! normalización de acentos y filtrado de palabras vacías (*stopwords*).

use std::collections::HashSet;

/// Palabras vacías comunes en español e inglés que aportan poco significado
/// en consultas de búsqueda documental.
const STOPWORDS: &[&str] = &[
    // Español
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "asi", "aun", "bajo",
    "bien", "cada", "como", "con", "contra", "cual", "cuales", "cuando", "de", "del",
    "desde", "donde", "dos", "el", "ella", "ellas", "ellos", "en", "entre", "era",
    "eramos", "eran", "eres", "es", "esa", "esas", "ese", "eso", "esos", "esta",
    "estaba", "estado", "estamos", "estan", "estar", "estas", "este", "esto", "estos",
    "fue", "fueron", "ha", "haber", "habia", "hace", "hacen", "hacer", "hacia", "han",
    "hasta", "hay", "la", "las", "le", "les", "lo", "los", "mas", "me", "mi", "mis",
    "mucho", "muy", "nada", "ni", "no", "nos", "nosotros", "nuestra", "nuestro", "o",
    "otra", "otras", "otro", "otros", "para", "pero", "poco", "por", "porque", "que",
    "quien", "quienes", "se", "sea", "segun", "ser", "si", "sido", "siempre", "sin",
    "sobre", "sois", "solamente", "solo", "somos", "son", "soy", "su", "sus",
    "tambien", "tan", "tanto", "te", "tendremos", "teneis", "tenemos", "tener",
    "tengo", "ti", "tiene", "tienen", "todo", "todos", "tu", "tus", "un", "una",
    "unas", "uno", "unos", "usted", "ustedes", "va", "vamos", "van", "varios", "voy",
    "y", "ya", "yo",
    // Inglés
    "about", "above", "after", "again", "against", "all", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "can", "did", "do", "does", "doing", "down", "during", "each",
    "few", "for", "from", "further", "had", "has", "have", "having", "he", "her",
    "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into",
    "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no",
    "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other", "our",
    "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "whom", "why", "will", "with", "you", "your", "yours", "yourself",
];

/// Normaliza un carácter Unicode a su equivalente ASCII minúscula cuando aplica
/// (plegado de tildes, diéresis y eñe para búsqueda tolerante a acentos).
pub fn fold_char(c: char) -> char {
    match c {
        'á' | 'à' | 'ä' | 'â' | 'ã' | 'å' | 'Á' | 'À' | 'Ä' | 'Â' | 'Ã' | 'Å' => 'a',
        'é' | 'è' | 'ë' | 'ê' | 'É' | 'È' | 'Ë' | 'Ê' => 'e',
        'í' | 'ì' | 'ï' | 'î' | 'Í' | 'Ì' | 'Ï' | 'Î' => 'i',
        'ó' | 'ò' | 'ö' | 'ô' | 'õ' | 'Ó' | 'Ò' | 'Ö' | 'Ô' | 'Õ' => 'o',
        'ú' | 'ù' | 'ü' | 'û' | 'Ú' | 'Ù' | 'Ü' | 'Û' => 'u',
        'ñ' | 'Ñ' => 'n',
        'ç' | 'Ç' => 'c',
        other => other.to_lowercase().next().unwrap_or(other),
    }
}

/// Normaliza una cadena completa plegando acentos y pasando a minúsculas.
pub fn normalize_text(input: &str) -> String {
    input.chars().map(fold_char).collect()
}

/// Tokenizador configurable para consultas y documentos.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    stopwords: HashSet<String>,
    min_len: usize,
    remove_stopwords: bool,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    /// Crea un tokenizador bilingüe (español + inglés) con filtrado de stopwords activado.
    pub fn new() -> Self {
        let stopwords = STOPWORDS.iter().map(|s| (*s).to_string()).collect();
        Self {
            stopwords,
            min_len: 2,
            remove_stopwords: true,
        }
    }

    /// Permite activar o desactivar el filtrado de palabras vacías.
    pub fn with_stopwords(mut self, enabled: bool) -> Self {
        self.remove_stopwords = enabled;
        self
    }

    /// Define la longitud mínima de los tokens retenidos.
    pub fn with_min_len(mut self, min_len: usize) -> Self {
        self.min_len = min_len;
        self
    }

    /// Comprueba si un token normalizado es una palabra vacía.
    pub fn is_stopword(&self, token: &str) -> bool {
        self.stopwords.contains(token)
    }

    /// Divide un texto en tokens normalizados (sin acentos, en minúsculas y sin signos).
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        let mut current = String::new();

        for ch in text.chars() {
            if ch.is_alphanumeric() {
                current.push(fold_char(ch));
            } else if !current.is_empty() {
                self.push_if_valid(&mut tokens, &current);
                current.clear();
            }
        }

        if !current.is_empty() {
            self.push_if_valid(&mut tokens, &current);
        }

        tokens
    }

    /// Devuelve los tokens únicos de una consulta conservando el orden de aparición.
    pub fn tokenize_unique(&self, text: &str) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut unique = Vec::new();
        for tok in self.tokenize(text) {
            if seen.insert(tok.clone()) {
                unique.push(tok);
            }
        }
        unique
    }

    fn push_if_valid(&self, out: &mut Vec<String>, token: &str) {
        if token.len() < self.min_len {
            return;
        }
        if self.remove_stopwords && self.stopwords.contains(token) {
            return;
        }
        out.push(token.to_string());
    }
}
