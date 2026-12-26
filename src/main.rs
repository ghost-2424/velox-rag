//! Interfaz de línea de comandos (CLI) de **VeloxRAG**.
//!
//! Comandos principales:
//! - `velox-rag search <dir> "<consulta>" [--top-k N]`
//! - `velox-rag context <dir> "<consulta>" [--top-k N] [--en]`
//! - `velox-rag demo`

use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use velox_rag::{build_rag_prompt, HybridIndex, PromptLanguage, RagPromptOptions};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "VeloxRAG v{VERSION} — Motor local de búsqueda híbrida (BM25 + Coseno) y contexto RAG\n\n         USO:\n             velox-rag search <directorio> \"<consulta>\" [--top-k N]\n             velox-rag context <directorio> \"<consulta>\" [--top-k N] [--en]\n             velox-rag demo\n             velox-rag --help | --version\n\n         EJEMPLOS:\n             velox-rag search examples/docs \"¿Cómo funciona la privacidad local?\"\n             velox-rag context examples/docs \"búsqueda híbrida BM25\" --top-k 3\n             velox-rag demo"
    );
}

fn parse_top_k(args: &[String]) -> usize {
    let mut i = 0;
    while i < args.len() {
        if (args[i] == "--top-k" || args[i] == "-k") && i + 1 < args.len() {
            if let Ok(val) = args[i + 1].parse::<usize>() {
                return val.max(1);
            }
        }
        i += 1;
    }
    3
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn run_search(dir: &str, query: &str, top_k: usize) -> Result<(), String> {
    let start_index = Instant::now();
    let mut index = HybridIndex::new();
    let docs = index
        .index_directory(dir)
        .map_err(|e| format!("Error leyendo '{}': {}", dir, e))?;
    let index_ms = start_index.elapsed().as_secs_f64() * 1000.0;

    let start_query = Instant::now();
    let results = index.search(query, top_k);
    let query_ms = start_query.elapsed().as_secs_f64() * 1000.0;

    let stats = index.stats();
    println!("VeloxRAG · Búsqueda local híbrida (BM25 + Coseno TF-IDF)");
    println!(
        "Índice: {} documentos · {} fragmentos · {} términos ({:.2} ms)",
        docs, stats.chunk_count, stats.unique_terms, index_ms
    );
    println!("Consulta: \"{}\" ({:.2} ms)\n", query, query_ms);

    if results.is_empty() {
        println!("No se encontraron coincidencias para esa consulta.");
        return Ok(());
    }

    for (i, hit) in results.iter().enumerate() {
        let heading = hit
            .chunk
            .heading
            .as_deref()
            .map(|h| format!(" · {}", h))
            .unwrap_or_default();
        println!(
            "{}. [{}] {}%  (BM25: {:.2} | Coseno: {:.2})",
            i + 1,
            hit.chunk.id,
            hit.relevance_pct,
            hit.bm25_score,
            hit.cosine_score
        );
        println!("   Documento: {}{}", hit.chunk.doc_title, heading);
        println!("   Extracto : {}", hit.snippet);
        println!("   Términos : {}\n", hit.matched_terms.join(", "));
    }

    Ok(())
}

fn run_context(dir: &str, query: &str, top_k: usize, english: bool) -> Result<(), String> {
    let mut index = HybridIndex::new();
    index
        .index_directory(dir)
        .map_err(|e| format!("Error leyendo '{}': {}", dir, e))?;

    let results = index.search(query, top_k);
    let opts = RagPromptOptions {
        language: if english {
            PromptLanguage::English
        } else {
            PromptLanguage::Spanish
        },
        ..Default::default()
    };
    let rag = build_rag_prompt(query, &results, &opts);
    println!("{}", rag.prompt);
    Ok(())
}

fn run_demo() -> Result<(), String> {
    let mut demo_dir = PathBuf::from("examples/docs");
    if !demo_dir.exists() {
        demo_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/docs");
    }

    let dir_str = demo_dir.to_string_lossy().to_string();
    let sample_query = "¿Cómo funciona la privacidad local y la búsqueda híbrida BM25?";
    run_search(&dir_str, sample_query, 3)?;
    println!("────────────────────────────────────────────────────────────");
    println!("Prompt RAG listo para tu LLM:\n");
    run_context(&dir_str, sample_query, 2, false)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || has_flag(&args, "--help") || has_flag(&args, "-h") {
        print_help();
        return;
    }

    if has_flag(&args, "--version") || has_flag(&args, "-V") {
        println!("velox-rag {VERSION}");
        return;
    }

    let result = match args[0].as_str() {
        "demo" => run_demo(),
        "search" => {
            if args.len() < 3 {
                Err("Uso: velox-rag search <directorio> \"<consulta>\" [--top-k N]".to_string())
            } else {
                let top_k = parse_top_k(&args[3..]);
                run_search(&args[1], &args[2], top_k)
            }
        }
        "context" => {
            if args.len() < 3 {
                Err("Uso: velox-rag context <directorio> \"<consulta>\" [--top-k N] [--en]".to_string())
            } else {
                let top_k = parse_top_k(&args[3..]);
                let english = has_flag(&args[3..], "--en");
                run_context(&args[1], &args[2], top_k, english)
            }
        }
        other => Err(format!(
            "Comando desconocido: '{}'. Ejecuta 'velox-rag --help' para ver las opciones.",
            other
        )),
    };

    if let Err(err) = result {
        eprintln!("Error: {}", err);
        process::exit(1);
    }
}
