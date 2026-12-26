# Privacidad Local y Cero Dependencias

## Tus documentos nunca salen de tu equipo

VeloxRAG está diseñado desde el primer día para funcionar 100% en local. No requiere claves API, no hace llamadas HTTP en segundo plano y no sube tus notas, contratos ni documentación interna a servidores de terceros.

Puedes desconectar el Wi-Fi por completo y seguir indexando carpetas de Markdown y texto plano en milisegundos.

## Seguridad por diseño en Rust

Al estar escrito en Rust puro con cero dependencias externas en `Cargo.toml`, VeloxRAG elimina el riesgo de ataques a la cadena de suministro (*supply chain*) por paquetes de terceros y compila en un único binario nativo ligero.

## Auditoría sencilla para principiantes

Todo el motor cabe en cuatro módulos pequeños y bien documentados: `tokenizer.rs`, `chunker.rs`, `index.rs` y `rag.rs`. Cualquier persona puede leer el código completo en pocos minutos y verificar exactamente qué hace con sus archivos.
