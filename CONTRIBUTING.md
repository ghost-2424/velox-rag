# Contribuir a VeloxRAG

¡Gracias por tu interés en mejorar **VeloxRAG**! Este proyecto es 100% open source y está pensado para ser fácil de entender, compilar y extender.

## Principios del proyecto

1. **Cero dependencias externas**: todo el motor corre únicamente sobre la biblioteca estándar de Rust (`std`).
2. **Privacidad primero**: ninguna llamada de red, ninguna telemetría, ningún envío de documentos fuera del equipo.
3. **Código claro y probado**: cada cambio debe incluir pruebas unitarias o de integración en `cargo test` y compilar sin advertencias (`0 warnings`).

## Cómo empezar

```bash
git clone https://github.com/ghost-2424/velox-rag.git
cd velox-rag
cargo test
cargo run -- demo
```

## Flujo para Pull Requests

1. Haz un fork del repositorio y crea una rama descriptiva (`git checkout -b feat/mi-mejora`).
2. Asegúrate de que `cargo test` y `cargo build --release` pasen sin advertencias.
3. Abre un Pull Request explicando qué problema resuelve tu cambio.

## Licencia

Al contribuir aceptas que tus aportes se publiquen bajo la licencia [MIT](LICENSE).
