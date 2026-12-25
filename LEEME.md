# CHILING – Analog Harmonic Enhancer

## Obtener el VST3 sin instalar nada (GitHub)
1. Crea un repositorio y sube TODO el contenido de esta carpeta, incluida `.github`.
2. Pestaña Actions > "VST3 Windows" > espera a que termine.
3. Descarga el artefacto CHILING-VST3.

## O compilar en tu PC
Instala Visual Studio 2022 (C++), CMake y Git. En esta carpeta:

    cmake -B build -A x64
    cmake --build build --config Release

## Instalar en FL Studio
Copia `CHILING.vst3` a `C:\Program Files\Common Files\VST3`,
luego Options > Manage plugins > Find installed plugins.

## Uso
Arrastra las perillas en vertical (Shift = ajuste fino, doble clic = valor inicial).
