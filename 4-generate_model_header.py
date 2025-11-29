# 4-generate_model_header.py
import os
import textwrap

INPUT_FILE = "output/model_tiny_int8.tflite"
OUTPUT_FILE = "model_data.h"
ARRAY_NAME = "model_data"

def to_hex_lines(data: bytes, per_line: int = 12) -> str:
    hex_bytes = [f"0x{b:02x}" for b in data]
    lines = []
    for i in range(0, len(hex_bytes), per_line):
        lines.append(", ".join(hex_bytes[i:i+per_line]))
    return ",\n".join(lines)

def main():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"Arquivo não encontrado: {INPUT_FILE}")

    with open(INPUT_FILE, "rb") as f:
        data = f.read()

    hex_block = to_hex_lines(data, per_line=12)
    array_len = len(data)

    header = f"""#ifndef MODEL_DATA_H_
#define MODEL_DATA_H_

/*
 * Arquivo gerado automaticamente a partir de:
 *   {os.path.abspath(INPUT_FILE)}
 * Tamanho: {array_len} bytes
 *
 * Dicas:
 *  - Em Arduino/PlatformIO, os dados ficam na flash por causa do PROGMEM.
 *  - Em ESP-IDF (CMake), por ser 'const', o linker já coloca em .rodata (flash).
 *  - O alinhamento de 16 bytes ajuda o TFLite Micro.
 */

#ifdef __cplusplus
  #include <cstdint>
#else
  #include <stdint.h>
#endif

/* Alinhamento cross-compiler (C++11+) */
#if defined(__cplusplus)
  #define MODEL_ALIGN alignas(16)
#elif defined(__GNUC__) || defined(__clang__)
  #define MODEL_ALIGN __attribute__((aligned(16)))
#else
  #define MODEL_ALIGN
#endif

/* Armazenar em flash no Arduino/PlatformIO */
#if defined(ARDUINO) || defined(ARDUINO_ARCH_ESP32)
  #include <pgmspace.h>
  #define MODEL_STORAGE PROGMEM
#else
  #define MODEL_STORAGE
#endif

/* Dados do modelo TFLite */
MODEL_ALIGN
const unsigned char {ARRAY_NAME}[] MODEL_STORAGE = {{
{hex_block}
}};

const int {ARRAY_NAME}_len = {array_len};

#endif  // MODEL_DATA_H_
"""

    with open(OUTPUT_FILE, "w", newline="\n") as f:
        f.write(header)

    print(f"✅ '{OUTPUT_FILE}' gerado ({array_len} bytes).")

if __name__ == "__main__":
    main()
