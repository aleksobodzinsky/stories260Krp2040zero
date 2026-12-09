# Stories260K Q4_0 on RP2040-Zero 

Run Andrej Karpathy's **TinyStories 260K** (`llama2.c` architecture) completely offline inside the **264 KB SRAM** of a \$3 **Waveshare RP2040-Zero** microcontroller.

No external PSRAM, no SD card, and no Python setup needed-`stories260Kq4.h` is prebuilt and included in the repository so you can open the sketch in Arduino IDE and flash it right away.

---

## Features
* **Prebuilt & Ready to Flash:** Includes the pre-quantized `stories260Kq4.h` header (~148 KB) ready for direct compilation in Arduino IDE.
* **100% In-SRAM Execution:** Packs all ~260K model parameters using 4-bit symmetric group quantization (`group_size = 32`, 2 weights per byte) alongside a **192-token `int16_t` KV cache** (~56 KB).
* **Interactive BPE Prompting:** Type any story starter over USB Serial (`115200` baud) and the RP2040 encodes it on-device using the 512-token SentencePiece vocabulary.

---

## Hardware & Software Requirements
* **Board:** Waveshare RP2040-Zero (or any RP2040 board with 264 KB SRAM)
* **IDE:** Arduino IDE with **Arduino Mbed OS RP2040 Boards** (`arduino:mbed_rp2040`) installed

---

## Quick Start

### 1. Open the Sketch
Clone or download this repository and open `stories260K-rp2040zero.ino` in Arduino IDE (`stories260Kq4.h` is already in the same folder).

### 2. Flash to RP2040-Zero
1. Select **Tools → Board → Raspberry Pi Pico**.
2. Click **Upload** (`→`).

### 3. Generate Stories
1. Open **Serial Monitor** at **115200 baud** with **Newline** line endings enabled.
2. Type a prompt and press **Enter** (or press **Enter** on an empty line for a random story):

```text
RP2040-Zero stories260K q4_0
Type a prompt and press Enter (or empty Enter for random story):

>
 Once upon a time there there was a boy named Timmy. Timmy loved to play with his book. One day he wore a book in his house. He climbed and hopped arouoth.
One day, Timmy and his friend Benny heard him. "Hi Benny. I is a boy. I want to sit in a small house." Benny says.
"Hi Ben. I am a swing. I am a swing. I drawn. I what is a baby. Why are you a boot?" Ben says.

[Prompt: 1 tok | Generated: 192 tok | 72129 ms | 2.7 tok/s]
```

---

## Repository Structure

```text
stories260Krp2040/
├── stories260Krp2040zero/
│   ├── stories260Krp2040zero.ino   # Main Arduino inference engine, BPE tokenizer & dual-core runner
│   └── stories260Kq4.h            # Prebuilt Q4_0 INT4 weights, FP32 scales/norms & 512-token vocab
└── README.md                      # Documentation and setup guide
```


---

## Memory Map (264 KB SRAM)

| Component | Format | Size |
| :--- | :--- | :--- |
| Model Weights (`wq, wk, wv, wo, w1, w2, w3, embed`) | `Q4_0` (INT4, group-32 + FP32 scales) | ~142 KB |
| RMSNorm & RoPE Tables | `FP32` | ~6 KB |
| BPE Vocabulary & Merge Scores (512 tokens) | `char*` + `FP32` | ~8 KB |
| KV Cache (`5 layers × 176 ctx × 32 dim × K,V`) | `int16_t` (Q5.10) | ~56 KB |
| Activation Buffers & Mbed RTOS Overhead | `FP32` / `int16_t` | ~45 KB |

---

## Credits & References
* Architecture and pretrained weights by Andrej Karpathy ([llama2.c](https://github.com/karpathy/llama2.c) / [stories260K](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K))
* Target hardware: Waveshare RP2040-Zero (Dual-core ARM Cortex-M0+ @ 133 MHz, 264 KB SRAM, 2 MB Flash)

