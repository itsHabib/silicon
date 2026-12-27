/*
 * crunchlabs_ir_bench.ino — ATmega328P Arduino Nano USB Board 38 kHz Optical IR Bench
 *
 * Hardware layout on the mini breadboard:
 *   - 38 kHz 3-pin IR receiver sensor (active-low open-collector demodulated output):
 *     auto-detected across D2..D12 (excluding D3), prioritizing D9 (PB1) on the first
 *     low mark. Disconnect other circuits from those pins and D3 first.
 *   - 940 nm IR emitter LED (with current-limiting resistor on D3 / PD3 / OC2B):
 *     driven by hardware Timer2 Phase-Correct ~38 kHz PWM (33% radiant duty cycle).
 *   - The companion CLI checks single 38 kHz NEC or Samsung32 button frames.
 *
 * Timing and protocol:
 *   - Timer1 runs continuously at 16 MHz / 8 = 2.0 MHz (`TCCR1B = _BV(CS11)`, 0.5 us/count).
 *   - USB Serial runs at 115200 baud with newline-delimited JSON events & commands:
 *       <- {"event":"ir_capture","pin":9,"count":68,"pulses_us":[9000,4500,562,562,...]}
 *       -> {"cmd":"ping"}
 *       -> {"cmd":"blast","khz":38,"pulses_us":[9000,4500,562,562,...]}
 */

#include <Arduino.h>
#include <avr/io.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace {

constexpr uint32_t kSerialBaud = 115200UL;
constexpr uint8_t kIrTxPin = 3;                // D3 = PD3 = Timer2 OC2B hardware PWM output
constexpr uint16_t kMaxCapturePulses = 136U;   // Up to 68 (mark_us, space_us) pairs
constexpr uint16_t kGapHalfUs = 15000U;        // 7.5 ms of silence ends a frame
constexpr uint16_t kMaxMarkHalfUs = 24000U;    // Allow the full 9 ms NEC leader and some drift
constexpr uint16_t kMinPulseHalfUs = 160U;      // 80 us minimum mark or space
constexpr size_t kCmdBufSize = 928U;           // 136 five-digit durations plus commas and JSON

// Candidate RX pins scanned on falling edge; D9 (PB1) is checked first.
constexpr uint8_t kCandidatePins[] = {9, 2, 4, 5, 6, 7, 8, 10, 11, 12};
constexpr uint8_t kNumCandidatePins = sizeof(kCandidatePins) / sizeof(kCandidatePins[0]);

uint16_t g_pulses_us[kMaxCapturePulses];
char g_cmd_buf[kCmdBufSize];
size_t g_cmd_len = 0U;
bool g_cmd_overflow = false;
int8_t g_locked_rx_pin = -1;
int8_t g_drain_pin = -1;

inline bool read_nano_pin_fast(uint8_t pin) {
  if (pin < 8U) {
    return (PIND & static_cast<uint8_t>(1U << pin)) != 0U;
  }
  return (PINB & static_cast<uint8_t>(1U << (pin - 8U))) != 0U;
}

void init_timer1_half_us() {
  TCCR1A = 0U;
  TCCR1B = _BV(CS11);  // 16 MHz / 8 = 2.0 MHz (0.5 us per TCNT1 tick)
  TCNT1 = 0U;
}

void wait_us_timer1(uint16_t duration_us) {
  uint32_t rem_half_us = static_cast<uint32_t>(duration_us) << 1U;
  while (rem_half_us > 0U) {
    const uint16_t chunk = (rem_half_us > 60000UL) ? 60000U : static_cast<uint16_t>(rem_half_us);
    TCNT1 = 0U;
    while (TCNT1 < chunk) {
      // Tight hardware counter poll for sub-microsecond envelope accuracy
    }
    rem_half_us -= chunk;
  }
}

void configure_timer2_carrier_khz(uint16_t khz) {
  const uint16_t clamped_khz = (khz < 30U) ? 30U : ((khz > 56U) ? 56U : khz);
  const uint32_t hz = static_cast<uint32_t>(clamped_khz) * 1000UL;
  // Phase-Correct PWM Mode 5 (TOP = OCR2A, prescaler /1): f_pwm = 16 MHz / (2 * OCR2A)
  const uint32_t top_calc = (8000000UL + (hz >> 1U)) / hz;
  const uint8_t top_reg = (top_calc > 254UL) ? 254U : static_cast<uint8_t>(top_calc);

  DDRD |= _BV(PD3);
  PORTD &= static_cast<uint8_t>(~_BV(PD3));
  TCCR2A = _BV(WGM20);               // OC2B disconnected until mark begins
  TCCR2B = _BV(WGM22) | _BV(CS20);   // Mode 5 Phase-Correct PWM, prescaler = 1
  OCR2A = top_reg;
  OCR2B = static_cast<uint8_t>(top_reg / 3U);  // 33% carrier duty cycle for 940 nm emitter LED
  TCNT2 = 0U;
}

inline void carrier_mark_on() {
  TCNT2 = 0U;
  TCCR2A |= _BV(COM2B1);
}

inline void carrier_space_off() {
  TCCR2A &= static_cast<uint8_t>(~_BV(COM2B1));
  PORTD &= static_cast<uint8_t>(~_BV(PD3));
}

int8_t poll_active_low_rx_pin() {
  // A failed frame can have more edges. Require a full quiet gap before rearming.
  if (g_drain_pin >= 0) {
    if (!read_nano_pin_fast(static_cast<uint8_t>(g_drain_pin))) {
      TCNT1 = 0U;
    } else if (TCNT1 >= kGapHalfUs) {
      g_drain_pin = -1;
    }
    return -1;
  }
  if (g_locked_rx_pin >= 0) {
    return read_nano_pin_fast(static_cast<uint8_t>(g_locked_rx_pin)) ? -1 : g_locked_rx_pin;
  }
  for (uint8_t idx = 0U; idx < kNumCandidatePins; ++idx) {
    const uint8_t pin = kCandidatePins[idx];
    if (!read_nano_pin_fast(pin)) {
      return static_cast<int8_t>(pin);
    }
  }
  return -1;
}

void capture_ir_burst(uint8_t active_pin) {
  uint16_t count = 0U;
  bool expecting_low_mark = true;

  for (;;) {
    const uint16_t limit = expecting_low_mark ? kMaxMarkHalfUs : kGapHalfUs;
    TCNT1 = 0U;
    while (read_nano_pin_fast(active_pin) != expecting_low_mark && TCNT1 < limit) {
      // Poll until an edge or the deadline for this level.
    }
    const uint16_t elapsed = TCNT1;
    if (!expecting_low_mark && elapsed >= kGapHalfUs) {
      // Only a final space can complete a frame, including at exact capacity.
      g_pulses_us[count++] = kGapHalfUs / 2U;
      break;
    }
    if (elapsed < kMinPulseHalfUs || elapsed >= limit || count + 1U >= kMaxCapturePulses) {
      // Glitch, stuck mark, or no room for a trailing space. Drop the entire frame.
      g_drain_pin = static_cast<int8_t>(active_pin);
      TCNT1 = 0U;
      return;
    }
    g_pulses_us[count++] = static_cast<uint16_t>((elapsed + 1U) >> 1U);
    expecting_low_mark = !expecting_low_mark;
  }

  g_locked_rx_pin = static_cast<int8_t>(active_pin);

  Serial.print(F("{\"event\":\"ir_capture\",\"pin\":"));
  Serial.print(active_pin);
  Serial.print(F(",\"count\":"));
  Serial.print(count);
  Serial.print(F(",\"pulses_us\":["));
  for (uint16_t i = 0U; i < count; ++i) {
    if (i > 0U) {
      Serial.print(',');
    }
    Serial.print(g_pulses_us[i]);
  }
  Serial.println(F("]}"));
}

uint16_t parse_khz_field(const char* line) {
  const char* key = strstr(line, "\"khz\"");
  if (key == nullptr) {
    return 38U;
  }
  const char* colon = strchr(key, ':');
  if (colon == nullptr) {
    return 38U;
  }
  const long val = strtol(colon + 1, nullptr, 10);
  if (val < 30L || val > 56L) {
    return 38U;
  }
  return static_cast<uint16_t>(val);
}

void handle_blast_command(const char* line) {
  const uint16_t khz = parse_khz_field(line);
  const char* arr_key = strstr(line, "\"pulses_us\"");
  if (arr_key == nullptr) {
    Serial.println(F("{\"event\":\"error\",\"detail\":\"missing_pulses_us\"}"));
    return;
  }
  const char* bracket = strchr(arr_key, '[');
  if (bracket == nullptr) {
    Serial.println(F("{\"event\":\"error\",\"detail\":\"malformed_pulses_array\"}"));
    return;
  }

  uint16_t count = 0U;
  const char* cursor = bracket + 1;
  while (*cursor != '\0' && *cursor != ']' && count < kMaxCapturePulses) {
    while (*cursor == ' ' || *cursor == ',' || *cursor == '\t') {
      ++cursor;
    }
    if (*cursor == ']' || *cursor == '\0') {
      break;
    }
    char* end_ptr = nullptr;
    const double val = strtod(cursor, &end_ptr);
    if (end_ptr == cursor || !(val >= 0.5 && val <= 1.0e7)) {
      Serial.println(F("{\"event\":\"error\",\"detail\":\"invalid_pulse_number\"}"));
      return;
    }
    const long dur = static_cast<long>(val + 0.5);
    if (dur <= 0L) {
      Serial.println(F("{\"event\":\"error\",\"detail\":\"invalid_pulse_number\"}"));
      return;
    }
    g_pulses_us[count++] = (dur > 60000L) ? 60000U : static_cast<uint16_t>(dur);
    cursor = end_ptr;
  }
  while (*cursor == ' ' || *cursor == ',' || *cursor == '\t') {
    ++cursor;
  }
  if (*cursor != ']') {
    Serial.println(F("{\"event\":\"error\",\"detail\":\"unterminated_or_excess_pulses\"}"));
    return;
  }

  if (count == 0U) {
    Serial.println(F("{\"event\":\"error\",\"detail\":\"empty_pulses\"}"));
    return;
  }

  configure_timer2_carrier_khz(khz);
  for (uint16_t i = 0U; i < count; ++i) {
    if ((i & 1U) == 0U) {
      carrier_mark_on();
    } else {
      carrier_space_off();
    }
    wait_us_timer1(g_pulses_us[i]);
  }
  carrier_space_off();

  Serial.print(F("{\"event\":\"blast_done\",\"tx_pin\":"));
  Serial.print(kIrTxPin);
  Serial.print(F(",\"khz\":"));
  Serial.print(khz);
  Serial.print(F(",\"count\":"));
  Serial.print(count);
  Serial.println('}');
}

void process_serial_json_line(const char* line) {
  if (strstr(line, "\"ping\"") != nullptr) {
    Serial.print(F("{\"event\":\"pong\",\"bench\":2,\"locked_rx_pin\":"));
    Serial.print(g_locked_rx_pin);
    Serial.print(F(",\"tx_pin\":"));
    Serial.print(kIrTxPin);
    Serial.println('}');
    return;
  }
  if (strstr(line, "\"unlock\"") != nullptr) {
    g_locked_rx_pin = -1;
    Serial.println(F("{\"event\":\"rx_unlocked\"}"));
    return;
  }
  if (strstr(line, "\"blast\"") != nullptr) {
    handle_blast_command(line);
    return;
  }
  Serial.println(F("{\"event\":\"error\",\"detail\":\"unknown_cmd\"}"));
}

}  // namespace

void setup() {
  for (uint8_t idx = 0U; idx < kNumCandidatePins; ++idx) {
    pinMode(kCandidatePins[idx], INPUT_PULLUP);
  }
  pinMode(kIrTxPin, OUTPUT);
  digitalWrite(kIrTxPin, LOW);

  init_timer1_half_us();
  configure_timer2_carrier_khz(38U);
  carrier_space_off();

  Serial.begin(kSerialBaud);
  Serial.println(
      F("{\"event\":\"boot\",\"board\":\"ATmega328P_Nano\",\"ir_tx_pin\":3,\"default_rx_pin\":9,\"khz\":38}"));
}

void loop() {
  const int8_t active_pin = poll_active_low_rx_pin();
  if (active_pin >= 0) {
    capture_ir_burst(static_cast<uint8_t>(active_pin));
  }

  while (Serial.available() > 0) {
    const int ch = Serial.read();
    if (ch < 0) {
      break;
    }
    if (ch == '\n' || ch == '\r') {
      if (g_cmd_overflow) {
        g_cmd_len = 0U;
        g_cmd_overflow = false;
        Serial.println(F("{\"event\":\"error\",\"detail\":\"cmd_line_overflow\"}"));
      } else if (g_cmd_len > 0U) {
        g_cmd_buf[g_cmd_len] = '\0';
        process_serial_json_line(g_cmd_buf);
        g_cmd_len = 0U;
      }
    } else if (!g_cmd_overflow) {
      if (g_cmd_len + 1U < kCmdBufSize) {
        g_cmd_buf[g_cmd_len++] = static_cast<char>(ch);
      } else {
        g_cmd_overflow = true;
      }
    }
  }
}
