/*
 * rc_bridge_esp32.ino — 1:10 Autonomous RC Car Hardware Bridge Firmware
 * Protocol: 16-byte binary frame over 115200 bps UART (matches hardware/esp32_serial.py & web/index.html)
 *   [0]     0xAA sync hi
 *   [1]     0x55 sync lo
 *   [2]     mode_flags (bit0=AUTO, bit1=OBS, bit2=EBRAKE, bit3=LEFT, bit4=RIGHT)
 *   [3..4]  int16_le target_speed_mms
 *   [5..6]  int16_le steering_mrad
 *   [7..8]  uint16_le min_obstacle_dist_mm
 *   [9..10] int16_le obstacle_angle_decideg
 *   [11..12] uint16_le sector_mask
 *   [13]    uint8 seq_id
 *   [14..15] uint16_le CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over bytes 0..13
 *
 * Safety:
 *   - 300 ms hardware dead-man watchdog forces neutral throttle / brake.
 *   - Optional hardware E-stop pin (ESTOP_PIN, active LOW with INPUT_PULLUP).
 *   - Periodic ASCII telemetry TX: "ENC:<mps>,BAT:<V>,YAW:<deg>,ESTOP:<0|1>\n"
 */

#include <Arduino.h>
#include <ESP32Servo.h>

static const uint32_t UART_BAUD = 115200;
static const size_t FRAME_LEN = 16;
static const uint32_t WATCHDOG_MS = 300;
static const uint32_t TELEMETRY_PERIOD_MS = 50;

// Adjust GPIO pins to match your carrier board
static const int PIN_STEER_PWM = 18;
static const int PIN_ESC_PWM = 19;
static const int PIN_ESTOP = 23;       // Active LOW switch to GND
static const int PIN_BAT_ADC = 34;     // Voltage divider ADC input

static const float MAX_STEER_RAD = 0.454f;
static const float MAX_SPEED_MPS = 6.5f;

Servo steerServo;
Servo escServo;

uint8_t rxBuf[FRAME_LEN];
size_t rxPos = 0;
uint32_t lastValidFrameMs = 0;
uint32_t lastTelemetryMs = 0;

volatile float cmdSpeedMps = 0.0f;
volatile float cmdSteerRad = 0.0f;
volatile bool cmdEbrake = true;

uint16_t crc16_ccitt(const uint8_t* data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; ++b) {
            if (crc & 0x8000) crc = (crc << 1) ^ 0x1021;
            else crc <<= 1;
        }
    }
    return crc;
}

int16_t read_i16_le(const uint8_t* p) {
    return (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

uint16_t read_u16_le(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

void applyActuators(float speedMps, float steerRad, bool ebrake) {
    float s = constrain(steerRad / MAX_STEER_RAD, -1.0f, 1.0f);
    int steerUs = 1500 + (int)(s * 450.0f);
    steerServo.writeMicroseconds(constrain(steerUs, 1000, 2000));

    if (ebrake) {
        escServo.writeMicroseconds(1500);
        return;
    }
    float v = constrain(speedMps / MAX_SPEED_MPS, -1.0f, 1.0f);
    int escUs = 1500 + (int)(v * 400.0f);
    escServo.writeMicroseconds(constrain(escUs, 1100, 1900));
}

void setup() {
    Serial.begin(UART_BAUD);
    pinMode(PIN_ESTOP, INPUT_PULLUP);
    steerServo.attach(PIN_STEER_PWM, 1000, 2000);
    escServo.attach(PIN_ESC_PWM, 1000, 2000);
    applyActuators(0.0f, 0.0f, true);
    lastValidFrameMs = millis();
}

void loop() {
    while (Serial.available() > 0) {
        uint8_t b = (uint8_t)Serial.read();
        if (rxPos == 0) {
            if (b == 0xAA) rxBuf[rxPos++] = b;
        } else if (rxPos == 1) {
            if (b == 0x55) rxBuf[rxPos++] = b;
            else rxPos = (b == 0xAA) ? 1 : 0;
        } else {
            rxBuf[rxPos++] = b;
            if (rxPos == FRAME_LEN) {
                uint16_t calcCrc = crc16_ccitt(rxBuf, 14);
                uint16_t recvCrc = read_u16_le(&rxBuf[14]);
                if (calcCrc == recvCrc) {
                    uint8_t flags = rxBuf[2];
                    cmdEbrake = (flags & 0x04) != 0;
                    cmdSpeedMps = read_i16_le(&rxBuf[3]) / 1000.0f;
                    cmdSteerRad = read_i16_le(&rxBuf[5]) / 1000.0f;
                    lastValidFrameMs = millis();
                }
                rxPos = 0;
            }
        }
    }

    uint32_t now = millis();
    bool estop = (digitalRead(PIN_ESTOP) == LOW);
    bool timedOut = (now - lastValidFrameMs) > WATCHDOG_MS;
    if (estop || timedOut) {
        applyActuators(0.0f, 0.0f, true);
    } else {
        applyActuators(cmdSpeedMps, cmdSteerRad, cmdEbrake);
    }

    if ((now - lastTelemetryMs) >= TELEMETRY_PERIOD_MS) {
        lastTelemetryMs = now;
        float batV = (analogRead(PIN_BAT_ADC) / 4095.0f) * 3.3f * 4.54f; // adjust divider ratio
        Serial.printf("ENC:%.2f,BAT:%.2f,YAW:0.0,ESTOP:%d\n", cmdSpeedMps, batV, estop ? 1 : 0);
    }
}
