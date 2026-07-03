#include <Servo.h>

#define oprit -1
#define pornit 0
#define detectat_camera 1
#define hartie 2
#define plastic 3
#define metal 4
#define UNKNOWN 5

// ===================== CONFIG =====================
const float STOP_DISTANCE_CM = 8.0f;
const unsigned long US_PERIOD_MS = 200;    // 5 Hz
const unsigned long US_TIMEOUT_US = 25000; // 25ms

const int MOTOR_PWM = 400; // 0..1023

// ===================== BTS7960 (motor) =====================
// GPIO14
const int PIN_LPWM = D6; // GPIO12
// GPIO13
const int PIN_LEN  = D7; // GPIO13

int stare;
int currentPwm = 0;
int currentDir = 0;         // +1, -1, 0
bool motorBlockedByUS = false;
bool motorRunning = false;  

void stopMotor() {
  
  analogWrite(PIN_LPWM, 0);


  currentPwm = 0;
  currentDir = 0;
  motorRunning = false;
}

void enableDriver() {
 
  digitalWrite(PIN_LEN, HIGH);
}

void setMotor(int pwm) {
  pwm = constrain(pwm, 0, 1023);

  if (motorBlockedByUS && pwm > 0) {
    stopMotor();
    return;
  }

  enableDriver();

   
  
    analogWrite(PIN_LPWM, pwm);
    currentDir = (pwm > 0) ? -1 : 0;
  

  currentPwm = pwm;
}

void startWithKick( int holdPwm) {
  holdPwm = constrain(holdPwm, 0, 1023);
  if (holdPwm == 0) { stopMotor(); return; }
  if (motorBlockedByUS) { stopMotor(); return; }

  int kickPwm = max(holdPwm, 400);
  setMotor(kickPwm);
  delay(150);
  setMotor(holdPwm);
}

// ===================== SERVOS (SG90) =====================
const int SERVO1_PIN = D2; // GPIO4
const int SERVO2_PIN = D4; // GPIO2
const int SERVO3_PIN = D8; // GPIO15

Servo s1, s2, s3;
bool servosAttached = false;

void attachServos() {
  if (servosAttached) return;
  s1.attach(SERVO1_PIN, 500, 2500);
  s2.attach(SERVO2_PIN, 500, 2500);
  s3.attach(SERVO3_PIN, 500, 2500);
  servosAttached = true;
  Serial.println("Servos attached.");
}

void detachServos() {
  if (!servosAttached) return;
  s1.detach(); s2.detach(); s3.detach();
  servosAttached = false;
  Serial.println("Servos detached.");
}

Servo* pickServo(int idx) {
  if (idx == 1) return &s1;
  if (idx == 2) return &s2;
  if (idx == 3) return &s3;
  return nullptr;
}

void moveServo(int idx, int angle) {
  angle = constrain(angle, 0, 180);
  if (!servosAttached) attachServos();
  Servo* s = pickServo(idx);
  if (!s) return;
  s->write(angle);
  Serial.printf("Servo%d -> %d\n", idx, angle);
}

// ===================== ULTRASONIC (HC-SR04 @3.3V) =====================
// TRIG pe D0 (GPIO16), ECHO pe D3 (GPIO0)
const int US_TRIG = D1;
const int US_ECHO = D5;

unsigned long lastUsMs = 0;
float lastDistanceCm = -1.0f;

float readDistanceCm() {
  digitalWrite(US_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(US_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(US_TRIG, LOW);

  unsigned long duration = pulseIn(US_ECHO, HIGH, US_TIMEOUT_US);
  if (duration == 0) return -1.0f;
  return duration / 58.0f;
}

// ===================== SERIAL =====================
String readLine() {
  String line = Serial.readStringUntil('\n');
  line.trim();
  return line;
}

// ===================== LOGIC =====================
int DetectareObiect() {
  if (millis() - lastUsMs >= US_PERIOD_MS) {
    lastUsMs = millis();

    float cm = readDistanceCm();
    lastDistanceCm = cm;

    if (cm < 0) {
      Serial.println("US: timeout");
    } else {
      Serial.print("US: ");
      Serial.print(cm, 1);
      Serial.println(" cm");
    }

   
    if (cm > 0 && cm < STOP_DISTANCE_CM) {
      if (!motorBlockedByUS) {
        motorBlockedByUS = true;
        stopMotor();
        Serial.println("!!! US STOP: object < 20cm, motor blocked");
      }
      return detectat_camera;
    }

    
    if (cm >= STOP_DISTANCE_CM) {
      motorBlockedByUS = false;
    }
  }

  return pornit;
}

int Detectie() {

  if (!Serial.available()) return detectat_camera;

  String cmd = readLine();
  if (cmd.length() == 0) return detectat_camera;

  if (cmd == "hartie")  return hartie;
  if (cmd == "plastic") return plastic;
  if (cmd == "metal")   return metal;
  if (cmd == "unknown") return UNKNOWN;

  return detectat_camera;
}

int hartie_f() {
  motorBlockedByUS = false;
  if (!servosAttached) attachServos();

  
  

  motorRunning = false;            
  startWithKick(MOTOR_PWM);
  motorRunning = true;
  moveServo(1, 90);
  delay(3000);
  for(int xyz=90;xyz<=170;xyz++)
    moveServo(1, xyz);
  moveServo(1,1);
  return pornit;
}

int plastic_f() {
  motorBlockedByUS = false;
  if (!servosAttached) attachServos();

  moveServo(2, 90);
 

  motorRunning = false;
  startWithKick(MOTOR_PWM);
  motorRunning = true;
  delay(3000);
  for(int xyz=90;xyz>=0;xyz--)
    moveServo(2, xyz);
  return pornit;
}

int metal_f() {
  motorBlockedByUS = false;
  if (!servosAttached) attachServos();

  moveServo(3, 90);

   motorRunning = false;
  startWithKick(MOTOR_PWM);
  motorRunning = true;

  delay(2000);
  for(int xyz=90;xyz<=180;xyz++)
    moveServo(3, xyz);
  

 
  return pornit;
}

int unknown_f() {
  motorBlockedByUS = false;

  motorRunning = false;
  startWithKick(MOTOR_PWM);
  motorRunning = true;

  return pornit;
}

// ===================== SETUP/LOOP =====================
void setup() {

  pinMode(PIN_LEN, OUTPUT);

  pinMode(PIN_LPWM, OUTPUT);
  stopMotor();

  pinMode(US_TRIG, OUTPUT);
  pinMode(US_ECHO, INPUT);
  digitalWrite(US_TRIG, LOW);

  Serial.begin(115200);
  Serial.println();
  Serial.println("ESP8266: BTS7960 + 3x SG90 + HC-SR04 (auto stop <20cm)");

  analogWriteFreq(16000);
  analogWriteRange(1023);

  attachServos();


  delay(500);
  moveServo(1,0); moveServo(2,0); moveServo(3,180);
 


  stare = oprit;
}

void loop() {
  switch (stare) {

    case oprit: {
      stopMotor();
      

    
      while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\n' || c == '\r') continue;
        if (c == 'x') {
          stare = pornit;
        }
      }
      break;
    }

    case pornit: {
   
      if (!motorRunning) {
        startWithKick(MOTOR_PWM);
        motorRunning = true;
      } else {
        setMotor(MOTOR_PWM);
      }

      stare = DetectareObiect();
      if (stare == detectat_camera) {
        motorRunning = false; 
      }
      break;
    }

    case detectat_camera: {
      stare = Detectie();
      break;
    }

    case hartie: {
      stare = hartie_f();
      break;
    }

    case plastic: {
      stare = plastic_f();
      break;
    }

    case metal: {
      stare = metal_f();
      break;
    }

    case UNKNOWN: {
      stare = unknown_f();
      break;
    }

    default: {
      Serial.println("Stare necunoscuta");
      stare = oprit;
      break;
    }
  }
}
