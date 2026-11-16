// Rotation platform: an Arduino Uno turning the microphone array with a servo.
//
// Serial protocol at 115200 baud, one command per line:
//
//   (boot)        -> READY        once the servo is at 0
//   PING          -> OK PONG
//   MOVE <angle>  -> OK <angle>   integer [0, 180]
//

#include <Servo.h>

const int SERVO_PIN = 9;
const int MAX_ANGLE = 180;
const int STEP_DEG = 10;
const int STEP_DELAY_MS = 300;
const int SETTLE_MS = 1000;   // after the last step, before replying

Servo servo;
int currentAngle = 0;

char line[64];
size_t lineLength = 0;

/* Move the servo to the target angle. It uses small steps of STEP_DEG to avoid sudden spikes
 * of current required for large angular movements. Also the additional delay between the steps
 * should help reducing the amount of current required by the servo motor.
 */
void moveTo(int target) {
  while (currentAngle != target) {
    currentAngle += constrain(target - currentAngle, -STEP_DEG, STEP_DEG);
    servo.write(currentAngle);
    delay(STEP_DELAY_MS);
  }

  delay(SETTLE_MS);
}

/* Handle the different commands, namely PING and MOVE commands. */
void handle(const char *command) {
  if (strcmp(command, "PING") == 0) {
    Serial.println("OK PONG");
    return;
  }

  if (strncmp(command, "MOVE ", 5) == 0) {
    char *end = nullptr;
    const long angle = strtol(command + 5, &end, 10);

    if (end == command + 5 || *end != '\0' || angle < 0 || angle > MAX_ANGLE) {
      Serial.println("ERR angle must be an integer in [0, 180]");
      return;
    }

    moveTo(angle);
    Serial.print("OK ");
    Serial.println(angle);

    return;
  }

  // Every command gets a reply, so the host never waits for a timeout.
  Serial.println("ERR unknown command");
}

void setup() {
  Serial.begin(115200);

  // Set the initial position to 0.
  servo.attach(SERVO_PIN);

  servo.write(0);
  currentAngle = 0;

  delay(SETTLE_MS);

  Serial.println("READY");
}

void loop() {
  while (Serial.available() > 0) {
    const char c = Serial.read();

    if (c == '\r') continue;
    
    if (c == '\n') {
      line[lineLength] = '\0';

      if (lineLength > 0) handle(line);

      lineLength = 0;
    } else if (lineLength < sizeof(line) - 1) {
      line[lineLength++] = c;   // characters beyond the buffer are dropped
    }
  }
}
